#!/usr/bin/env python3
"""Real-data test: fit script.py on clicked correspondences, compare with DLR metadata.

Reads the CSV written by click_correspondences.py (id,col,row,X,Y,Z), and does:

1. DATA CHECK: projects every point (X,Y,Z) with the TRUE DLR camera model and
   compares with the pixel you clicked. The residuals measure click error +
   DOP/DSM georeferencing error + vertical-datum offsets, i.e. how good the
   correspondences are before any fitting. Large outliers are listed.

2. FITS: runs script.py's fit_camera() on the clicked pixels three ways:
     raw          as script.py is today (principal point = image centre, no
                  distortion correction)
     undist       pixels undistorted with the metadata's A parameters
     undist+pp    undistorted AND principal point moved to the image centre
   and compares focal length, camera position and rotation with metadata.json.

3. POSE ONLY: PnP with the focal length and principal point taken from the
   metadata (as you would have with a calibrated camera), on raw and on
   undistorted pixels. Well conditioned even when the scene is flat.

Needs validate_synthetic_dlr.py in the same folder (camera model helpers).

Usage:
  python fit_real_dlr.py --csv points_022.csv --name 022_4K0G0816 \\
      --metadata metadata.json --script script.py
  python fit_real_dlr.py --csv points_022.csv --exclude 5 7     # drop points by id
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import validate_synthetic_dlr as v

def guess_name(csv_path, names):
    stem = Path(csv_path).stem
    hits = [n for n in names if n in stem]
    if not hits:
        token = stem.split("_")[-1]
        hits = [n for n in names if n.startswith(token)]
    return hits[0] if len(hits) == 1 else None

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--name", help="image name in metadata.json (guessed from the CSV name)")
    ap.add_argument("--metadata", default=v.CONFIG["metadata"])
    ap.add_argument("--script", default=v.CONFIG["script"])
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--mode", choices=["direct", "geodetic"], default="direct")
    ap.add_argument("--utm-epsg")
    ap.add_argument("--vfov0", type=float, default=v.CONFIG["vfov0"])
    ap.add_argument("--exclude", type=int, nargs="*", default=[], help="point ids to drop")
    ap.add_argument("--outlier-px", type=float, default=15.0, help="flag points whose true-model residual exceeds this (px)")
    args = ap.parse_args()

    cams = v.load_cameras(v.resolve_path(args.metadata))
    name = args.name or guess_name(args.csv, list(cams))
    if name is None or name not in cams:
        sys.exit(f"Could not determine the image name; use --name (one of {list(cams)})")
    cam = cams[name]
    img_cfg = v.IMAGES.get(name, {})
    width = args.width or int(img_cfg.get("width", v.CONFIG["width"]))
    height = args.height or int(img_cfg.get("height", v.CONFIG["height"]))
    script = v.load_script_module(v.resolve_path(args.script))

    df = pd.read_csv(args.csv)
    df = df[~df["id"].isin(args.exclude)].reset_index(drop=True)
    pix = df[["col", "row"]].to_numpy(dtype=float)
    xyz = df[["X", "Y", "Z"]].to_numpy(dtype=float)
    print(f"{name}: {len(df)} points ({width}x{height}), excluded ids: {args.exclude or 'none'}\n")

    # ---- 1. data check against the true camera model -----------------------
    proj, den = v.geo2img(cam, xyz, distortion=True)
    res = pix - proj
    err = np.hypot(res[:, 0], res[:, 1])
    gsd = (cam["T"][2] - xyz[:, 2].mean()) / cam["f"]
    table = pd.DataFrame({"id": df["id"], "col": pix[:, 0].round(1), "row": pix[:, 1].round(1),
                          "d_col": res[:, 0].round(2), "d_row": res[:, 1].round(2),
                          "err_px": err.round(2), "err_m": (err * gsd).round(2)})
    print("== DATA CHECK: clicked pixel minus true-model projection ==")
    print(table.to_string(index=False))
    print(f"\nRMSE {np.sqrt(np.mean(err**2)):.2f} px | median {np.median(err):.2f} px | "
          f"max {err.max():.2f} px | mean offset (d_col, d_row) = "
          f"({res[:, 0].mean():.2f}, {res[:, 1].mean():.2f}) px | GSD ~ {gsd:.3f} m/px")
    bad = table[table["err_px"] > args.outlier_px]
    if len(bad):
        print(f"Possible outliers (> {args.outlier_px:.0f} px): ids {bad['id'].tolist()} "
              f"-> consider re-clicking or --exclude")
    if (den >= 0).any():
        print("WARNING: some points are behind the camera in the true model!")
    print()

    # ---- 2. fits ------------------------------------------------------------
    origin_utm = np.array([cam["T"][0], cam["T"][1], xyz[:, 2].mean()])
    frames = v.Frames(args.mode, cam["zone"], origin_utm, args.utm_epsg)
    script.origin_lat, script.origin_lon, script.origin_alt = frames.origin_geo
    enu = frames.utm_to_enu(xyz, script)
    centre = np.array([width / 2.0, height / 2.0])
    R_true_enu = v.true_opencv_rotation(cam) @ frames.enu_axes_in_utm(script).T

    variants = {
        "raw": pix,
        "undist": v.undistort_pixels(cam, pix) + cam["pp"],
        "undist+pp": v.undistort_pixels(cam, pix) + centre,
    }
    rows = []
    for label, p in variants.items():
        try:
            fit = script.fit_camera(args.vfov0, enu, p, width, height)
        except Exception as exc:  # noqa: BLE001
            rows.append({"variant": label, "note": f"fit failed: {exc}"})
            continue
        cam_utm = frames.camera_utm_from_fit(fit)
        e = cam_utm - cam["T"]
        R_est = cv2.Rodrigues(np.asarray(fit["rvec"], dtype=float))[0]
        rows.append({
            "variant": label,
            "focal_est_px": fit["focal_px"],
            "focal_err_px": fit["focal_px"] - cam["f"],
            "focal_err_%": 100 * (fit["focal_px"] - cam["f"]) / cam["f"],
            "pos_horiz_m": float(np.hypot(e[0], e[1])),
            "pos_vert_m": float(e[2]),
            "pos_3d_m": float(np.linalg.norm(e)),
            "rot_deg": v.rotation_angle_deg(R_est, R_true_enu),
            "rmse_px": fit["train_rmse_px"],
        })
    print(f"== FITS vs metadata (true focal {cam['f']:.1f} px, mode: {args.mode}) ==")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:10.3f}"))
    print("\nNegative pos_vert_m = estimated camera lower than the metadata's T_z "
          "(a constant offset can come from a vertical-datum difference, e.g. geoid).")

    # ---- 3. pose only, intrinsics taken from the metadata -------------------
    # (what you would do with a calibrated camera: focal length, principal point
    # and distortion known from a calibration such as a chessboard)
    z_range = float(np.ptp(xyz[:, 2]))
    print(f"\n== POSE ONLY: PnP with the metadata's focal length and principal point "
          f"(point Z range: {z_range:.1f} m) ==")
    if args.mode != "direct":
        print("(only available with --mode direct)")
        return
    K = np.array([[cam["f"], 0, cam["pp"][0]], [0, cam["f"], cam["pp"][1]], [0, 0, 1.0]])
    pose_rows = []
    for label, p in (("raw pixels", pix),
                     ("undistorted pixels", v.undistort_pixels(cam, pix) + cam["pp"])):
        ok, rvec, tvec = cv2.solvePnP(enu, p, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            pose_rows.append({"variant": label, "note": "PnP failed"})
            continue
        R_est = cv2.Rodrigues(rvec)[0]
        e = (-R_est.T @ tvec.ravel() + origin_utm) - cam["T"]
        back, _ = cv2.projectPoints(enu, rvec, tvec, K, None)
        rmse = float(np.sqrt(np.mean(np.sum((back.reshape(-1, 2) - p) ** 2, axis=1))))
        pose_rows.append({"variant": label, "pos_horiz_m": float(np.hypot(e[0], e[1])),
                          "pos_vert_m": float(e[2]), "pos_3d_m": float(np.linalg.norm(e)),
                          "rot_deg": v.rotation_angle_deg(R_est, R_true_enu), "rmse_px": rmse})
    print(pd.DataFrame(pose_rows).to_string(index=False, float_format=lambda x: f"{x:10.3f}"))
    if z_range < 20:
        print("\nNote: the points span only %.1f m in height, so focal length and camera height "
              "cannot be separated in the full fits above (only their ratio f/H is determined)." % z_range)

if __name__ == "__main__":
    sys.exit(main())
