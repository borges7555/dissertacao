#!/usr/bin/env python3
"""Synthetic test of script.py using the DLR AerialRefMatch ground truth.

Idea: use the camera model from metadata.json (the .c function ported to
Python) to generate EXACT pixels for known 3D points, give those points
(3D + pixel) to fit_camera() in script.py, and compare the result (focal length,
position, rotation) with metadata.json.

Cases, from simplest to most realistic:
  A_ideal      no distortion, principal point = image centre
               (exactly the model assumed by script.py -> error should be ~0;
               if it is not, there is a pipeline/convention problem)
  B_pp_real    no distortion, real principal point from the metadata
  C_completo   real principal point + real distortion (full DLR model)
  D_corr_dist  same as C, but the pixels are undistorted (with the metadata's A)
               before the fit: should end up similar to B -> isolates the
               effect of the distortion
  E_corr_dist_pp  same as D, but the real principal point is also moved to the
               image centre: should end up similar to A -> script.py only
               needs these two corrections

Reference-frame modes:
  direct       uses (UTM - origin) directly as ENU. Isolates the PnP/focal length.
  geodetic     UTM -> lat/lon -> ENU, as in the real script.py pipeline
               (needs pyproj). Shows the effect of the coordinate conversion.

Edit CONFIG and IMAGES at the top of the file and simply run:
  python validate_synthetic_dlr.py
Any command-line argument overrides the block, for example:
  python validate_synthetic_dlr.py --mode geodetic --noise-px 1 --z-noise 0.5
  python validate_synthetic_dlr.py --images 022_4K0G0816
"""

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# ==========================================================================
# CONFIGURATION  -> edit here. Command-line arguments, if given, take
# priority over this block. Relative paths are resolved from the folder
# where this file is located.
# ==========================================================================
CONFIG = {
    "metadata": "./aerial-ref-match-dataset/metadata.json",
    "script": "../Medium_example/script.py",
    "mode": "direct",        # "direct" (isolates the PnP) or "geodetic" (UTM->lat/lon->ENU, needs pyproj)
    "points": 20,            # 3D points per test
    "noise_px": 0.0,         # Gaussian noise on the pixels (px)
    "z_noise": 0.0,          # Gaussian error on Z (m), like a DEM error
    "trials": 20,            # repetitions (only matter if there is noise)
    "vfov0": 40.0,           # initial VFOV (degrees) given to the fit
    "seed": 0,
    "out": None,             # e.g. "results.csv"
    # used if an image has no value of its own in IMAGES:
    "width": 5616,
    "height": 3744,
    "height_above_ground": 500.0,   # only if there is no DSM; with a DSM it is computed automatically
    "relief": 20.0,                 # only if there is no DSM (synthetic terrain)
}

# One entry per image. Possible keys: width, height (or image with the photo's
# path to read the size from), dem (GeoTIFF/DSM in UTM), height_above_ground.
IMAGES = {
    "022_4K0G0816": {"dem": "./aerial-ref-match-dataset/dsm/022_4K0G0816_SQ.tif", "width": 5616, "height": 3744},
    "028_4K0G0049": {"dem": "./aerial-ref-match-dataset/dsm/028_4K0G0049_SQ.tif", "width": 5616, "height": 3744},
    "038_4K0G0047": {"dem": "./aerial-ref-match-dataset/dsm/038_4K0G0047_SQ.tif", "width": 5616, "height": 3744},
}

# --------------------------------------------------------------------------
# 1. DLR camera model (port of code-snippet-geocoord-to-imgcoord.c)
# --------------------------------------------------------------------------

def parse_floats(text):
    return np.array([float(v) for v in str(text).split(",")], dtype=np.float64)

def load_cameras(path):
    cams = {}
    for entry in json.load(open(path, encoding="utf-8")):
        cams[entry["Image name"]] = {
            "name": entry["Image name"],
            "A": parse_floats(entry["Distortion parameters A"]),
            "f": float(entry["FocalLength in pixel"]),
            "R": parse_floats(entry["GroundToImageRotation Matrix R"]).reshape(3, 3),
            "T": parse_floats(entry["Position T"]),
            "pp": parse_floats(entry["Principal Point"]),
            "zone": int(entry["UTM Zone"]),
        }
    return cams

def geo2img(cam, xyz, distortion=True, principal_point=None):
    """Vectorised port of XDibFrameCameraGeo2Img. xyz: (N,3) UTM. Returns (col,row)
    and the denominator 'den' (negative for points in front of the camera)."""
    d = np.asarray(xyz, dtype=np.float64) - cam["T"]
    R = cam["R"]
    col_num = d @ R[0]
    row_num = d @ R[1]
    den = d @ R[2]

    col = cam["f"] * col_num / den
    row = -cam["f"] * row_num / den

    if distortion:
        A = cam["A"]
        r = np.hypot(col, row)
        r_safe = np.where(r > 0, r, 1.0)
        dr = (A[0] * (r**3 - r * A[2] ** 2)
              + A[1] * (r**5 - r * A[2] ** 4))
        col = col + dr / r_safe * col
        row = row + dr / r_safe * row

    pp = cam["pp"] if principal_point is None else principal_point
    return np.column_stack([col + pp[0], row + pp[1]]), den

def undistort_pixels(cam, pix, iterations=20):
    """Inverts the DLR distortion model (fixed-point iteration).

    The model is col_d = col_u * (1 + g(r_u)) with g(r) = dr(r)/r and r the
    UNdistorted radius, so u = d / (1 + g(|u|)). Works in coordinates relative
    to the real principal point and returns (N,2) relative to the principal point."""
    A = cam["A"]
    d = np.asarray(pix, dtype=np.float64) - cam["pp"]
    u = d.copy()
    for _ in range(iterations):
        r = np.hypot(u[:, 0], u[:, 1])
        g = A[0] * (r**2 - A[2] ** 2) + A[1] * (r**4 - A[2] ** 4)
        u = d / (1.0 + g)[:, None]
    return u


def true_opencv_rotation(cam):
    """Ground->camera rotation in the OpenCV convention (x right, y down, z forward).

    In the .c: col = f*c0/c2 and row = -f*c1/c2 with c = R (X-T). Choosing
    p = (-c0, c1, -c2) gives col = f*p0/p2 and row = f*p1/p2 with p2 > 0 for
    visible points. Hence R_cv = diag(-1, 1, -1) @ R (det = +1)."""
    return np.diag([-1.0, 1.0, -1.0]) @ cam["R"]

def rotation_angle_deg(Ra, Rb):
    rel = Ra @ Rb.T
    c = np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0)
    return math.degrees(math.acos(c))

# --------------------------------------------------------------------------
# 2. Synthetic 3D points (or Z from a DEM)
# --------------------------------------------------------------------------

def sample_dem(dem_path, xy):
    import rasterio  # lazy import
    with rasterio.open(dem_path) as src:
        vals = np.array([v[0] for v in src.sample([tuple(p) for p in xy])],
                        dtype=np.float64)
        nodata = src.nodata
    if nodata is not None:
        vals[vals == nodata] = np.nan
    return vals

def make_points(cam, width, height, n_points, ground_z, relief_m, rng, dem=None,
                margin_px=60):
    """Generates n 3D points (UTM) whose true projection falls inside the image."""
    cx, cy = cam["T"][0], cam["T"][1]
    height_above_ground = cam["T"][2] - ground_z
    half = 0.5 * height_above_ground * max(width, height) / cam["f"] * 1.5

    points = []
    tries = 0
    while len(points) < n_points and tries < 200:
        tries += 1
        xy = np.column_stack([
            rng.uniform(cx - half, cx + half, 4000),
            rng.uniform(cy - half, cy + half, 4000),
        ])
        if dem is not None:
            z = sample_dem(dem, xy)
        else:
            dx, dy = xy[:, 0] - cx, xy[:, 1] - cy
            z = ground_z + relief_m * (0.5 * np.sin(2 * math.pi * dx / 700.0)
                                       + 0.5 * np.cos(2 * math.pi * dy / 500.0))
        xyz = np.column_stack([xy, z])
        xyz = xyz[np.isfinite(xyz[:, 2])]
        pix, den = geo2img(cam, xyz, distortion=True)
        ok = ((pix[:, 0] > margin_px) & (pix[:, 0] < width - margin_px)
              & (pix[:, 1] > margin_px) & (pix[:, 1] < height - margin_px)
              & (den < 0))
        points.extend(xyz[ok].tolist())
    if len(points) < n_points:
        raise RuntimeError("Could not generate enough points inside the image "
                           "(check --height-above-ground or the DEM coverage).")
    return np.array(points[:n_points])

# --------------------------------------------------------------------------
# 3. Reference frames: UTM <-> ENU
# --------------------------------------------------------------------------

class Frames:
    """Converts UTM -> ENU (direct or geodetic) and returns estimates in UTM."""

    def __init__(self, mode, zone, origin_utm, utm_epsg=None):
        self.mode = mode
        self.origin_utm = np.asarray(origin_utm, dtype=np.float64)
        if mode == "geodetic":
            from pyproj import Transformer  # lazy import
            epsg = utm_epsg or f"EPSG:{25800 + zone}"  # ETRS89 / UTM zone N
            self.to_geo = Transformer.from_crs(epsg, "EPSG:4979", always_xy=True)
            self.from_geo = Transformer.from_crs("EPSG:4979", epsg, always_xy=True)
            lon, lat, alt = self.to_geo.transform(*self.origin_utm)
            self.origin_geo = (lat, lon, alt)
        else:
            self.origin_geo = (0.0, 0.0, 0.0)

    def utm_to_enu(self, xyz, script):
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        if self.mode == "direct":
            return xyz - self.origin_utm
        lon, lat, alt = self.to_geo.transform(xyz[:, 0], xyz[:, 1], xyz[:, 2])
        return script.gps_to_enu(lat, lon, alt, *self.origin_geo)

    def enu_axes_in_utm(self, script):
        """Matrix B such that X_enu - O = B (X_utm - O_utm) (meridian convergence)."""
        if self.mode == "direct":
            return np.eye(3)
        step = 1000.0
        base = self.origin_utm
        cols = []
        for k in range(3):
            p = base.copy()
            p[k] += step
            cols.append(self.utm_to_enu(p, script)[0] - self.utm_to_enu(base, script)[0])
        B = np.column_stack(cols) / step
        u, _, vt = np.linalg.svd(B)
        return u @ vt  # project onto the nearest rotation (removes the UTM scale factor)

    def camera_utm_from_fit(self, fitted):
        if self.mode == "direct":
            return np.asarray(fitted["camera_enu"]).reshape(3) + self.origin_utm
        x, y, z = self.from_geo.transform(fitted["camera_lon"], fitted["camera_lat"],
                                          fitted["camera_alt_ellipsoid_m"])
        return np.array([x, y, z])

# --------------------------------------------------------------------------
# 4. Execution
# --------------------------------------------------------------------------

def load_script_module(path):
    spec = importlib.util.spec_from_file_location("camera_script", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # has a __main__ guard, so main() does not run
    return module

def resolve_path(p):
    p = Path(p)
    return p if p.is_absolute() else Path(__file__).resolve().parent / p

def image_size(img_cfg, args):
    if img_cfg.get("image"):
        from PIL import Image
        with Image.open(resolve_path(img_cfg["image"])) as im:
            return im.size  # (w, h)
    return (int(img_cfg.get("width", args.width)),
            int(img_cfg.get("height", args.height)))

CASES = {
    # distortion/centre_pp: how the pixels are GENERATED; correct: how they are
    # CORRECTED before being handed to script.py (None, "dist" or "dist+pp").
    "A_ideal":      dict(distortion=False, centre_pp=True,  correct=None),
    "B_pp_real":    dict(distortion=False, centre_pp=False, correct=None),
    "C_completo":   dict(distortion=True,  centre_pp=False, correct=None),
    "D_corr_dist":  dict(distortion=True,  centre_pp=False, correct="dist"),     # expected ~B
    "E_corr_dist_pp": dict(distortion=True, centre_pp=False, correct="dist+pp"),  # expected ~A
}


def evaluate_case(script, cam, frames, pts_utm, pts_enu_clean, case, width, height,
                  args, rng, trials):
    rows = []
    centre = np.array([width / 2.0, height / 2.0])
    pp = centre if case["centre_pp"] else cam["pp"]
    pix_clean, _ = geo2img(cam, pts_utm, distortion=case["distortion"], principal_point=pp)
    if case["correct"]:
        # removes the distortion with the metadata's A parameters; "dist+pp" also
        # moves the real principal point to the image centre (what the script assumes)
        rel = undistort_pixels(cam, pix_clean)
        pix_clean = rel + (centre if case["correct"] == "dist+pp" else cam["pp"])

    R_true_utm = true_opencv_rotation(cam)
    B = frames.enu_axes_in_utm(script)
    R_true_enu = R_true_utm @ B.T

    for trial in range(trials):
        pix = pix_clean + rng.normal(0.0, args.noise_px, pix_clean.shape)
        enu = pts_enu_clean.copy()
        if args.z_noise > 0:
            enu[:, 2] += rng.normal(0.0, args.z_noise, len(enu))
        try:
            fitted = script.fit_camera(args.vfov0, enu, pix, width, height)
        except Exception as exc:  # noqa: BLE001
            rows.append({"trial": trial, "failed": str(exc)})
            continue

        cam_utm = frames.camera_utm_from_fit(fitted)
        err = cam_utm - cam["T"]
        R_est = cv2.Rodrigues(np.asarray(fitted["rvec"], dtype=np.float64))[0]
        rows.append({
            "trial": trial,
            "focal_est_px": fitted["focal_px"],
            "focal_err_px": fitted["focal_px"] - cam["f"],
            "focal_err_pct": 100.0 * (fitted["focal_px"] - cam["f"]) / cam["f"],
            "pos_err_horiz_m": float(np.hypot(err[0], err[1])),
            "pos_err_vert_m": float(err[2]),
            "pos_err_3d_m": float(np.linalg.norm(err)),
            "rot_err_deg": rotation_angle_deg(R_est, R_true_enu),
            "train_rmse_px": fitted["train_rmse_px"],
            "converged": fitted["optimizer_success"],
        })
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", default=CONFIG["metadata"])
    ap.add_argument("--script", default=CONFIG["script"])
    ap.add_argument("--images", nargs="*", help="subset of images (default: those in IMAGES)")
    ap.add_argument("--mode", choices=["direct", "geodetic"], default=CONFIG["mode"])
    ap.add_argument("--utm-epsg", help="UTM EPSG code (default: ETRS89/UTM zone N, 258xx)")
    ap.add_argument("--width", type=int, default=CONFIG["width"])
    ap.add_argument("--height", type=int, default=CONFIG["height"])
    ap.add_argument("--points", type=int, default=CONFIG["points"])
    ap.add_argument("--height-above-ground", type=float, default=CONFIG["height_above_ground"])
    ap.add_argument("--relief", type=float, default=CONFIG["relief"])
    ap.add_argument("--dem", help="single DSM for all images (ignores the one in IMAGES)")
    ap.add_argument("--noise-px", type=float, default=CONFIG["noise_px"])
    ap.add_argument("--z-noise", type=float, default=CONFIG["z_noise"])
    ap.add_argument("--trials", type=int, default=CONFIG["trials"])
    ap.add_argument("--vfov0", type=float, default=CONFIG["vfov0"])
    ap.add_argument("--seed", type=int, default=CONFIG["seed"])
    ap.add_argument("--out", default=CONFIG["out"], help="CSV with all results")
    args = ap.parse_args()

    script = load_script_module(resolve_path(args.script))
    cams = load_cameras(resolve_path(args.metadata))
    names = args.images or (list(IMAGES) if IMAGES else list(cams))
    noisy = args.noise_px > 0 or args.z_noise > 0
    trials = args.trials if noisy else 1
    rng = np.random.default_rng(args.seed)

    print(f"Mode: {args.mode} | points: {args.points} | pixel noise: {args.noise_px} | "
          f"Z noise: {args.z_noise} m | trials: {trials}\n")

    all_results = []
    for name in names:
        cam = cams[name]
        img_cfg = IMAGES.get(name, {})
        width, height = image_size(img_cfg, args)
        dem = args.dem or img_cfg.get("dem")
        dem = str(resolve_path(dem)) if dem else None

        # camera height above ground: given, or read from the DSM at the nadir, or the default
        hag = img_cfg.get("height_above_ground")
        if hag is None and dem:
            z0 = sample_dem(dem, [cam["T"][:2]])[0]
            if np.isfinite(z0):
                hag = cam["T"][2] - z0
        if hag is None:
            hag = args.height_above_ground
        ground_z = cam["T"][2] - hag

        pts_utm = make_points(cam, width, height, args.points, ground_z,
                              args.relief, rng, dem=dem)
        origin_utm = np.array([cam["T"][0], cam["T"][1], pts_utm[:, 2].mean()])
        frames = Frames(args.mode, cam["zone"], origin_utm, args.utm_epsg)

        # script.py uses these globals in enu_to_ecef/ecef_to_geodetic
        script.origin_lat, script.origin_lon, script.origin_alt = frames.origin_geo
        pts_enu = frames.utm_to_enu(pts_utm, script)

        print(f"=== {name}: {width}x{height}  f={cam['f']:.1f}px  "
              f"T={cam['T'].round(1)}  height above ground ~ {hag:.0f} m  "
              f"point Z {pts_utm[:, 2].min():.0f}..{pts_utm[:, 2].max():.0f} m "
              f"({'DSM' if dem else 'synthetic'}) ===")
        summary = []
        for case_name, case in CASES.items():
            df = evaluate_case(script, cam, frames, pts_utm, pts_enu, case,
                               width, height, args, rng, trials)
            df.insert(0, "case", case_name)
            df.insert(0, "image", name)
            all_results.append(df)
            ok = df[df["failed"].isna()] if "failed" in df else df
            if ok.empty:
                summary.append({"case": case_name, "note": "fit failed"})
                continue
            summary.append({
                "case": case_name,
                "focal_err_px": ok["focal_err_px"].median(),
                "focal_err_%": ok["focal_err_pct"].median(),
                "pos_horiz_m": ok["pos_err_horiz_m"].median(),
                "pos_vert_m": ok["pos_err_vert_m"].median(),
                "pos_3d_m_p90": ok["pos_err_3d_m"].quantile(0.9),
                "rot_deg": ok["rot_err_deg"].median(),
                "rmse_px": ok["train_rmse_px"].median(),
            })
        print(pd.DataFrame(summary).to_string(index=False, float_format=lambda v: f"{v:10.4f}"))
        print()

    if args.out:
        pd.concat(all_results, ignore_index=True).to_csv(args.out, index=False)
        print(f"Full results in {args.out}")

if __name__ == "__main__":
    sys.exit(main())