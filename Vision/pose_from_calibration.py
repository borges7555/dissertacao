#!/usr/bin/env python3
"""Camera position, orientation and distance from a calibrated camera and clicked points.

Inputs
  * a .npz written by chessboard7_3.py (intrinsics, distortion, image_size);
  * a photo;
  * the 3D coordinates of some points visible in the photo (set in POINTS_3D below),
    either in a poster frame (as in chessboard7_4_poster.py) or in ENU.

What it does
  1. Opens the photo and asks you to click, one by one, the points listed in
     POINTS_3D (pixel coordinates). Set POINTS_2D to skip the clicking next time;
     the script prints a block you can paste there.
  2. Solves the pose with the calibrated intrinsics and distortion (PnP + LM refinement),
     using helper functions of script.py (camera_centre_from_extrinsics,
     camera_coordinates, pixel_errors, enu_to_ecef, ecef_to_geodetic).
  3. Prints the camera position in the chosen frame, the distances to a reference point
     (compared with MEASURED_DISTANCE if given) and the orientation (rotation matrix and
     yaw/pitch/roll, or heading/pitch/roll in ENU). In the ENU frame with metres it also
     prints lat/lon/alt.
  4. Optionally runs script.py's own fit_camera() on the same points (it estimates the
     focal length too) and compares it with the calibrated result.

Frames (FRAME below). "poster": X right, Y up, Z out of the poster toward the viewer, origin
at point 1 (same as chessboard7_4_poster.py). "enu": X East, Y North, Z Up. Use the same unit
for all points; positions and distances come out in that unit. Keys in the click window: left click = place point,
Enter/a = accept, k = skip (point not visible), u = undo, x = discard pending point,
q = finish, scroll wheel = zoom (zoom in before clicking), toolbar pan/zoom also work.
"""

import importlib.util
import math
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# turn off matplotlib's default key bindings so they do not clash with ours
for _key in list(plt.rcParams):
    if _key.startswith("keymap."):
        plt.rcParams[_key] = []

# ==========================================================================
# CONFIGURATION  (edit here)
# ==========================================================================
SCRIPT_FILE = "../Medium_example/script.py"             # the file with the helper functions
PARAMS_FILE = "camera_phone.npz"      # written by chessboard7_3.py
IMAGE_FILE = "./poster/poster_121_2.jpg"
OUTPUT_IMAGE = None                   # None -> <image name>_pose.jpg
CALIB_SIZE = (1920, 1080)             # used only if the .npz has no 'image_size'

# Rotate the image after reading it: None, cv2.ROTATE_90_CLOCKWISE,
# cv2.ROTATE_90_COUNTERCLOCKWISE or cv2.ROTATE_180 (same as chessboard7_4_poster.py).
# Clicks and the calibration must refer to the image AFTER this rotation.
ROTATE = None

# Frame of the 3D coordinates:
#   "poster": X right, Y up, Z out of the poster toward the viewer, origin = point 1,
#             as in chessboard7_4_poster.py. Orientation is reported as yaw/pitch/roll
#             relative to the poster normal, and the camera must be in front (Z > 0).
#   "enu":    X East, Y North, Z Up. Orientation as heading/pitch/roll.
FRAME = "poster"
UNIT = "cm"                           # unit of the coordinates ("m" enables lat/lon in "enu")

# Poster dimensions (cm). REPLACE with your measured values!
POSTER_W_CM = 60.5
POSTER_H_CM = 90.5

# 3D points: (name, x, y, z). The order is the order in which you will be asked to click.
# Default: the 4 corners of the poster, point 1 = lower-left corner = origin
# (the same points as POINTS_CM in chessboard7_4_poster.py).
POINTS_3D = [
    ("1 lower-left (origin)", 0.0, 0.0, 0.0),
    ("2 lower-right", POSTER_W_CM, 0.0, 0.0),
    ("3 upper-right", POSTER_W_CM, POSTER_H_CM, 0.0),
    ("4 upper-left", 0.0, POSTER_H_CM, 0.0),
]

# Distance measured on site (same unit), from the camera lens to MEASURED_REF.
# None = do not compare.
MEASURED_DISTANCE = 121.0
# Point the measured distance refers to: "origin" | "center" (centre of the points' bounding
# box) | (x, y) or (x, y, z) in the frame above.
MEASURED_REF = "center"

# Pixel positions of the same points in the (rotated) image, in the same order
# (the format printed by chessboard7_4_poster.py works here too):
# a list of [x, y] (or None for a point that is not visible). None -> click them.
POINTS_2D = None
# POINTS_2D = [[645.1, 837.1], [942.7, 840.9], [935.0, 224.6], None]

# ENU origin as (latitude, longitude, altitude_m) for the lat/lon output ("enu" frame only).
# None -> use the origin_lat/origin_lon/origin_alt defined in script.py.
ORIGIN_GEO = None

# Also run script.py's fit_camera() (free focal length, principal point at the image
# centre, no distortion) on the undistorted pixels and compare. Off by default: with
# coplanar points seen almost head-on the focal length is poorly determined, and
# script.py's checks assume metres.
COMPARE_WITH_SCRIPT_FIT = False

SHOW_RESULT = True                    # show the verification image at the end
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ==========================================================================
# Helpers
# ==========================================================================


def resolve_path(p):
    """Use the path as given if it exists, else look next to this file."""
    p = Path(p)
    if p.exists():
        return p
    alt = Path(__file__).resolve().parent / p
    return alt if alt.exists() else p


def load_script_module(path):
    spec = importlib.util.spec_from_file_location("camera_script", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # script.py has a __main__ guard, so main() does not run
    return module


def load_calibration(path, image_shape):
    """Intrinsics and distortion, scaled to the image resolution if needed."""
    with np.load(path) as data:
        K = data["intrinsics"].astype(np.float64)
        dist = data["distortion"].astype(np.float64).reshape(-1, 1)
        calib_size = (tuple(int(v) for v in data["image_size"])
                      if "image_size" in data.files else tuple(CALIB_SIZE))
    h, w = image_shape[:2]
    sx, sy = w / calib_size[0], h / calib_size[1]
    if abs(sx - sy) > 1e-3:
        raise SystemExit("The image (%dx%d) has a different aspect ratio than the calibration "
                         "(%dx%d): the parameters are not valid." % (w, h, *calib_size))
    if abs(sx - 1.0) > 1e-6:
        print("Note: image %dx%d, calibration %dx%d: intrinsics scaled by %.3f"
              % (w, h, *calib_size, sx))
        K[0, :] *= sx
        K[1, :] *= sy
    return K, dist, calib_size


# --------------------------------------------------------------------------
# Click window
# --------------------------------------------------------------------------


def pick_points(image_bgr, names, coords, axes=("X", "Y", "Z")):
    """Ask for the pixel of each named point. Returns a list of (x, y) or None."""
    n = len(names)
    state = {"i": 0, "pending": None, "pts": [None] * n, "done": False}
    fig, ax = plt.subplots(figsize=(14, 9))
    ax.imshow(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    ax.set_autoscale_on(False)
    artists = []

    def title():
        i = state["i"]
        if i < n:
            e = coords[i]
            fig.suptitle("Click point %d/%d: '%s'   (%s=%g, %s=%g, %s=%g)   |   Enter = accept, "
                         "k = skip, u = undo, x = discard, q = finish"
                         % (i + 1, n, names[i], axes[0], e[0], axes[1], e[1], axes[2], e[2]))
        else:
            fig.suptitle("All points done - press q (or close the window)")

    def redraw():
        for a in artists:
            a.remove()
        artists.clear()
        for j, p in enumerate(state["pts"]):
            if p is not None:
                artists.append(ax.plot(*p, "+", color="red", ms=14, mew=1.5)[0])
                artists.append(ax.annotate(names[j], p, color="red", fontsize=11,
                                           xytext=(6, 6), textcoords="offset points"))
        if state["pending"] is not None:
            artists.append(ax.plot(*state["pending"], "x", color="cyan", ms=14, mew=2)[0])
        title()
        fig.canvas.draw_idle()

    def toolbar_active():
        tb = getattr(fig.canvas, "toolbar", None)
        return tb is not None and str(getattr(tb, "mode", "")) not in ("", "_Mode.NONE")

    def advance():
        state["i"] += 1
        state["pending"] = None
        if state["i"] >= n:
            state["done"] = True
        redraw()

    def on_click(event):
        if (event.button != 1 or event.inaxes is not ax or toolbar_active()
                or state["i"] >= n):
            return
        state["pending"] = (float(event.xdata), float(event.ydata))
        redraw()

    def on_key(event):
        k = event.key
        if k in ("enter", "a") and state["i"] < n:
            if state["pending"] is None:
                print("Click the point first, then press Enter.")
                return
            state["pts"][state["i"]] = state["pending"]
            advance()
        elif k == "k" and state["i"] < n:
            state["pts"][state["i"]] = None
            advance()
        elif k == "u" and state["i"] > 0:
            state["i"] -= 1
            state["pts"][state["i"]] = None
            state["pending"] = None
            state["done"] = False
            redraw()
        elif k == "x":
            state["pending"] = None
            redraw()
        elif k == "q":
            plt.close(fig)

    def on_scroll(event):
        if event.inaxes is not ax:
            return
        scale = 0.7 if event.button == "up" else 1 / 0.7
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        ax.set_xlim(event.xdata + (x0 - event.xdata) * scale, event.xdata + (x1 - event.xdata) * scale)
        ax.set_ylim(event.ydata + (y0 - event.ydata) * scale, event.ydata + (y1 - event.ydata) * scale)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    redraw()
    plt.show()
    return state["pts"]


# --------------------------------------------------------------------------
# Pose
# --------------------------------------------------------------------------


def solve_pose(script, obj, img, K, dist):
    """PnP with known intrinsics + distortion. Returns candidates, best first.

    Coplanar points give two possible poses (IPPE); both are returned."""
    sv = np.linalg.svd(obj - obj.mean(axis=0), compute_uv=False)
    planar = sv[2] / sv[0] < 1e-4
    if planar:
        k, rvs, tvs, _ = cv2.solvePnPGeneric(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
        pairs = list(zip(rvs, tvs)) if k > 0 else []
    else:
        ok, rv, tv = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP)
        pairs = [(rv, tv)] if ok else []

    cands = []
    for rv, tv in pairs:
        rv, tv = cv2.solvePnPRefineLM(obj, img, K, dist, rv, tv)
        if np.any(script.camera_coordinates(obj, rv, tv)[:, 2] <= 0):
            continue                                   # points behind the camera -> invalid
        proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        cands.append({"rvec": rv, "tvec": tv, "errors": script.pixel_errors(proj, img),
                      "camera": script.camera_centre_from_extrinsics(rv, tv), "projected": proj})
    cands.sort(key=lambda c: c["errors"].mean())

    unique = []                                        # drop duplicates (both IPPE poses may converge together)
    for c in cands:
        if all(np.linalg.norm(c["camera"] - u["camera"]) > 0.01 * np.linalg.norm(c["tvec"])
               for u in unique):
            unique.append(c)
    return unique, planar


def describe_orientation(rvec, frame):
    """Orientation of the camera.

    "enu":    heading = azimuth of the optical axis, degrees clockwise from North;
              pitch > 0 = looking up; roll > 0 = the camera's right side points upward.
    "poster": yaw > 0 = optical axis points to the right of the poster normal;
              pitch > 0 = points up; roll > 0 = the camera's right side points upward."""
    R = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))[0]   # world -> camera
    right, down, forward = R.T[:, 0], R.T[:, 1], R.T[:, 2]   # camera axes expressed in the world frame
    top = -down
    out = {"R": R, "forward": forward}
    if frame == "poster":
        out["yaw"] = math.degrees(math.atan2(forward[0], -forward[2]))
        out["pitch"] = math.degrees(math.atan2(forward[1], math.hypot(forward[0], forward[2])))
        out["roll"] = math.degrees(math.asin(np.clip(right[1], -1, 1)))
    else:
        out["heading"] = math.degrees(math.atan2(forward[0], forward[1])) % 360.0
        out["pitch"] = math.degrees(math.asin(np.clip(forward[2], -1, 1)))
        out["roll"] = math.degrees(math.asin(np.clip(right[2], -1, 1)))
        out["image_top_azimuth"] = math.degrees(math.atan2(top[0], top[1])) % 360.0
    return out


def reference_point(obj, ref):
    """3D point the measured distance refers to."""
    if isinstance(ref, str) and ref == "center":
        return (obj.min(axis=0) + obj.max(axis=0)) / 2.0
    if isinstance(ref, str) and ref == "origin":
        return np.zeros(3)
    ref = np.asarray(ref, dtype=np.float64).ravel()
    return np.append(ref, 0.0) if ref.size == 2 else ref


def distances(cam, ref_pt, frame):
    """3D distance, horizontal distance and (poster frame) perpendicular distance to ref_pt."""
    d = cam - ref_pt
    up = 1 if frame == "poster" else 2
    horizontal = float(np.linalg.norm(np.delete(d, up)))
    perpendicular = float(cam[2] - ref_pt[2]) if frame == "poster" else None
    return float(np.linalg.norm(d)), horizontal, perpendicular


def print_pose(script, cand, frame, unit, origin_geo, ref_pt, ref_name):
    cam = cand["camera"]
    o = describe_orientation(cand["rvec"], frame)
    labels = ("X (right)", "Y (up)", "Z (away from the poster)") if frame == "poster" \
        else ("E", "N", "U")
    print("   Camera position (%s), relative to the origin:" % unit)
    for lab, val in zip(labels, cam):
        print("     %-26s = %9.2f" % (lab, val))
    if frame == "enu" and unit == "m":
        lat, lon, alt = script.ecef_to_geodetic(script.enu_to_ecef(cam, *origin_geo))
        print("   Camera position as lat/lon/alt:  %.7f, %.7f, %.2f m  (ENU origin: %.6f, %.6f, %.2f)"
              % (lat, lon, alt, *origin_geo))
    d3, dh, dp = distances(cam, ref_pt, frame)
    print("   Distance to the reference point (%s):" % ref_name)
    print("     3D                  : %.1f %s" % (d3, unit))
    print("     horizontal          : %.1f %s" % (dh, unit))
    if dp is not None:
        print("     perpendicular (Z)   : %.1f %s" % (dp, unit))
    if frame == "poster":
        print("   The camera points %.1f° %s of the poster normal and %.1f° %s; roll %+.1f° "
              "(+ = right side up)"
              % (abs(o["yaw"]), "to the right" if o["yaw"] >= 0 else "to the left",
                 abs(o["pitch"]), "up" if o["pitch"] >= 0 else "down", o["roll"]))
    else:
        print("   Heading %.1f° (clockwise from North) | pitch %+.1f° (+ = up) | roll %+.1f° "
              "(+ = right side up)" % (o["heading"], o["pitch"], o["roll"]))
        if abs(o["pitch"]) > 80:
            print("   Looking almost vertically: the top of the image points to azimuth %.1f°."
                  % o["image_top_azimuth"])
    print("   Rotation matrix R (world -> camera, OpenCV axes x right, y down, z forward):")
    for row in o["R"]:
        print("     [% .5f % .5f % .5f]" % tuple(row))


# ==========================================================================
# Main
# ==========================================================================


def main():
    script = load_script_module(resolve_path(SCRIPT_FILE))
    if ORIGIN_GEO is not None:                      # script.py's functions read these globals
        script.origin_lat, script.origin_lon, script.origin_alt = ORIGIN_GEO
    origin_geo = (script.origin_lat, script.origin_lon, script.origin_alt)

    img = cv2.imread(str(resolve_path(IMAGE_FILE)))
    if img is None:
        raise SystemExit("Could not open " + IMAGE_FILE)
    print("Image read: %dx%d (width x height)" % (img.shape[1], img.shape[0]))
    if ROTATE is not None:
        img = cv2.rotate(img, ROTATE)
    h, w = img.shape[:2]

    K, dist, calib_size = load_calibration(resolve_path(PARAMS_FILE), img.shape)
    print("Calibration (%dx%d): fx = %.1f, fy = %.1f, cx = %.1f, cy = %.1f"
          % (*calib_size, K[0, 0], K[1, 1], K[0, 2], K[1, 2]))

    if FRAME not in ("poster", "enu"):
        raise SystemExit('FRAME must be "poster" or "enu"')
    names = [p[0] for p in POINTS_3D]
    coords = np.array([p[1:4] for p in POINTS_3D], dtype=np.float64)
    axes = ("X", "Y", "Z") if FRAME == "poster" else ("E", "N", "U")

    if POINTS_2D is None:
        clicked = pick_points(img, names, coords, axes)
    else:
        if len(POINTS_2D) != len(POINTS_3D):
            raise SystemExit("POINTS_2D and POINTS_3D must have the same length")
        clicked = [None if p is None else (float(p[0]), float(p[1])) for p in POINTS_2D]

    print("\nPOINTS_2D = [")
    for name, p in zip(names, clicked):
        print("    %s,  # %s" % ("None" if p is None else "[%.2f, %.2f]" % p, name))
    print("]")

    use = [i for i, p in enumerate(clicked) if p is not None]
    if len(use) < 4:
        raise SystemExit("At least 4 points with pixel coordinates are needed (got %d)." % len(use))
    obj = coords[use]
    pix = np.array([clicked[i] for i in use], dtype=np.float64)
    used_names = [names[i] for i in use]
    print("\n%d points used." % len(use))

    cands, planar = solve_pose(script, obj, pix, K, dist)
    if not cands:
        raise SystemExit("PnP failed (no valid solution). Check the order and units of the ENU "
                         "points and the clicked pixels.")
    if FRAME == "poster":                    # the camera must be on the viewer's side of the poster
        front = [c for c in cands if c["camera"][2] > 0]
        if front:
            cands = front
        else:
            print("WARNING: every solution puts the camera behind the poster plane (Z <= 0). "
                  "Check the point order and that x grows to the right and y upwards.")
    best = cands[0]

    ref_pt = reference_point(obj, MEASURED_REF)
    ref_name = (MEASURED_REF if isinstance(MEASURED_REF, str) else "(%s)" % ", ".join(
        "%.1f" % v for v in np.atleast_1d(MEASURED_REF))) + " = (%s)" % ", ".join(
        "%.1f" % v for v in ref_pt)
    print("\n=== CAMERA POSE (calibrated intrinsics; mean reprojection error %.2f px) ==="
          % best["errors"].mean())
    print_pose(script, best, FRAME, UNIT, origin_geo, ref_pt, ref_name)
    if len(cands) > 1:
        print("\n--- Alternative solution (mean error %.2f px) ---" % cands[1]["errors"].mean())
        print_pose(script, cands[1], FRAME, UNIT, origin_geo, ref_pt, ref_name)
        if cands[1]["errors"].mean() < 3 * best["errors"].mean():
            print("WARNING: the two solutions fit almost equally well (coplanar points) -> the "
                  "pose is ambiguous. Add points at different heights or pick the plausible one.")
    elif planar:
        print("\n(The points are coplanar; only one of the two possible poses is physically valid.)")

    if MEASURED_DISTANCE is not None:
        d3, dh, dp = distances(best["camera"], ref_pt, FRAME)
        print("\n=== COMPARISON WITH THE MEASURED DISTANCE (%.1f %s, to %s) ==="
              % (MEASURED_DISTANCE, UNIT, ref_name))
        rows = [("3D to the reference point", d3), ("horizontal", dh)]
        if dp is not None:
            rows.append(("perpendicular to the poster", dp))
        for label, val in rows:
            print("   %-28s computed %.1f %s | difference %+.1f %s (%+.1f %%)"
                  % (label, val, UNIT, val - MEASURED_DISTANCE, UNIT,
                     100.0 * (val - MEASURED_DISTANCE) / MEASURED_DISTANCE))
        print("   The computed distance scales with the focal length and with the real size of the "
              "points, so a few-% difference may come from either (or from where you measured).")

    print("\nReprojection error per point (px):")
    for name, e in zip(used_names, best["errors"]):
        print("   %-20s %.2f" % (name, e))
    print("   mean %.2f | max %.2f" % (best["errors"].mean(), best["errors"].max()))

    # ---- optional comparison with script.py's own fit (free focal length) ----
    if COMPARE_WITH_SCRIPT_FIT:
        print("\n=== COMPARISON: script.py fit_camera() with free focal length ===")
        undist = cv2.undistortPoints(pix.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
        undist = undist - K[:2, 2] + np.array([w / 2.0, h / 2.0])   # script.py assumes cx,cy = centre
        vfov0 = math.degrees(2.0 * math.atan(h / (2.0 * K[1, 1])))
        try:
            fit = script.fit_camera(vfov0, obj, undist, w, h)
            d = fit["camera_enu"] - best["camera"]
            print("   focal: fit %.1f px | calibrated %.1f px (%+.1f %%)"
                  % (fit["focal_px"], K[1, 1], 100 * (fit["focal_px"] - K[1, 1]) / K[1, 1]))
            print("   camera (x, y, z): (%.3f, %.3f, %.3f) | difference to the calibrated pose: "
                  "%.3f %s (3D)" % (*fit["camera_enu"], np.linalg.norm(d), UNIT))
            print("   orientation difference: %.2f°  | RMSE %.2f px"
                  % (script.rotation_difference_deg(fit["rvec"], best["rvec"]), fit["train_rmse_px"]))
            print("   (A large focal/position difference means the free-focal fit is poorly "
                  "conditioned for these points, e.g. a flat scene; trust the calibrated pose.)")
        except Exception as exc:  # noqa: BLE001
            print("   fit_camera failed:", exc)

    # ---- verification image: green = clicked, red = reprojected ----
    out = img.copy()
    for name, p, q in zip(used_names, pix, best["projected"].reshape(-1, 2)):
        cv2.circle(out, tuple(int(round(v)) for v in p), 8, (0, 255, 0), 2)
        cv2.circle(out, tuple(int(round(v)) for v in q), 4, (0, 0, 255), -1)
        cv2.putText(out, name, (int(p[0]) + 10, int(p[1]) - 10), FONT, 0.7, (0, 255, 0), 2)
    #out_path = OUTPUT_IMAGE or str(Path(IMAGE_FILE).with_name(Path(IMAGE_FILE).stem + "_pose.jpg"))
    #cv2.imwrite(out_path, out)
    #print("\nVerification image saved to", out_path, "(green = clicked, red = reprojected)")
    if SHOW_RESULT:
        plt.figure(figsize=(12, 8))
        plt.imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        plt.title("green = clicked | red = reprojected")
        plt.show()


if __name__ == "__main__":
    sys.exit(main())