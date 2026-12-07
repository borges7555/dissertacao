#!/usr/bin/env python3
"""Click tool: build image <-> world point correspondences for the DLR real test.

Shows the original aerial photo (left) and the georeferenced DOP orthophoto (right).
For each distinctive point you click the SAME feature in both images and press
Enter. The tool converts the DOP click to UTM (X, Y) with the GeoTIFF geotransform,
reads Z from the DSM, and appends one row to a CSV:

    id,col,row,X,Y,Z

(col,row = pixel coordinates in the original photo, X,Y,Z = UTM metres.)

Usage:
  python click_correspondences.py --image photos/022_4K0G0816.jpg \\
      --dop dop/022_4K0G0816.tif --dsm dsm/022_4K0G0816.tif \\
      --metadata metadata.json --out points_022.csv

With --metadata the approximate footprint of the photo is drawn on the DOP
(a hint to find the right area; it ignores lens distortion and uses a flat
ground at the DSM height below the camera). The image name defaults to the photo's
file stem, or give --name.

If --out already exists its points are loaded, so you can continue a session.

Controls
  left click        place the pending point in the panel under the cursor
                    (click again in the same panel to move it)
  Enter  or  a      accept the pair (needs one pending point in each panel)
  u                 undo the last accepted pair
  x                 discard the pending points
  scroll wheel      zoom around the cursor (zoom in a lot for sub-pixel accuracy)
  toolbar pan/zoom  work as usual; clicks are ignored while a toolbar tool is active
  q                 save and quit

Tips: choose 15-20 points spread over the whole photo, including the corners;
use ground-level features (road markings, crossing corners, field corners)
rather than rooftops or treetops, which are displaced in an orthophoto.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from PIL import Image

# turn off matplotlib's default key bindings so they do not clash with ours
for _key in list(plt.rcParams):
    if _key.startswith("keymap."):
        plt.rcParams[_key] = []


# --------------------------------------------------------------------------
# Raster helpers
# --------------------------------------------------------------------------


def read_raster_for_display(src):
    """Return an array suitable for imshow (RGB uint8/float, or 2D for 1 band)."""
    bands = [1, 2, 3] if src.count >= 3 else [1]
    arr = src.read(bands)
    if src.dtypes[0] != "uint8":
        arr = arr.astype(np.float32)
        lo, hi = np.nanpercentile(arr, [2, 98])
        arr = np.clip((arr - lo) / max(hi - lo, 1e-9), 0, 1)
    arr = np.moveaxis(arr, 0, -1)
    return arr[..., 0] if arr.shape[-1] == 1 else arr


def sample_dsm(dsm, x, y):
    """Z from the DSM at UTM (x, y); None if outside the raster or nodata."""
    b = dsm.bounds
    if not (b.left <= x <= b.right and b.bottom <= y <= b.top):
        return None
    z = float(next(dsm.sample([(x, y)]))[0])
    if not np.isfinite(z) or (dsm.nodata is not None and z == dsm.nodata):
        return None
    return z


def footprint_on_ground(metadata_path, name, dsm, width, height):
    """Approximate ground footprint (4 UTM corners) of the photo, or None.

    Casts the 4 corner rays with the DLR model (no distortion) onto a horizontal
    plane at the DSM height below the camera."""
    entries = json.load(open(metadata_path, encoding="utf-8"))
    entry = next((e for e in entries if e["Image name"] == name), None)
    if entry is None:
        print(f"[footprint] '{name}' not found in {metadata_path}; skipping footprint")
        return None
    nums = lambda t: np.array([float(v) for v in str(t).split(",")])
    R = nums(entry["GroundToImageRotation Matrix R"]).reshape(3, 3)
    T = nums(entry["Position T"])
    f = float(entry["FocalLength in pixel"])
    pp = nums(entry["Principal Point"])
    z0 = sample_dsm(dsm, T[0], T[1])
    if z0 is None:
        print("[footprint] no DSM value under the camera; skipping footprint")
        return None
    corners = []
    for cx, cy in [(0, 0), (width, 0), (width, height), (0, height)]:
        u, v = cx - pp[0], cy - pp[1]
        d = R.T @ np.array([-u, v, -f])      # ray direction in ground coordinates
        s = (z0 - T[2]) / d[2]
        corners.append((T + s * d)[:2])
    return np.array(corners)


# --------------------------------------------------------------------------
# Interactive tool
# --------------------------------------------------------------------------


class Clicker:
    def __init__(self, photo, dop_img, dop_src, dsm_src, out_csv, footprint=None):
        self.dop_src, self.dsm_src, self.out_csv = dop_src, dsm_src, Path(out_csv)
        self.pairs = []            # dicts: col,row,X,Y,Z,dcol,drow
        self.pending = {"img": None, "dop": None}
        self.artists = []

        self.fig, (self.ax_img, self.ax_dop) = plt.subplots(1, 2, figsize=(17, 8.5))
        self.ax_img.imshow(photo)
        self.ax_img.set_title("Original photo")
        self.ax_dop.imshow(dop_img, cmap="gray")
        self.ax_dop.set_title("DOP (georeferenced)")
        for ax in (self.ax_img, self.ax_dop):
            ax.set_autoscale_on(False)

        if footprint is not None:
            px = [self.xy_to_dop_px(x, y) for x, y in footprint]
            px.append(px[0])
            self.ax_dop.plot([p[0] for p in px], [p[1] for p in px], "-", color="yellow",
                             lw=1.5, label="approx. footprint")
            self.ax_dop.legend(loc="upper right")

        self.load_existing()
        self.refresh()
        c = self.fig.canvas
        c.mpl_connect("button_press_event", self.on_click)
        c.mpl_connect("key_press_event", self.on_key)
        c.mpl_connect("scroll_event", self.on_scroll)

    # --- coordinate conversions (imshow coordinates: pixel centres at integers) ---
    def dop_px_to_xy(self, col, row):
        return self.dop_src.transform * (col + 0.5, row + 0.5)

    def xy_to_dop_px(self, x, y):
        col, row = ~self.dop_src.transform * (x, y)
        return col - 0.5, row - 0.5

    # --- persistence ---
    def load_existing(self):
        if not self.out_csv.exists():
            return
        with open(self.out_csv, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                X, Y = float(r["X"]), float(r["Y"])
                dcol, drow = self.xy_to_dop_px(X, Y)
                self.pairs.append({"col": float(r["col"]), "row": float(r["row"]),
                                   "X": X, "Y": Y, "Z": float(r["Z"]),
                                   "dcol": dcol, "drow": drow})
        print(f"Loaded {len(self.pairs)} existing points from {self.out_csv}")

    def save(self):
        with open(self.out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "col", "row", "X", "Y", "Z"])
            for i, p in enumerate(self.pairs, 1):
                w.writerow([i, f"{p['col']:.3f}", f"{p['row']:.3f}",
                            f"{p['X']:.3f}", f"{p['Y']:.3f}", f"{p['Z']:.3f}"])

    # --- drawing ---
    def refresh(self):
        for a in self.artists:
            a.remove()
        self.artists = []
        for i, p in enumerate(self.pairs, 1):
            for ax, x, y in ((self.ax_img, p["col"], p["row"]),
                             (self.ax_dop, p["dcol"], p["drow"])):
                self.artists.append(ax.plot(x, y, "+", color="red", ms=14, mew=1.5)[0])
                self.artists.append(ax.annotate(str(i), (x, y), color="red", fontsize=11,
                                                xytext=(6, 6), textcoords="offset points"))
        for key, ax in (("img", self.ax_img), ("dop", self.ax_dop)):
            if self.pending[key] is not None:
                x, y = self.pending[key]
                self.artists.append(ax.plot(x, y, "x", color="cyan", ms=14, mew=2)[0])
        have = lambda k: "set" if self.pending[k] is not None else "-"
        self.fig.suptitle(f"points: {len(self.pairs)}   |   pending: photo {have('img')}, "
                          f"DOP {have('dop')}   |   Enter = accept, u = undo, x = discard, q = quit")
        self.fig.canvas.draw_idle()

    # --- events ---
    def toolbar_active(self):
        tb = getattr(self.fig.canvas, "toolbar", None)
        return tb is not None and str(getattr(tb, "mode", "")) not in ("", "_Mode.NONE")

    def on_click(self, event):
        if event.button != 1 or event.inaxes is None or self.toolbar_active():
            return
        if event.inaxes is self.ax_img:
            self.pending["img"] = (event.xdata, event.ydata)
        elif event.inaxes is self.ax_dop:
            self.pending["dop"] = (event.xdata, event.ydata)
        else:
            return
        self.refresh()

    def on_key(self, event):
        key = event.key
        if key in ("enter", "a"):
            self.accept()
        elif key == "u" and self.pairs:
            self.pairs.pop()
            self.save()
            self.refresh()
        elif key == "x":
            self.pending = {"img": None, "dop": None}
            self.refresh()
        elif key == "q":
            self.save()
            plt.close(self.fig)

    def accept(self):
        if self.pending["img"] is None or self.pending["dop"] is None:
            print("Need one pending point in each panel before accepting.")
            return
        dcol, drow = self.pending["dop"]
        X, Y = self.dop_px_to_xy(dcol, drow)
        Z = sample_dsm(self.dsm_src, X, Y)
        if Z is None:
            print("No DSM value at that location (outside the DSM or nodata); pick another point.")
            return
        col, row = self.pending["img"]
        self.pairs.append({"col": col, "row": row, "X": X, "Y": Y, "Z": Z,
                           "dcol": dcol, "drow": drow})
        self.pending = {"img": None, "dop": None}
        self.save()
        print(f"#{len(self.pairs)}: pixel ({col:.1f}, {row:.1f}) -> UTM ({X:.2f}, {Y:.2f}, {Z:.2f})")
        self.refresh()

    def on_scroll(self, event):
        ax = event.inaxes
        if ax is None:
            return
        scale = 0.7 if event.button == "up" else 1 / 0.7
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        ax.set_xlim(event.xdata + (x0 - event.xdata) * scale, event.xdata + (x1 - event.xdata) * scale)
        ax.set_ylim(event.ydata + (y0 - event.ydata) * scale, event.ydata + (y1 - event.ydata) * scale)
        self.fig.canvas.draw_idle()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="original aerial photo (jpg)")
    ap.add_argument("--dop", required=True, help="DOP GeoTIFF (reference orthophoto)")
    ap.add_argument("--dsm", required=True, help="DSM GeoTIFF (Z values, same CRS as the DOP)")
    ap.add_argument("--out", help="output CSV (default: points_<image stem>.csv)")
    ap.add_argument("--metadata", help="metadata.json, to draw the approximate footprint on the DOP")
    ap.add_argument("--name", help="image name in metadata.json (default: image file stem)")
    args = ap.parse_args()

    image_path = Path(args.image)
    out_csv = args.out or f"points_{image_path.stem}.csv"
    photo = np.asarray(Image.open(image_path))
    height, width = photo.shape[:2]

    with rasterio.open(args.dop) as dop_src, rasterio.open(args.dsm) as dsm_src:
        dop_img = read_raster_for_display(dop_src)
        footprint = None
        if args.metadata:
            footprint = footprint_on_ground(args.metadata, args.name or image_path.stem,
                                            dsm_src, width, height)
        clicker = Clicker(photo, dop_img, dop_src, dsm_src, out_csv, footprint)
        plt.show()
        clicker.save()
    print(f"Saved {len(clicker.pairs)} points to {out_csv}")


if __name__ == "__main__":
    sys.exit(main())
