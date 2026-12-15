"""Manually adjust auto-generated labels in BOTH the camera image and the lidar BEV.

Loads an ``annotations/yolo.json`` (from yolo_to_lidar.py) and opens a two-panel
editor per sync pair:

    [ D435 color + 2D boxes ]      [ lidar BEV + top-down boxes ]

The camera 2D box (``bbox_xyxy``, color pixels) and the lidar box (``lateral`` /
``forward``, meters) are edited INDEPENDENTLY — drag to move a box, drag a corner to
resize — because the auto camera->lidar projection is sometimes wrong (depth/frustum
noise) and you must be able to fix the lidar box directly, not only the image box.
Press ``r`` to re-derive the selected box's lidar footprint from its (possibly
just-edited) camera box when you DO want them consistent.

Keys
----
  click        select the box under the cursor (smallest box wins when they overlap;
               click the SAME spot again to cycle to the box underneath)
  drag         move the selected box; drag a corner (cyan handles) to resize
  a            add a box: click-drag a new rectangle in either panel
  d            delete the selected box
  l            cycle the selected box's label (--classes order)
  1-9          set the selected box's label directly (1=first --classes entry, etc.)
  r            re-project selected camera box -> lidar footprint (lidar-in-frustum)
  c            seed THIS frame from the PREVIOUS (just-verified) frame's boxes, each re-snapped to this
               frame's lidar cluster; REPLACES this frame's boxes. On-demand per frame: press c to get a
               head-start then adjust by hand, or skip it to label from scratch as before.
  n / p        next / previous pair
  s            save annotations
  q            quit (prompts if unsaved)

Run::

    python code/sync/src/camera_projection/edit_labels.py \
        -d 2026.05.08/17-34-27 --annotations res/.../annotations/yolo.json
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_SYNC_DIR = _THIS_DIR.parent
_CALIB_DIR = _SYNC_DIR / "calibration"
for _p in (_SYNC_DIR, _THIS_DIR, _CALIB_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from lib.dataset_config import add_dataset_arguments, apply_dataset_config  # noqa: E402
from lib.camera_io import DEFAULT_COLOR_TOPIC  # noqa: E402
from annotations import empty_annotations, load_annotations, save_annotations  # noqa: E402
from yolo_to_lidar import (  # noqa: E402
    _bev_window,
    _color_box_to_depth,
    _extract_frames,
    _frame_cache_dir,
    _lidar_frustum_box,
    _lidar_points_at,
)

DEFAULT_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
CAM_TOL_PX = 15.0     # corner-grab tolerance, camera panel (pixels)
LID_TOL_M = 0.5       # corner-grab tolerance, lidar panel (meters)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--calibration_json", default=None)
    p.add_argument("--camera_bag", default=None)
    p.add_argument("--camera_index", default=None)
    p.add_argument("--camera_sync_csv", default=None)
    p.add_argument("--lidar_pcap", default=None)
    p.add_argument("--lidar_metadata", default=None)
    p.add_argument("--annotations", default=None,
                   help="Annotations JSON to edit (default: <calib dir>/annotations/yolo.json).")
    p.add_argument("--output_annotations", default=None,
                   help="Where to save (default: overwrite --annotations).")
    p.add_argument("--pairs", type=int, nargs="+", default=None,
                   help="Pairs to edit (default: those present in the annotations).")
    p.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES,
                   help="Label set cycled by the 'l' key / used for new boxes.")
    p.add_argument("--max_depth_m", type=float, default=20.0)
    p.add_argument("--min_lidar_pts", type=int, default=6)
    p.add_argument("--lidar_gap_m", type=float, default=2.0)
    p.add_argument("--frame_cache", default=None)
    p.add_argument("--depth_dir", default=None,
                   help="Dir of locally-extracted D435 depth PNGs ({camera_depth_idx:06d}.png); "
                        "enables the 4th panel = lidar (colored) vs D435 depth (gray) overlap view.")
    # radar panel (dense BEV heatmap, same loader as adjust_box3d.py / make_video RadarLoader)
    p.add_argument("--radar", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--radar_h5", default="/Users/juntingdeng/CMU/Research/mobile_data_local/2026.05.11/radar/2026.05.11-21.37.07.h5")
    p.add_argument("--cfg_file", default=None)   # resolved from common.CFG if None
    p.add_argument("--sync_csv", default="sync/res/2026.05.11/21.37.07/sync_pairs.csv")
    p.add_argument("--sync_summary", default="sync/res/2026.05.11/21.37.07/sync_summary.json")
    p.add_argument("--radar_percentile", type=float, default=99.9)
    p.add_argument("--radar_bev_res", type=float, default=0.2)
    p.add_argument("--radar_doppler_mode", default="all", choices=["all", "moving", "static"])
    p.add_argument("--radar_processing", default="legacy", choices=["legacy", "ti"])
    p.add_argument("--prefill", action=argparse.BooleanOptionalAction, default=True,
                   help="Pre-compute every pair's radar BEV at startup (disk-cached under <frame_cache>/radar/) so "
                        "frame-switching has no first-view ~5s lag. Cached pairs are skipped, so re-launches are fast. "
                        "--no-prefill reverts to lazy per-view compute.")
    p.add_argument("--dry_render", default=None, metavar="OUT.png",
                   help="Headless: render the first pair to this PNG and exit (no GUI).")
    add_dataset_arguments(p)
    return p


def _load_pair_rows(csv_path: Path) -> Dict[int, dict]:
    import csv as _csv

    rows: Dict[int, dict] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in _csv.DictReader(f):
            rows[int(row["pair_idx"])] = row
    return rows


def reproject_camera_box(box: dict, lidar_pts, lid2cam, dcal, ccal, *,
                         min_pts: int, gap_m: float) -> bool:
    """Re-derive ``box`` lidar footprint from its camera ``bbox_xyxy`` (lidar-in-frustum).

    Returns True and updates lateral/forward in place on success; False if the box has
    no camera box or too few lidar points fall in the frustum.
    """
    xyxy = box.get("bbox_xyxy")
    if xyxy is None:
        return False
    dbox = _color_box_to_depth(xyxy, ccal, dcal)
    lb = _lidar_frustum_box(lidar_pts, lid2cam, dcal, dbox, min_pts=min_pts, gap_m=gap_m)
    if lb is None:
        return False
    box["lateral"] = lb["lateral"]
    box["forward"] = lb["forward"]
    if lb.get("box3d") is not None:
        box["box3d"] = lb["box3d"]
    box["n_depth_points"] = lb["n_depth_points"]
    box["median_depth_m"] = lb["median_depth_m"]
    box["source"] = "manual_reproject"
    return True


def _rect_of(box: dict, kind: str) -> Optional[List[float]]:
    """Return [xa, ya, xb, yb] (min<max) in the given panel's coords, or None."""
    if kind == "cam":
        xy = box.get("bbox_xyxy")
        if xy is None:
            return None
        x0, y0, x1, y1 = xy
    else:
        if "lateral" not in box or "forward" not in box:
            return None
        x0, x1 = box["lateral"]
        y0, y1 = box["forward"]
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def _write_rect(box: dict, kind: str, r: List[float]) -> None:
    xa, ya, xb, yb = r
    if kind == "cam":
        box["bbox_xyxy"] = [min(xa, xb), min(ya, yb), max(xa, xb), max(yb, ya)]
    else:
        box["lateral"] = [min(xa, xb), max(xa, xb)]
        box["forward"] = [min(ya, yb), max(ya, yb)]


def _hit_handle(r: List[float], x: float, y: float, tol: float) -> Optional[str]:
    """Which part of rect r=[xa,ya,xb,yb] is at (x,y): a corner, 'move', or None.

    Corners get a ``tol`` grab radius; 'move' requires the click STRICTLY inside the
    box (no padding) so two adjacent boxes don't both claim the gap between them.
    """
    xa, ya, xb, yb = r
    corners = {"a": (xa, ya), "b": (xb, ya), "c": (xa, yb), "d": (xb, yb)}
    for name, (cx, cy) in corners.items():
        if abs(x - cx) <= tol and abs(y - cy) <= tol:
            return name
    if xa <= x <= xb and ya <= y <= yb:
        return "move"
    return None


def _candidate_key(r: List[float], handle: str, x: float, y: float):
    """Sort key so the best box under (x,y) wins: corners first (closest corner),
    then the SMALLEST containing box (tie-break: nearest center)."""
    xa, ya, xb, yb = r
    if handle in ("a", "b", "c", "d"):
        cx, cy = {"a": (xa, ya), "b": (xb, ya), "c": (xa, yb), "d": (xb, yb)}[handle]
        return (0, (x - cx) ** 2 + (y - cy) ** 2)
    area = abs((xb - xa) * (yb - ya))
    mx, my = 0.5 * (xa + xb), 0.5 * (ya + yb)
    return (1, area, (x - mx) ** 2 + (y - my) ** 2)


def _apply_drag(r0: List[float], handle: str, dx: float, dy: float) -> List[float]:
    """New rect from start rect r0 given the grabbed handle and mouse delta."""
    xa, ya, xb, yb = r0
    if handle == "move":
        return [xa + dx, ya + dy, xb + dx, yb + dy]
    if handle == "a":  # (xa,ya)
        return [xa + dx, ya + dy, xb, yb]
    if handle == "b":  # (xb,ya)
        return [xa, ya + dy, xb + dx, yb]
    if handle == "c":  # (xa,yb)
        return [xa + dx, ya, xb, yb + dy]
    if handle == "d":  # (xb,yb)
        return [xa, ya, xb + dx, yb + dy]
    return r0


class LabelEditor:
    def __init__(self, args, calib, objects, plan, color_map, lidar_source, lidar_meta):
        self.args = args
        self.objects = objects            # {str(pid): [box, ...]}
        self.plan = plan                  # [(pid, c_idx, l_idx), ...]
        self.color_map = color_map
        self.lidar_source = lidar_source
        self.lidar_meta = lidar_meta
        self.classes = args.classes
        # prefer the ICP-refined extrinsic (camera_to_lidar_auto, RMS 41mm) over the coarse hand-pick
        # (camera_to_lidar, RMS 1.34m); overlay.py already uses _auto. Affects the 'r' reproject key.
        _c2l = calib.get("camera_to_lidar_auto") or calib["camera_to_lidar"]
        self.lid2cam = np.linalg.inv(np.asarray(_c2l, float))
        di, ci = calib["intrinsics"], calib["color_intrinsics"]
        self.dcal = (di["fx"], di["fy"], di["cx"], di["cy"])
        self.ccal = (ci["fx"], ci["fy"], ci["cx"], ci["cy"])
        self.i = 0
        self.selected: Optional[int] = None
        self.dirty = False
        self._add_mode = False
        self._drag = None                 # {box, kind, handle, r0, x0, y0}
        self._pending_add = None          # {kind, x0, y0}
        self._last_click = None           # (kind, x, y) for click-again-to-cycle
        self._cycle = 0                   # index into overlapping candidates
        self._lidar_cache: Dict[int, np.ndarray] = {}
        self._depth_cache: Dict[int, np.ndarray] = {}   # D435 depth image (meters) per camera_depth_idx, RAM-cached
        self._depth_scale = float(calib.get("depth_scale", 0.001))
        self._depth_range = 20.0                        # validate_calibration default: gray depth shown to 20 m
        self._elev_cbar = None                          # range colorbar (distance indicator) on the 4th panel
        self._range_cache: Dict[int, object] = {}       # native lidar range image (video view) per lidar idx
        self._range_crop = None                         # (r0,r1,c0,c1) cropping the range image to the camera FOV
        _di = calib["intrinsics"]
        self._depth_wh = (int(_di.get("width", 848)), int(_di.get("height", 480)))
        self.fig = self.ax_cam = self.ax_lid = self.ax_radar = self.ax_elev = self.ax_video = None
        # --- radar panel: reuse the dense-BEV-heatmap loader (same as adjust_box3d / make_video) ---
        self._radar_cache: Dict[int, object] = {}
        self._radar_disk = None                                  # persist radar BEVs on disk (~5s DSP -> once ever)
        if getattr(args, "frame_cache", None):
            self._radar_disk = Path(args.frame_cache) / "radar"
            self._radar_disk.mkdir(parents=True, exist_ok=True)
        self.radar_loader = self.radar_R = None
        if getattr(args, "radar", True):
            try:
                if not args.cfg_file:
                    import sys as _s, os as _o
                    _s.path.insert(0, _o.path.join(_o.path.dirname(__file__), "..", "fusion", "radar_first"))
                    import common as _c            # noqa: E402
                    args.cfg_file = _c.CFG
                from yolo_to_lidar import _radar_setup  # noqa: E402
                self.radar_loader, self.radar_R = _radar_setup(
                    args, calib, doppler_mode=args.radar_doppler_mode, processing=args.radar_processing)
            except Exception as exc:  # noqa: BLE001
                print(f"radar panel unavailable ({exc}); editing without radar.")

    # --- data helpers ---
    def pid(self) -> int:
        return self.plan[self.i][0]

    def boxes(self) -> List[dict]:
        return self.objects.setdefault(str(self.pid()), [])

    def lidar_points(self, pid: int) -> np.ndarray:
        if pid not in self._lidar_cache:
            l_idx = dict((p, l) for p, _c, l, _d in self.plan)[pid]
            try:
                self._lidar_cache[pid] = _lidar_points_at(self.lidar_source, self.lidar_meta, l_idx)
            except Exception:  # noqa: BLE001
                self._lidar_cache[pid] = np.empty((0, 3))
        return self._lidar_cache[pid]

    def radar_panel(self, pid: int):
        """Cached (bev_heatmap, lat_axis, fwd_axis, peak_fwd, peak_lat) for a pair, or None. DISK-cached under
        <frame_cache>/radar/ so the ~5 s/frame radar BEV DSP runs ONCE ever -> fast frame transitions."""
        if not self.radar_loader:
            return None
        if pid in self._radar_cache:
            return self._radar_cache[pid]
        dpath = (self._radar_disk / f"radar_{pid}.npz") if self._radar_disk else None
        if dpath is not None and dpath.exists():
            try:
                z = np.load(dpath)
                res = (z["bev"], z["la"], z["fa"], z["rf"], z["rl"])
                self._radar_cache[pid] = res
                return res
            except Exception:  # noqa: BLE001
                pass
        from yolo_to_lidar import _radar_panel, _peaks_from_bev  # noqa: E402
        try:
            bev, la, fa = _radar_panel(self.radar_loader, pid)
            rf, rl = _peaks_from_bev(bev, la, fa, self.radar_R, self.args.radar_percentile)
            res = (bev, la, fa, rf, rl)
            if dpath is not None:
                try: np.savez_compressed(dpath, bev=bev, la=la, fa=fa, rf=rf, rl=rl)
                except Exception: pass  # noqa: BLE001
        except Exception as exc:  # noqa: BLE001
            print(f"  pair {pid}: radar load failed ({exc}).")
            res = None
        self._radar_cache[pid] = res
        return res

    def depth_panel(self, d_idx: int):
        """D435 depth image (meters) for camera_depth_idx, from the local depth PNG dir (fast, RAM-cached).
        Returns the (H, W) float32 depth-in-meters array, or None if unavailable."""
        if d_idx < 0 or not getattr(self.args, "depth_dir", None):
            return None
        if d_idx in self._depth_cache:
            return self._depth_cache[d_idx]
        import cv2  # noqa: E402
        res = None
        png = Path(self.args.depth_dir) / f"{d_idx:06d}.png"
        try:
            raw = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)   # 16-bit depth (raw units * depth_scale -> meters)
            if raw is not None:
                res = raw.astype(np.float32) * self._depth_scale
        except Exception as exc:  # noqa: BLE001
            print(f"  depth {d_idx}: load failed ({exc}).")
        self._depth_cache[d_idx] = res
        return res

    def range_panel(self, l_idx: int):
        """Native Ouster range image (row = beam channel, col = azimuth) = make_video's 'range' view, cropped to
        the camera's HFOV x VFOV so it covers the SAME view area as the depth-overlay panel. Cheap (~5 ms),
        RAM-cached. Returns (img, vmin, vmax) or None."""
        if l_idx in self._range_cache:
            return self._range_cache[l_idx]
        from lib.lidar_io import _scan_from_scan_set, scan_to_xyz, destagger_array  # noqa: E402
        from lib.bev_render import scan_to_range_panel, lidar_panel_color_limits  # noqa: E402
        try:
            scan = _scan_from_scan_set(self.lidar_source[int(l_idx)])
            refl = scan_to_range_panel(self.lidar_meta, scan)          # (H, W) destaggered reflectivity
            if self._range_crop is None:                               # crop to camera FOV, computed once
                xyz = scan_to_xyz(self.lidar_meta, scan)
                X = destagger_array(self.lidar_meta, xyz[:, :, 0])
                Y = destagger_array(self.lidar_meta, xyz[:, :, 1])
                Z = destagger_array(self.lidar_meta, xyz[:, :, 2])
                valid = np.isfinite(X) & (np.abs(X) + np.abs(Y) > 1e-3)
                az = np.degrees(np.arctan2(Y, X))                      # 0 = fwd, + = left
                el = np.degrees(np.arctan2(Z, np.hypot(X, Y)))         # + = up
                colaz = np.nanmedian(np.where(valid, az, np.nan), axis=0)
                rowel = np.nanmedian(np.where(valid, el, np.nan), axis=1)
                fx, fy = self.dcal[0], self.dcal[1]; w0, h0 = self._depth_wh
                hfov = np.degrees(2 * np.arctan((w0 / 2) / fx))        # camera horizontal / vertical FOV
                vfov = np.degrees(2 * np.arctan((h0 / 2) / fy))
                cols = np.where(np.abs(colaz) <= hfov / 2)[0]
                rows = np.where(np.abs(rowel) <= vfov / 2)[0]
                self._range_crop = ((int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1)
                                    if cols.size and rows.size else (0, refl.shape[0], 0, refl.shape[1]))
            r0, r1, c0, c1 = self._range_crop
            img = refl[r0:r1, c0:c1]
            vmin, vmax = lidar_panel_color_limits(img, "range")
            res = (img, vmin, vmax)
        except Exception as exc:  # noqa: BLE001
            print(f"  lidar {l_idx}: range image failed ({exc}).")
            res = None
        self._range_cache[l_idx] = res
        return res

    # --- drawing ---
    def draw(self) -> None:
        from matplotlib.patches import Rectangle

        pid, c_idx, l_idx, d_idx = self.plan[self.i]
        boxes = self.boxes()
        self.ax_cam.clear()
        self.ax_lid.clear()
        self.ax_radar.clear()
        self.ax_elev.clear()
        self.ax_video.clear()

        color = self.color_map.get(c_idx)
        if color is not None:
            self.ax_cam.imshow(color)
        self.ax_cam.set_title(f"pair {pid}: camera (2D boxes)  [{self.i+1}/{len(self.plan)}]")
        self.ax_cam.axis("off")
        if color is not None:                       # FIXED camera view: lock to image, never auto-zoom to
            h, w = color.shape[:2]                  # a box drawn past the image edge
            self.ax_cam.set_xlim(-0.5, w - 0.5)
            self.ax_cam.set_ylim(h - 0.5, -0.5)
            self.ax_cam.set_autoscale_on(False)

        pts = self.lidar_points(pid)
        if pts.size:
            m = np.linalg.norm(pts[:, :2], axis=1) <= self.args.max_depth_m
            self.ax_lid.scatter(pts[m, 1], pts[m, 0], s=2, c="0.6")
        rd = self.radar_panel(pid)        # dense radar BEV heatmap + strong-return peaks (lidar frame)
        if rd is not None:
            _bev, _la, _fa, rpf, rpl = rd
            self.ax_lid.scatter(rpl, rpf, s=16, marker="x", c="0.3", linewidths=1.0, zorder=2)  # radar peaks
        # FIXED BEV window (no per-frame auto-zoom): detector-grid region, cars at a usable size for editing.
        _fwd = min(32.0, self.args.max_depth_m); _half = min(16.0, self.args.max_depth_m / 2.0)
        xhi, xlo, fy0, fy1 = _half, -_half, 0.0, _fwd
        self.ax_lid.set_xlim(xhi, xlo)
        self.ax_lid.set_ylim(fy0, fy1)
        self.ax_lid.set_aspect("equal")
        self.ax_lid.set_xlabel("Lateral Y (m)")
        self.ax_lid.set_ylabel("Forward X (m)")
        self.ax_lid.set_title(f"pair {pid}: lidar BEV (x = radar strong-return peaks)")

        # ---- RADAR panel: dense radar BEV heatmap warped to the lidar frame (editable) ----
        self.ax_radar.set_facecolor("0.08")
        if rd is not None:
            _bev, _la, _fa, rpf, rpl = rd
            RL, RF = np.meshgrid(_la, _fa)
            LF = self.radar_R[0, 0]*RF + self.radar_R[0, 1]*RL + self.radar_R[0, 3]
            LL = self.radar_R[1, 0]*RF + self.radar_R[1, 1]*RL + self.radar_R[1, 3]
            self.ax_radar.pcolormesh(LL, LF, _bev, cmap="viridis", shading="gouraud", zorder=1)
            self.ax_radar.scatter(rpl, rpf, s=12, c="white", marker="x", linewidths=0.8, zorder=3)  # strong returns
        self.ax_radar.set_xlim(xhi, xlo)
        self.ax_radar.set_ylim(fy0, fy1)
        self.ax_radar.set_aspect("equal")
        self.ax_radar.set_xlabel("Lateral Y (m)")
        self.ax_radar.set_title(f"pair {pid}: RADAR BEV heatmap (x=strong return) -- editable")

        # ---- DEPTH-OVERLAY panel: lidar (colored by range) vs D435 depth (gray), reused from
        # validate_calibration.py. camera_to_lidar(_auto) is solved in the DEPTH optical frame, so project
        # lidar with DEPTH intrinsics (self.dcal) onto the depth image. Overlap = good calib.
        self.ax_elev.set_facecolor("0.0")
        self._elev_proj = None
        depth_m = self.depth_panel(d_idx)
        R = self._depth_range
        if depth_m is not None:
            h, w = depth_m.shape
            disp = np.where((depth_m > 0.3) & (depth_m < R), depth_m, np.nan)
            self.ax_elev.imshow(disp, cmap="gray", aspect="auto")
            sc = None
            if pts.size:
                fx, fy, cx, cy = self.dcal
                # NO range cutoff: show every lidar point that falls in the camera FOV, however far
                # (only filtered by in-front-of-camera + inside the image, below).
                pc = pts @ self.lid2cam[:3, :3].T + self.lid2cam[:3, 3]   # lidar -> depth optical frame
                z = pc[:, 2]; fr = z > 0.1
                u = fx * pc[fr, 0] / z[fr] + cx; v = fy * pc[fr, 1] / z[fr] + cy
                inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
                sc = self.ax_elev.scatter(u[inb], v[inb], s=4, c=z[fr][inb], cmap="turbo",
                                          vmin=0, vmax=self.args.max_depth_m, alpha=0.8, zorder=2)
                self._elev_proj = (fx, fy, cx, cy, w, h)
            self.ax_elev.set_xlim(0, w); self.ax_elev.set_ylim(h, 0)
            if sc is not None:                          # distance indicator: fixed 0..max_depth range colorbar
                if self._elev_cbar is None:
                    self._elev_cbar = self.fig.colorbar(sc, ax=self.ax_elev, fraction=0.045, pad=0.01)
                    self._elev_cbar.set_label("lidar range (m)", fontsize=8)
                    self._elev_cbar.ax.tick_params(labelsize=7)
                else:
                    self._elev_cbar.update_normal(sc)
            self.ax_elev.set_title(f"pair {pid}: lidar (color) vs D435 depth (gray) -- overlap = good calib")
        else:
            self.ax_elev.text(0.5, 0.5, "no depth\n(pass --depth_dir)", ha="center", va="center",
                              color="0.6", transform=self.ax_elev.transAxes)
            self.ax_elev.set_title(f"pair {pid}: depth overlay (needs --depth_dir)")
        self.ax_elev.set_xticks([]); self.ax_elev.set_yticks([])
        self.ax_elev.set_box_aspect(1)                  # square box (keep the cell width)

        # ---- VIDEO-VIEW panel: native lidar range image (reflectivity, make_video 'range' view) cropped to the
        # camera FOV = same view area as the 4th panel. Shows the raw row-by-row scan of the same scene.
        rvid = self.range_panel(l_idx)
        if rvid is not None:
            vimg, vmn, vmx = rvid
            self.ax_video.imshow(vimg, origin="upper", cmap="viridis", vmin=vmn, vmax=vmx, aspect="auto")
        self.ax_video.set_xticks([]); self.ax_video.set_yticks([])
        self.ax_video.set_box_aspect(1)                 # square box (keep the cell width)
        self.ax_video.set_title(f"pair {pid}: lidar range image (video view, camera FOV)")

        # Draw unselected boxes first, then the selected one ON TOP (so an active box
        # is never hidden under an adjacent one's edges).
        order = [j for j in range(len(boxes)) if j != self.selected]
        if self.selected is not None and 0 <= self.selected < len(boxes):
            order.append(self.selected)
        for j in order:
            b = boxes[j]
            sel = (j == self.selected)
            ec = "cyan" if sel else str(b.get("color", "red"))
            lw = 3.0 if sel else 1.8
            rc = _rect_of(b, "cam")
            if rc is not None:
                self.ax_cam.add_patch(Rectangle((rc[0], rc[1]), rc[2] - rc[0], rc[3] - rc[1],
                                                fill=False, ec=ec, lw=lw, zorder=5 if sel else 3))
                self.ax_cam.text(rc[0], max(0, rc[1] - 4), b.get("label", ""), color=ec, fontsize=9)
                if sel:  # corner handles so resize targets are visible
                    self.ax_cam.scatter([rc[0], rc[2], rc[0], rc[2]], [rc[1], rc[1], rc[3], rc[3]],
                                        s=30, c="cyan", edgecolors="k", zorder=6)
            rl = _rect_of(b, "lid")
            if rl is not None:
                for axb in (self.ax_lid, self.ax_radar):   # same box geometry in both BEV panels
                    axb.add_patch(Rectangle((rl[0], rl[1]), rl[2] - rl[0], rl[3] - rl[1],
                                            fill=False, ec=ec, lw=lw, zorder=5 if sel else 3))
                    axb.text(rl[2], rl[3], b.get("label", ""), color=ec, fontsize=9)
                    if sel:
                        axb.scatter([rl[0], rl[2], rl[0], rl[2]], [rl[1], rl[1], rl[3], rl[3]],
                                    s=30, c="cyan", edgecolors="k", zorder=6)
                # project the box footprint-center into the depth-overlay panel (marker at its image location)
                if self._elev_proj is not None:
                    fx, fy, cx, cy, w, h = self._elev_proj
                    fwd_c, lat_c = (rl[1] + rl[3]) / 2.0, (rl[0] + rl[2]) / 2.0
                    pcb = np.array([fwd_c, lat_c, 0.0]) @ self.lid2cam[:3, :3].T + self.lid2cam[:3, 3]
                    if pcb[2] > 0.1:
                        ub = fx * pcb[0] / pcb[2] + cx; vb = fy * pcb[1] / pcb[2] + cy
                        if 0 <= ub < w and 0 <= vb < h:
                            self.ax_elev.scatter([ub], [vb], s=120 if sel else 60, marker="+",
                                                 c=ec, linewidths=2.2 if sel else 1.3, zorder=5)

        legend = "   ".join(f"{i + 1}:{c}" for i, c in enumerate(self.classes[:9]))
        title = ("  a=add  d=del  l=cycle label  1-9=set label  r=reproject  c=pull prev frame"
                 "  n/p=nav  s=save  q=quit"
                 f"\n  label keys —  {legend}")
        star = " *UNSAVED*" if self.dirty else ""
        if self._add_mode:
            title = "  ADD MODE: click-drag a new box in either panel" + star
        self.fig.suptitle(title + star, fontsize=10)
        if self.fig.canvas is not None:
            self.fig.canvas.draw_idle()

    # --- events ---
    def _axkind(self, ax) -> Optional[str]:
        if ax is self.ax_cam:
            return "cam"
        if ax is self.ax_lid or ax is self.ax_radar:   # radar panel edits the same BEV box geometry
            return "lid"
        return None

    def _tol(self, kind: str) -> float:
        return CAM_TOL_PX if kind == "cam" else LID_TOL_M

    def _candidates(self, kind: str, x: float, y: float):
        """All boxes under (x,y) in this panel, best-first (see _candidate_key)."""
        tol = self._tol(kind)
        out = []
        for j, b in enumerate(self.boxes()):
            r = _rect_of(b, kind)
            if r is None:
                continue
            h = _hit_handle(r, x, y, tol)
            if h is not None:
                out.append((j, h, _candidate_key(r, h, x, y)))
        out.sort(key=lambda t: t[2])
        return out

    def on_press(self, event):
        kind = self._axkind(event.inaxes)
        if kind is None or event.xdata is None:
            return
        x, y = float(event.xdata), float(event.ydata)
        if self._add_mode:
            self._pending_add = {"kind": kind, "x0": x, "y0": y}
            return
        cands = self._candidates(kind, x, y)
        if not cands:
            self.selected = None
            self._last_click = None
            self.draw()
            return
        # Click again on ~the same spot to cycle through overlapping boxes.
        eps = self._tol(kind) * 0.6
        same = (self._last_click is not None and self._last_click[0] == kind
                and abs(self._last_click[1] - x) < eps and abs(self._last_click[2] - y) < eps)
        self._cycle = (self._cycle + 1) % len(cands) if same else 0
        self._last_click = (kind, x, y)
        j, h, _ = cands[self._cycle]
        self.selected = j
        r = _rect_of(self.boxes()[j], kind)
        self._drag = {"box": j, "kind": kind, "handle": h, "r0": list(r), "x0": x, "y0": y}
        if len(cands) > 1:
            lbl = self.boxes()[j].get("label", "")
            print(f"  {len(cands)} boxes here — selected '{lbl}' [{self._cycle + 1}/{len(cands)}]; "
                  "click same spot again to cycle.")
        self.draw()

    def on_motion(self, event):
        if event.xdata is None or event.inaxes is None:
            return
        if self._drag is not None and self._axkind(event.inaxes) == self._drag["kind"]:
            dx = float(event.xdata) - self._drag["x0"]
            dy = float(event.ydata) - self._drag["y0"]
            r = _apply_drag(self._drag["r0"], self._drag["handle"], dx, dy)
            _write_rect(self.boxes()[self._drag["box"]], self._drag["kind"], r)
            self.dirty = True
            self.draw()

    def on_release(self, event):
        if self._pending_add is not None and event.xdata is not None:
            kind = self._pending_add["kind"]
            if self._axkind(event.inaxes) == kind:
                r = [self._pending_add["x0"], self._pending_add["y0"],
                     float(event.xdata), float(event.ydata)]
                if abs(r[2] - r[0]) > (2 if kind == "cam" else 0.2) and \
                   abs(r[3] - r[1]) > (2 if kind == "cam" else 0.2):
                    box = {"id": f"manual_{self.pid()}_{len(self.boxes())}",
                           "label": self.classes[0], "color": "lime", "source": "manual"}
                    _write_rect(box, kind, r)
                    self.boxes().append(box)
                    self.selected = len(self.boxes()) - 1
                    self.dirty = True
            self._pending_add = None
            self._add_mode = False
            self.draw()
            return
        if self._drag is not None:
            self._drag = None  # coords already normalized by _write_rect

    def _pull_from_prior(self):
        """Seed THIS frame from the PREVIOUS frame's boxes, each re-snapped to this frame's lidar by the
        cluster SHIFT (static object -> exact copy; slow mover -> re-localised). Then adjust by hand as
        usual. REPLACES this frame's boxes. On-demand per frame (press 'c'); skip it to label as before.
        The prior frame is the one you just verified, so it's the best possible seed."""
        import copy as _copy
        if self.i == 0:
            print("  pull: no prior frame."); return
        ppid = self.plan[self.i - 1][0]; cpid = self.pid()
        if cpid - ppid > 2:
            print("  pull: prior frame is across a segment gap — skipped."); return
        prev = self.objects.get(str(ppid), [])
        if not prev:
            print("  pull: prior frame has no boxes."); return

        def centroid(pts, fc, lc, r=2.5):
            if not len(pts): return None
            d = np.hypot(pts[:, 0] - fc, pts[:, 1] - lc)
            near = pts[(d < r) & (pts[:, 2] > -0.3) & (pts[:, 2] < 2.5)]
            return (float(np.median(near[:, 0])), float(np.median(near[:, 1]))) if len(near) >= 5 else None

        pl = self.lidar_points(ppid); cl = self.lidar_points(cpid)
        newboxes = []; snapped = 0
        for b in prev:
            nb = _copy.deepcopy(b); nb["id"] = f"prop_{cpid}_{len(newboxes)}"; nb["source"] = "propagated"
            f, l = nb.get("forward"), nb.get("lateral")
            if f is not None and l is not None:
                fc, lc = 0.5 * (f[0] + f[1]), 0.5 * (l[0] + l[1])
                pc = centroid(pl, fc, lc); tc = centroid(cl, fc, lc)
                if pc is not None and tc is not None:         # shift box by the cluster motion, keep extents
                    df, dl = tc[0] - pc[0], tc[1] - pc[1]
                    nb["forward"] = [f[0] + df, f[1] + df]; nb["lateral"] = [l[0] + dl, l[1] + dl]
                    snapped += 1
            newboxes.append(nb)
        self.objects[str(cpid)] = newboxes
        self.selected = None; self.dirty = True
        print(f"  pulled {len(newboxes)} box(es) from pid {ppid} ({snapped} lidar-snapped). adjust as needed.")

    def on_key(self, event):
        key = (event.key or "").lower()
        if key == "a":
            self._add_mode = True
            self.draw()
        elif key == "d" and self.selected is not None:
            del self.boxes()[self.selected]
            self.selected = None
            self.dirty = True
            self.draw()
        elif key == "l" and self.selected is not None:
            b = self.boxes()[self.selected]
            cur = b.get("label", self.classes[0])
            nxt = self.classes[(self.classes.index(cur) + 1) % len(self.classes)] \
                if cur in self.classes else self.classes[0]
            b["label"] = nxt
            self.dirty = True
            print(f"  label -> {nxt}")
            self.draw()
        elif key.isdigit() and key != "0" and self.selected is not None:
            idx = int(key) - 1                       # 1-9 sets the selected box's label directly
            if idx < len(self.classes):
                self.boxes()[self.selected]["label"] = self.classes[idx]
                self.dirty = True
                print(f"  label -> {self.classes[idx]}")
                self.draw()
        elif key == "r" and self.selected is not None:
            b = self.boxes()[self.selected]
            ok = reproject_camera_box(b, self.lidar_points(self.pid()), self.lid2cam,
                                      self.dcal, self.ccal,
                                      min_pts=self.args.min_lidar_pts, gap_m=self.args.lidar_gap_m)
            print("reprojected." if ok else "reproject failed (no camera box / too few lidar pts).")
            if ok:
                self.dirty = True
            self.draw()
        elif key == "c":                                 # seed THIS frame from the prior frame (lidar-snapped)
            self._pull_from_prior()
            self.draw()
        elif key in ("n", "p"):
            self.i = min(self.i + 1, len(self.plan) - 1) if key == "n" else max(self.i - 1, 0)
            self.selected = None
            self._add_mode = False
            self._last_click = None
            self.draw()
        elif key == "s":
            self.save()
        elif key == "q":
            if self.dirty:
                print("Unsaved changes — press 's' to save, or 'q' again to discard.")
                self.dirty = False  # arm discard on next q
                return
            import matplotlib.pyplot as plt
            plt.close(self.fig)

    def save(self) -> None:
        out = self.args.output_annotations or self.args.annotations
        payload = empty_annotations()
        dropped = 0
        for pid_key, boxes in self.objects.items():
            kept = []
            for b in boxes:
                if "lateral" not in b or "forward" not in b:
                    # camera-only box: try to reproject so it has a lidar footprint
                    ok = reproject_camera_box(b, self.lidar_points(int(pid_key)), self.lid2cam,
                                              self.dcal, self.ccal,
                                              min_pts=self.args.min_lidar_pts,
                                              gap_m=self.args.lidar_gap_m)
                    if not ok:
                        dropped += 1
                        continue
                kept.append(b)
            if kept:
                payload["objects"][pid_key] = kept
        save_annotations(payload, out)
        n = sum(len(v) for v in payload["objects"].values())
        msg = f"Saved {n} box(es) across {len(payload['objects'])} pair(s) -> {out}"
        if dropped:
            msg += f"  ({dropped} camera-only box(es) dropped: no lidar footprint)"
        print(msg)
        self.dirty = False
        self.draw()

    def connect(self) -> None:
        c = self.fig.canvas
        c.mpl_connect("button_press_event", self.on_press)
        c.mpl_connect("motion_notify_event", self.on_motion)
        c.mpl_connect("button_release_event", self.on_release)
        c.mpl_connect("key_press_event", self.on_key)


def _build_plan(args, objects) -> List:
    rows = _load_pair_rows(Path(args.camera_sync_csv))
    pids = args.pairs or sorted(int(k) for k in objects.keys())
    plan = []
    for pid in pids:
        r = rows.get(pid)
        if not r:
            print(f"  pair {pid} not in CSV; skipping.")
            continue
        c_idx = int(r.get("camera_color_idx", r.get("camera_idx", -1)))
        l_idx = int(r.get("lidar_idx", -1))
        d_idx = int(r.get("camera_depth_idx", -1))
        if min(c_idx, l_idx) < 0:
            print(f"  pair {pid}: missing color/lidar idx; skipping.")
            continue
        plan.append((pid, c_idx, l_idx, d_idx))
    return plan


def main() -> int:
    args = apply_dataset_config(build_argparser().parse_args())
    if not args.annotations:
        args.annotations = str(Path(args.calibration_json).parent / "annotations" / "yolo.json")

    import json
    with open(args.calibration_json, "r", encoding="utf-8") as f:
        calib = json.load(f)
    for k in ("camera_to_lidar", "intrinsics", "color_intrinsics"):
        if k not in calib:
            raise SystemExit(f"Calibration JSON missing '{k}'.")

    objects = load_annotations(args.annotations)["objects"]
    plan = _build_plan(args, objects)
    if not plan:
        raise SystemExit("No usable pairs to edit.")

    # frames (local cache; seek the bag only for misses)
    if args.dry_render:
        os.environ.setdefault("MPLBACKEND", "Agg")
    cache = _frame_cache_dir(args)
    bag_ts = None
    if args.camera_index and Path(args.camera_index).is_file():
        idx = np.load(args.camera_index)
        bag_ts = idx["color_bag_ts_ns"] if "color_bag_ts_ns" in idx else None
    color_map = _extract_frames(args.camera_bag, DEFAULT_COLOR_TOPIC,
                                sorted({c for _, c, _, _ in plan}), cache, "color", bag_ts)

    from lib.lidar_io import open_pcap_scan_source, sensor_info_from_source
    lsrc = open_pcap_scan_source(args.lidar_pcap, args.lidar_metadata, index=True)
    lmeta = sensor_info_from_source(lsrc)

    import matplotlib.pyplot as plt

    editor = LabelEditor(args, calib, objects, plan, color_map, lsrc, lmeta)
    if not args.dry_render:
        # Must run AFTER LabelEditor(): the radar loader imports make_video/bev_render,
        # which call matplotlib.use("Agg") and would clobber an earlier interactive backend.
        from interactive import ensure_interactive_backend
        ensure_interactive_backend()
    import matplotlib as mpl
    for _k in [k for k in mpl.rcParams if k.startswith("keymap.")]:
        mpl.rcParams[_k] = []        # editor owns the keyboard: free p=prev (was pan), s=save, l=label (was yscale), etc.
    # 5 panels: camera | lidar BEV | radar BEV | depth-overlay | lidar video view, ALL the same (square) size.
    # Equal width_ratios (panel 4 gets +5% to offset its colorbar); panels 4/5 squared via set_box_aspect(1).
    editor.fig, (editor.ax_cam, editor.ax_lid, editor.ax_radar, editor.ax_elev, editor.ax_video) = \
        plt.subplots(1, 5, figsize=(44, 9), gridspec_kw={"width_ratios": [1, 1, 1, 1.05, 1]})
    editor.draw()

    if args.dry_render:
        editor.fig.savefig(args.dry_render, dpi=110, bbox_inches="tight")
        print(f"Rendered pair {plan[0][0]} -> {args.dry_render}")
        return 0

    # Warm the radar cache up front: radar_panel() runs the ~5 s/frame BEV DSP and disk-caches it under
    # <frame_cache>/radar/. Doing it now (instead of lazily on each first view) means frame-switching never blocks.
    # Idempotent -- already-cached pairs return instantly, so this is a no-op on re-launch.
    if args.prefill and editor.radar_loader is not None:
        print(f"prefilling radar BEVs for {len(plan)} pair(s) (one-time; cached after)...", flush=True)
        for _k, _pl in enumerate(plan):
            editor.radar_panel(_pl[0])
            print(f"  radar prefill {_k + 1}/{len(plan)} (pair {_pl[0]})", flush=True)

    editor.connect()
    print(__doc__.split("Keys")[1] if "Keys" in __doc__ else "")
    plt.show()
    if editor.dirty:
        print("Note: exited with unsaved changes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
