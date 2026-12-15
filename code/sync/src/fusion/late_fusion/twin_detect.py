"""Detection AP when an offline LIDAR scene map supplies depth at CAMERA / RADAR / CAMERA+RADAR inference.

Static scene, per-scene map (NOT generalizable). Lidar used only to BUILD the map (offline survey); at inference
there is NO live lidar -- the camera/radar detector queries the pre-built map at each detection's box. Two depth
sources from the same offline lidar, deliberately distinguished:

  REPROJECTED LIDAR (ceiling)  -- raw lidar points aggregated over the window and projected into the fixed camera
      (FP._project_channels_z stacked). No model, no render: the depth IS the measurement. This is the ORACLE /
      upper bound of what any reconstruction of this geometry could give (it matched live lidar to 0.02 m, which is
      near-tautological). NOT a reconstruction.
  GS TWIN (actual reconstruction) -- scene_recon.gs_depth_maps: lidar-initialised Gaussians, colours+opacities
      fitted by differentiable splatting, DEPTH rendered by compositing each Gaussian's range. Dense but carries
      the render's hole + edge-mixing error. soft = opacity-weighted-mean range; front = nearest-contributor
      (front-surface extraction). This is the deployable twin; it must land at or below the reproj-lidar ceiling.

"directly use or learning": DIRECT = hard-assign the depth read at the box; LEARNED = a small head mapping box
features -> depth (trained on lidar depth, camera-only at inference).

CAVEATS on every number: (1) two hand-picked STATIC windows, all frames, favorable parked-car population -> NOT
comparable to the canonical verified-set APs; only the internal bracket (same frames, swap depth source) is valid.
(2) static targets in a static scene (the map contains them); does NOT transfer to movers.

Metric: BEV-AP, euclid centre distance <= 2 m (cars), greedy by score, pooled (FP._axis_decomp).
Run:  python twin_detect.py --dataset data_verified --windows 14936-14966 8800-8829 [--gs 1]
"""
import os, sys, csv, argparse, data
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fusion as FP, camera_detector as CD, data as data_l2


def _radar_R(cb):
    for k in ("radar_to_lidar", "radar_to_lidar_auto"):
        if k in cb: return np.asarray(cb[k], float)
    return None


def _cluster_radar(pts, cell=1.5, min_n=3, min_exc=10.0):
    """radar (fwd,lat,excess) -> detections [(xy, score)] by coarse-grid clustering (power-weighted centroid).
    Thresholded: a cluster must hold >=min_n cells AND peak excess >=min_exc dB (else the wedge floods with FPs)."""
    if len(pts) == 0: return []
    key = {}
    for f, l, p in pts:
        k = (int(np.floor(f / cell)), int(np.floor(l / cell))); key.setdefault(k, []).append((f, l, p))
    out = []
    for k, grp in key.items():
        a = np.array(grp)
        if len(a) < min_n or a[:, 2].max() < min_exc: continue
        w = np.clip(a[:, 2], 1e-3, None); s = w.sum()
        c = np.array([(a[:, 0] * w).sum() / s, (a[:, 1] * w).sum() / s])
        out.append((c, float(a[:, 2].max())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data_verified")
    ap.add_argument("--windows", nargs="+", default=["14936-14966", "8800-8829"])
    ap.add_argument("--radcell", type=float, default=1.5)
    ap.add_argument("--gs", type=int, default=1, help="1: also fit+render the lite CPU GS twin depth (static windows only)")
    ap.add_argument("--gsiters", type=int, default=400)
    ap.add_argument("--extdepth", default=None, help="rendered_depth.npz from gs_train.py (full CUDA gsplat) -> add its arms")
    args = ap.parse_args()

    ds = data.variant(args.dataset); cb = CD.geo_calib(ds.SEQ)
    gt = ds._raw_gt(); R = _radar_R(cb)
    _, z0 = CD.load_nets(os.path.join(HERE, "checkpoints", FP.CKPT_BY_SEQ[ds.SEQ])); z0v = z0[ds.SEQ]
    CA = FP.build_frcnn_dets(ds)
    rows = {int(r["pair_idx"]): int(r["lidar_idx"]) for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}

    wins = [tuple(int(x) for x in w.split("-")) for w in args.windows]
    pids = [p for p in sorted(gt) if p in CA and p in rows and any(a <= p <= b for a, b in wins)]
    print(f"[twin-detect] {args.dataset}  {len(pids)} frames in {wins}  (R={'yes' if R is not None else 'NONE'})", flush=True)

    # per-frame LIVE lidar projection (ceiling ref) + per-window REPROJECTED-LIDAR aggregate (oracle geometry)
    projz = {p: FP._project_channels_z(ds, cb, rows[p]) for p in pids}
    reproj = {}  # window -> aggregated (u,v,dep,int,z) of raw lidar points (NOT a reconstruction)
    for a, b in wins:
        wp = [p for p in pids if a <= p <= b]
        if not wp: continue
        reproj[(a, b)] = tuple(np.concatenate([projz[p][i] for p in wp]) for i in range(5))
        print(f"  reproj-lidar[{a}-{b}]: {len(wp)} frames -> {len(reproj[(a, b)][0]):,} projected points", flush=True)
    def winof(p):
        for w in reproj:
            if w[0] <= p <= w[1]: return w
    def repof(p): return reproj[winof(p)]

    # reproj-lidar vs live-lidar: near-tautological (same measurement, more scans) -> confirms it is NOT a recon
    errs = []
    for p in pids:
        for d in CA[p]["dets"]:
            dt = FP._box_near_depth(repof(p)[:4], d["box"]); dl = FP._box_near_depth(projz[p][:4], d["box"])
            if dt is not None and dl is not None: errs.append(abs(dt - dl))
    if errs: print(f"[twin-detect] reproj-lidar vs live-lidar in-box depth: med|Δ| {np.median(errs):.2f} m (n={len(errs)}, near-tautological)", flush=True)

    # ---- optional: fit the ACTUAL GS twin and render depth per window ----
    GS = {}
    if args.gs:
        import scene_recon as SR
        for a, b in wins:
            if not any(a <= p <= b for p in pids): continue
            print(f"[twin-detect] fitting GS twin {a}-{b} ({args.gsiters} it) ...", flush=True)
            GS[(a, b)] = SR.gs_depth_maps(ds, a, b, iters=args.gsiters)
            g = GS[(a, b)]; print(f"  GS[{a}-{b}]: {g['nsplat']} splats, cov {g['cov'].mean():.0%}", flush=True)

    # pseudo point-cloud from the GS render grid (covered pixels -> full-res u,v + rendered depth + rendered height),
    # so the SAME clean-object-assign (ground removal + nearest cluster) can be applied to the GS as to raw lidar.
    gs_proj = {}
    for w, g in GS.items():
        ys, xs = np.where(g["cov"])
        u = xs * g["IW"] / g["RW2"]; v = ys * g["IH"] / g["RH2"]
        gs_proj[w] = (u.astype(float), v.astype(float), g["soft"][ys, xs].astype(float),
                      np.zeros(len(xs)), g["hgt"][ys, xs].astype(float))

    def gs_depth(p, b, mode):
        g = GS.get(winof(p))
        if g is None: return None
        dm = g[mode]; sx = g["RW2"] / g["IW"]; sy = g["RH2"] / g["IH"]
        x0 = max(0, int(b[0] * sx)); x1 = min(g["RW2"], int(np.ceil(b[2] * sx)))
        y0 = max(0, int(b[1] * sy)); y1 = min(g["RH2"], int(np.ceil(b[3] * sy)))
        if x1 <= x0 or y1 <= y0: return None
        patch = dm[y0:y1, x0:x1]; vals = patch[np.isfinite(patch)]
        return float(np.median(vals)) if vals.size >= 4 else None

    # ---- depth_fn -> BEV-AP (camera FRCNN dets placed at bearing x depth) ----
    def bev_ap(depth_fn, use=pids):
        D = {}
        for p in use:
            outs = []
            for d in CA[p]["dets"]:
                r = depth_fn(p, d["box"])
                if r is None or r <= 0: continue
                az = CD.bearing((d["box"][0] + d["box"][2]) / 2, cb)
                outs.append((np.array([r * np.cos(az), r * np.sin(az)]), d["score"]))
            D[p] = outs
        return FP._axis_decomp(D, gt, 2.0)[0]["euclid"]

    f_rep_near = lambda p, b: FP._box_near_depth(repof(p)[:4], b)
    f_rep_obj  = lambda p, b: FP._box_object_depth(repof(p), b, z0v)
    f_live_near = lambda p, b: FP._box_near_depth(projz[p][:4], b)
    f_live_obj  = lambda p, b: FP._box_object_depth(projz[p], b, z0v)

    r_rep_near = bev_ap(f_rep_near); r_rep_obj = bev_ap(f_rep_obj)
    r_live_near = bev_ap(f_live_near); r_live_obj = bev_ap(f_live_obj)
    r_gs_soft = bev_ap(lambda p, b: gs_depth(p, b, "soft")) if args.gs else None
    r_gs_front = bev_ap(lambda p, b: gs_depth(p, b, "front")) if args.gs else None
    r_gs_clean = bev_ap(lambda p, b: FP._box_object_depth(gs_proj[winof(p)], b, z0v)) if args.gs else None

    # ---- full CUDA gsplat depth rendered off-box by gs_train.py: EXPECTED (alpha-mean) and HARD Z-BUFFER ----
    ext = {}  # label -> (r_soft, r_clean, cov)
    if args.extdepth:
        ez = np.load(args.extdepth)
        def ext_arms(rk, hk, ck):
            ER = {int(p): ez[rk][i] for i, p in enumerate(ez["eval_pids"])}
            EH = {int(p): ez[hk][i] for i, p in enumerate(ez["eval_pids"])}
            EC = {int(p): ez[ck][i].astype(bool) for i, p in enumerate(ez["eval_pids"])}
            cov = float(np.mean([c.mean() for c in EC.values()]))
            proj = {}
            for p, c in EC.items():
                ys, xs = np.where(c)
                proj[p] = (xs.astype(float), ys.astype(float), ER[p][ys, xs].astype(float),
                           np.zeros(len(xs)), EH[p][ys, xs].astype(float))
            def soft(p, b):
                if p not in ER: return None
                x0, y0, x1, y1 = [int(round(c)) for c in b]
                patch = ER[p][max(0, y0):y1, max(0, x0):x1]; cc = EC[p][max(0, y0):y1, max(0, x0):x1]
                v = patch[cc & np.isfinite(patch)]; return float(np.median(v)) if v.size >= 4 else None
            use = [p for p in pids if p in ER]
            return (bev_ap(soft, use=use),
                    bev_ap(lambda p, b: FP._box_object_depth(proj[p], b, z0v) if p in proj else None, use=use), cov)
        ext["EXPECTED (alpha-mean)"] = ext_arms("range", "height", "cov")
        if "range_z" in ez.files:
            ext["Z-BUFFER (nearest)"] = ext_arms("range_z", "height_z", "cov_z")

    # ---- LEARNED depth head on reproj-lidar box features (target = live-lidar clean box depth) ----
    def feats(p, b):
        u, v, dep, inten, z = repof(p); x0, y0, x1, y1 = b
        m = (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1); n = int(m.sum())
        H = CA[p]["H"]; W = CA[p]["W"]; cx = (x0 + x1) / 2 / W; cy = (y0 + y1) / 2 / H; bh = (y1 - y0) / H
        if n < 3: return None
        d = dep[m]
        return np.array([np.log(max(np.median(d), .3)), np.log(max(np.percentile(d, 20), .3)),
                         np.log(max(np.percentile(d, 80), .3)), np.log(n + 1.), cx, cy, bh, 1.0], float)
    parity = {p: i % 2 for i, p in enumerate(sorted(pids))}
    learned_depth = {}
    for test_par in (0, 1):
        X, Y = [], []
        for p in pids:
            if parity[p] == test_par: continue
            for d in CA[p]["dets"]:
                fv = feats(p, d["box"]); dl = FP._box_object_depth(projz[p], d["box"], z0v)
                if fv is not None and dl is not None: X.append(fv); Y.append(np.log(max(dl, .3)))
        if len(X) < 8: continue
        X = np.array(X); Y = np.array(Y)
        w = np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ Y)
        for p in pids:
            if parity[p] != test_par: continue
            for d in CA[p]["dets"]:
                fv = feats(p, d["box"])
                if fv is not None: learned_depth[(p, tuple(d["box"]))] = float(np.exp(fv @ w))
    r_learned = bev_ap(lambda p, b: learned_depth.get((p, tuple(b))))
    r_rep_obj_cov = bev_ap(lambda p, b: (f_rep_obj(p, b) if (p, tuple(b)) in learned_depth else None))

    # ---- radar-only + camera+radar ----
    def radar_dets(p):
        z = np.load(f"{ds.VER}/radar/radar_{p}.npz")
        return _cluster_radar(data_l2.radar_points(z["bev"], z["la"], z["fa"], R=R), cell=args.radcell)
    Dr = {p: radar_dets(p) for p in pids}
    r_radar = FP._axis_decomp({p: Dr[p] for p in pids}, gt, 2.0)[0]["euclid"]

    def cam_radar_depth(p, b):       # clean-reproj primary; radar range only FILLS uncovered boxes
        dt = f_rep_obj(p, b)
        if dt is not None: return dt
        az = CD.bearing((b[0] + b[2]) / 2, cb); best = None; bestda = 0.20
        for c, s in Dr[p]:
            da = abs(np.arctan2(c[1], c[0]) - az)
            if da < bestda: bestda = da; best = float(np.hypot(c[0], c[1]))
        return best
    r_camradar = bev_ap(cam_radar_depth)
    n_fill = sum(1 for p in pids for d in CA[p]["dets"] if f_rep_obj(p, d["box"]) is None)

    def fmt(r): return f"R {r[0]:.2f}  P {r[1]:.2f}  AP {r[2]:.2f}"
    print("\n=== DETECTION AP — offline lidar scene-map supplies depth (euclid<=2m, pooled) ===")
    print(f"  frames {len(pids)}   GT boxes {sum(len(gt[p]) for p in pids)}")
    print("  (static subset + internal bracket only — NOT comparable to canonical verified-set APs)\n")
    print("  CAMERA-only inference:")
    print(f"    monocular estimation (floor, prior)        : AP 0.03")
    if args.gs:
        print(f"    lite-GS render, soft (weighted-mean) depth : {fmt(r_gs_soft)}   <- lite CPU recon")
        print(f"    lite-GS render, front-surface depth        : {fmt(r_gs_front)}   <- lite CPU recon")
        print(f"    lite-GS render, CLEAN-assign (depth+height): {fmt(r_gs_clean)}   <- lite CPU recon")
    for label, (rs, rc, cov) in ext.items():
        print(f"    FULL gsplat {label:<20} soft      : {fmt(rs)}   <- CUDA recon (cov {cov:.0%})")
        print(f"    FULL gsplat {label:<20} CLEAN     : {fmt(rc)}")
    print(f"    reproj-lidar, DIRECT near-assign           : {fmt(r_rep_near)}")
    print(f"    reproj-lidar, DIRECT clean-object-assign   : {fmt(r_rep_obj)}   <- geometry CEILING (not a recon)")
    print(f"    reproj-lidar, LEARNED head (covered boxes) : {fmt(r_learned)}")
    print(f"    reproj-lidar, DIRECT clean (same cov boxes): {fmt(r_rep_obj_cov)}")
    print(f"    live single-frame lidar near  (CEILING*)   : {fmt(r_live_near)}   *needs lidar at test")
    print(f"    live single-frame lidar clean (CEILING*)   : {fmt(r_live_obj)}")
    print("  RADAR-only inference:")
    print(f"    radar CFAR clusters (own range)            : {fmt(r_radar)}")
    print("  CAMERA+RADAR inference:")
    print(f"    clean-reproj primary + radar fills {n_fill:3d} holes : {fmt(r_camradar)}")


if __name__ == "__main__":
    main()
