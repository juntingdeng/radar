"""Monocular METRIC depth from camera RGB, supervised by projected lidar depth (the camlidar-projection depth as GT).

Unlike the terminated hand-crafted mono (apparent size / ground-contact ray -> useless, BEV 0.03), this is a proper
learned depth: pretrained DPT-hybrid (MiDaS) predicts relative, affine-invariant disparity from RGB; a GLOBAL
disparity->metric affine, FIT ON TRAIN lidar only, makes it metric. At test the depth comes from the camera alone
(global affine), lidar is the held-out GT. Avoids the 330-frame overfitting trap (DPT is pretrained on millions of
images; only 2 scalars are fit to lidar).

Evaluates (held-out eval split):
  - depth error vs lidar GT  (median |Δd|, AbsRel, δ<1.25)
  - downstream BEV-AP: hard-assign the PREDICTED depth at the camera (FRCNN) detections, euclid centre <=2 m,
    vs the references in-box-lidar hard-assign (0.31) and camera soft-regression (0.08).

Run:  python depth_estimation.py [--dataset data_verified_night]
Out:  eval_artifacts/depth_estimation_fig.png
"""
import os, sys, csv, argparse, data
import numpy as np, cv2, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fusion as FP, camera_detector as CD
H, W = 480, 640
DMIN, DMAX = 0.5, 60.0

_DPT = {}
def _dpt():
    if not _DPT:
        import transformers; transformers.logging.set_verbosity_error()
        from transformers import DPTForDepthEstimation, DPTImageProcessor
        _DPT["proc"] = DPTImageProcessor.from_pretrained("Intel/dpt-hybrid-midas")
        _DPT["model"] = DPTForDepthEstimation.from_pretrained("Intel/dpt-hybrid-midas").eval()
    return _DPT["proc"], _DPT["model"]

def dpt_disparity(ds, ci):
    """RGB -> DPT relative inverse-depth (disparity) map at (H,W). Larger = nearer. Cached per colour index."""
    cdir = os.path.expanduser(f"~/.cache/ti_setup_frames/dpt_{ds.SEQ}"); os.makedirs(cdir, exist_ok=True)
    cp = os.path.join(cdir, f"{int(ci):06d}.npy")
    if os.path.exists(cp): return np.load(cp)
    rgb = cv2.cvtColor(cv2.imread(f"{ds.CAMJPG}/{int(ci):06d}.jpg"), cv2.COLOR_BGR2RGB)
    proc, m = _dpt()
    with torch.no_grad(): pred = m(**proc(images=rgb, return_tensors="pt")).predicted_depth    # (1,h,w) disparity
    disp = F.interpolate(pred[:, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy().astype(np.float32)
    np.save(cp, disp); return disp

def lidar_px(ds, cb, lidar_idx):
    """Projected lidar depth GT: integer pixel (u,v) + metric depth for in-image returns."""
    u, v, dep, _ = FP._project_channels(ds, cb, lidar_idx)
    m = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (dep > DMIN) & (dep < DMAX)
    ui = np.clip(np.round(u[m]).astype(int), 0, W - 1); vi = np.clip(np.round(v[m]).astype(int), 0, H - 1)
    return ui, vi, dep[m]

def fit_affine(disp_vals, depths):
    """disparity -> metric: fit  1/depth ≈ a·disp + b  (robust: least squares, then refit on inlier 90%)."""
    y = 1.0 / np.clip(depths, DMIN, DMAX); A = np.vstack([disp_vals, np.ones_like(disp_vals)]).T
    ab = np.linalg.lstsq(A, y, rcond=None)[0]
    res = np.abs(A @ ab - y); keep = res < np.percentile(res, 90)
    return np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]

def to_metric(disp, ab):
    return 1.0 / np.clip(ab[0] * disp + ab[1], 1.0 / DMAX, 1.0 / DMIN)

def run(dataset_name="data_verified_night"):
    ds = data.variant(dataset_name); cb = CD.geo_calib(ds.SEQ)
    gt = ds._raw_gt(); trp = set(ds.load_split()); CA = FP.build_frcnn_dets(ds)
    rows = {int(r["pair_idx"]): int(r["lidar_idx"]) for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
    cirow = {int(r["pair_idx"]): int(r["camera_color_idx"]) for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
    trp_pids = [p for p in sorted(gt) if p in CA and p in trp and p in rows]
    evp_pids = [p for p in sorted(gt) if p in CA and p not in trp and p in rows]
    print(f"[depth-est] DPT-hybrid, train {len(trp_pids)} / eval {len(evp_pids)}  (fitting global disparity->metric affine)", flush=True)

    def pairs(pids):
        D = []; L = []
        for k, pid in enumerate(pids):
            disp = dpt_disparity(ds, cirow[pid]); u, v, d = lidar_px(ds, cb, rows[pid])
            if len(d): D.append(disp[v, u]); L.append(d)
            if k % 40 == 0: print(f"    dpt {k+1}/{len(pids)}", flush=True)
        return np.concatenate(D), np.concatenate(L)
    dtr, ltr = pairs(trp_pids); ab = fit_affine(dtr, ltr)
    print(f"[depth-est] affine 1/d = {ab[0]:.4g}·disp + {ab[1]:.4g}", flush=True)

    # --- held-out depth error vs lidar GT ---
    dev, lev = pairs(evp_pids); pred = to_metric(dev, ab)
    absrel = np.mean(np.abs(pred - lev) / lev); medae = np.median(np.abs(pred - lev))
    delta = np.mean(np.maximum(pred / lev, lev / pred) < 1.25)
    print(f"\n=== DPT metric depth vs held-out lidar ({ds.SEQ}, {len(lev)} px) ===")
    print(f"  median |Δd| {medae:.2f} m   AbsRel {absrel:.2f}   δ<1.25 {delta:.2f}", flush=True)

    # --- downstream BEV: hard-assign the PREDICTED depth at each camera detection ---
    def box_pred_depth(pid, b):
        disp = dpt_disparity(ds, cirow[pid]); dm = to_metric(disp, ab)
        x0, y0, x1, y1 = [int(round(c)) for c in b]; x0 = max(0, x0); y0 = max(0, y0); x1 = min(W, x1); y1 = min(H, y1)
        patch = dm[y0:y1, x0:x1]
        return float(np.median(patch)) if patch.size >= 4 else None
    def bev_ap(depth_fn):
        D = {}
        for pid in evp_pids:
            outs = []
            for d in CA[pid]["dets"]:
                b = d["box"]; r = depth_fn(pid, b)
                if r is None: continue
                az = CD.bearing((b[0] + b[2]) / 2, cb); outs.append((np.array([r * np.cos(az), r * np.sin(az)]), d["score"]))
            D[pid] = outs
        return FP._axis_decomp(D, gt, 2.0)[0]["euclid"][2]
    projz = {pid: FP._project_channels_z(ds, cb, rows[pid]) for pid in evp_pids}
    ap_dpt = bev_ap(box_pred_depth)
    ap_lidar = bev_ap(lambda pid, b: FP._box_near_depth(projz[pid][:4], b))
    print(f"\n=== downstream BEV-AP (hard-assign at camera detections, euclid <=2 m) ===")
    print(f"  camera DPT-depth (learned, camera-only) : {ap_dpt:.2f}")
    print(f"  in-box lidar depth (reference)          : {ap_lidar:.2f}")
    print(f"  (refs: hand-crafted mono 0.03 · camera soft-regress 0.08)", flush=True)

    _figure(ds, cb, cirow, rows, evp_pids, ab, medae, delta)

def _figure(ds, cb, cirow, rows, evp_pids, ab, medae, delta):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    pid = 16915 if 16915 in evp_pids else evp_pids[len(evp_pids) // 2]
    rgb = cv2.cvtColor(cv2.imread(f"{ds.CAMJPG}/{cirow[pid]:06d}.jpg"), cv2.COLOR_BGR2RGB)
    disp = dpt_disparity(ds, cirow[pid]); met = to_metric(disp, ab); u, v, d = lidar_px(ds, cb, rows[pid])
    fig, ax = plt.subplots(2, 2, figsize=(15, 10)); ax = ax.ravel()
    ax[0].imshow(rgb); ax[0].set_title(f"(a) camera RGB  (pid {pid})")
    ax[1].imshow(disp, cmap="plasma"); ax[1].set_title("(b) DPT relative disparity (camera only)")
    im = ax[2].imshow(np.clip(met, 0, 30), cmap="jet"); ax[2].set_title("(c) METRIC depth (disparity→metric, lidar-fit)")
    plt.colorbar(im, ax=ax[2], fraction=0.03, label="depth (m)")
    ax[3].imshow(rgb); sc = ax[3].scatter(u, v, c=np.clip(d, 0, 30), s=5, cmap="jet", vmin=0, vmax=30)
    ax[3].set_title("(d) lidar depth GT (sparse)"); plt.colorbar(sc, ax=ax[3], fraction=0.03, label="depth (m)")
    for a in ax: a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"Monocular metric depth from camera, lidar-supervised ({ds.SEQ}) — eval median |Δd| {medae:.2f} m, δ<1.25 {delta:.2f}", fontsize=13)
    out = os.path.join(HERE, "eval_artifacts", "depth_estimation_fig.png")
    plt.tight_layout(rect=[0, 0, 1, 0.97]); plt.savefig(out, dpi=120); plt.close(fig); print(f"saved {out}", flush=True)

# ----------------------------------------------------------------- from-scratch pixel-wise depth REGRESSION (U-Net)
# The direct experiment: RGB in -> metric log-depth per pixel out, L1-supervised at the sparse projected-lidar pixels,
# trained ONLY on this capture's train split. Unlike DPT+affine (2 fitted scalars, generic prior), this model may
# LEARN THE SCENE: ego is quasi-static and the split is window-disjoint in TIME, so the static background depth is
# shared train<->eval and is memorisable; the moving cars are the genuinely novel content. Trained at half-res
# (240x320) for speed, bilinear-upsampled to 480x640 for eval. MPS-safe (plain convs).
import torch.nn as nn
H2, W2 = 240, 320

class _Blk(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(ci, co, 3, 1, 1), nn.BatchNorm2d(co), nn.ReLU(),
                               nn.Conv2d(co, co, 3, 1, 1), nn.BatchNorm2d(co), nn.ReLU())
    def forward(self, x): return self.f(x)

class DepthUNet(nn.Module):
    """Small U-Net (~2M params): RGB (3,240,320) [+ radar range+valid stripes (2ch)] -> log-depth (1,240,320)."""
    def __init__(self, c=(32, 64, 128, 256), in_ch=3):
        super().__init__()
        self.e1 = _Blk(in_ch, c[0]); self.e2 = _Blk(c[0], c[1]); self.e3 = _Blk(c[1], c[2]); self.e4 = _Blk(c[2], c[3])
        self.pool = nn.MaxPool2d(2)
        self.d3 = _Blk(c[3] + c[2], c[2]); self.d2 = _Blk(c[2] + c[1], c[1]); self.d1 = _Blk(c[1] + c[0], c[0])
        self.out = nn.Conv2d(c[0], 1, 1)
    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[2:], mode="bilinear", align_corners=False), b], 1)
        d = self.d3(up(e4, e3)); d = self.d2(up(d, e2)); d = self.d1(up(d, e1))
        return self.out(d)[:, 0]                                                       # (B,240,320) log-depth

def radar_stripes(ds, cb, pid, z0=-0.5, clean=False):
    """Radar returns -> (2,H2,W2): range/DMAX + validity, rendered as VERTICAL STRIPES at each return's bearing
    column (radar has no elevation; nearest range wins, far-first paint order). clean=True uses the strong-power
    bevtop extraction (top-0.7%% of BEV cells) instead of raw per-range CFAR -> suppresses the weak near-field
    multipath/sidelobe ghost arcs that poison the CFAR stripes."""
    import data as data_l2
    out = np.zeros((2, H2, W2), np.float32)
    fp = os.path.join(ds.VER, "radar", f"radar_{pid}.npz")
    if not os.path.exists(fp): return out
    z = np.load(fp); bev = np.nan_to_num(z["bev"].astype(float)); R = np.asarray(getattr(ds, "RADAR_R", np.eye(4)), float)
    pts = (data_l2.radar_points_bevtop(bev, z["la"], z["fa"], pct=0.7, R=R) if clean
           else data_l2.radar_points(bev, z["la"], z["fa"], R=R))
    if len(pts) == 0: return out
    ci = cb["color_intrinsics"]; T = np.linalg.inv(np.array(cb["camera_to_lidar"], float))
    fx, fy, cx, cy = ci["fx"], ci["fy"], ci["cx"], ci["cy"]
    rng_all = np.hypot(pts[:, 0], pts[:, 1])
    for i in np.argsort(-rng_all):                                             # far first -> near overwrites
        fwd, lat = pts[i, 0], pts[i, 1]; rng = rng_all[i]
        us = []; vs = []
        for zz in (z0, z0 + 0.8, z0 + 1.6, z0 + 2.4):
            p = T @ np.array([fwd, lat, zz, 1.0])
            if p[2] <= 0.3: continue
            us.append(fx * p[0] / p[2] + cx); vs.append(fy * p[1] / p[2] + cy)
        if not us: continue
        u = int(round(np.mean(us) / 2)); v0 = int(max(0, min(vs) / 2)); v1 = int(min(H2 - 1, max(vs) / 2))
        if v1 < v0: continue
        for du in (-1, 0, 1):
            uu = u + du
            if 0 <= uu < W2: out[0, v0:v1 + 1, uu] = rng / DMAX; out[1, v0:v1 + 1, uu] = 1.0
    return out

def _unet_frame(ds, cb, cirow, rows, pid, use_radar=False, clean=False):
    """-> (rgb (3,H2,W2) float, vi, ui, d) with lidar pixel targets at half-res coords."""
    rgb = cv2.cvtColor(cv2.imread(f"{ds.CAMJPG}/{cirow[pid]:06d}.jpg"), cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(cv2.resize(rgb, (W2, H2)).astype(np.float32) / 255.0).permute(2, 0, 1)
    if use_radar: t = torch.cat([t, torch.from_numpy(radar_stripes(ds, cb, pid, clean=clean))], 0)
    u, v, d = lidar_px(ds, cb, rows[pid])
    return t, np.clip(v // 2, 0, H2 - 1), np.clip(u // 2, 0, W2 - 1), d

def train_unet(dataset_name="data_verified_night", epochs=120, batch=8, seed=0, use_radar=False, clean=False):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ds = data.variant(dataset_name); cb = CD.geo_calib(ds.SEQ)
    gt = ds._raw_gt(); trp = set(ds.load_split()); CA = FP.build_frcnn_dets(ds)
    tag = ("radar-clean" if clean else "radar-anchored") if use_radar else "RGB-only"
    rows = {int(r["pair_idx"]): int(r["lidar_idx"]) for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
    cirow = {int(r["pair_idx"]): int(r["camera_color_idx"]) for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
    trp_pids = [p for p in sorted(gt) if p in CA and p in trp and p in rows]
    evp_pids = [p for p in sorted(gt) if p in CA and p not in trp and p in rows]
    print(f"[depth-unet:{tag}] dev={dev} train {len(trp_pids)} / eval {len(evp_pids)}, {epochs} ep", flush=True)
    TR = [_unet_frame(ds, cb, cirow, rows, p, use_radar, clean) for p in trp_pids]
    m = DepthUNet(in_ch=5 if use_radar else 3).to(dev); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        m.train(); order = np.random.permutation(len(TR)); tot = 0.0; nb = 0
        for bi in range(0, len(order), batch):
            idx = order[bi:bi + batch]; x = torch.stack([TR[j][0] for j in idx]).to(dev)
            pred = m(x); loss = torch.zeros((), device=dev)
            for k, j in enumerate(idx):
                _, vi, ui, d = TR[j]
                tgt = torch.tensor(np.log(np.clip(d, DMIN, DMAX)), dtype=torch.float32, device=dev)
                loss = loss + F.l1_loss(pred[k][torch.tensor(vi, device=dev), torch.tensor(ui, device=dev)], tgt)
            (loss / len(idx)).backward(); opt.step(); opt.zero_grad(); tot += float(loss) / len(idx); nb += 1
        sched.step()
        if ep % 10 == 0 or ep == epochs - 1: print(f"  ep{ep} L1(log) {tot/nb:.3f}", flush=True)
    torch.save(m.state_dict(), os.path.join(HERE, "checkpoints", f"depth_unet{('_radarclean' if clean else '_radar') if use_radar else ''}_{ds.SEQ}.pt"))
    # ---- eval: stratified depth error + object pixels + downstream BEV ----
    m.eval(); P = []; L = []; OB = []; OL = []
    def full_pred(pid):
        x = _unet_frame(ds, cb, cirow, rows, pid, use_radar, clean)[0][None].to(dev)
        with torch.no_grad(): lp = m(x)[0].cpu()
        return torch.exp(F.interpolate(lp[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]).numpy()
    PRED = {}
    for pid in evp_pids:
        dm = PRED[pid] = full_pred(pid); u, v, d = lidar_px(ds, cb, rows[pid]); p = dm[v, u]
        P.append(p); L.append(d)
        for g in gt[pid]:
            b = g.get("bbox2d")
            if not b: continue
            inb = (u >= b[0]) & (u <= b[2]) & (v >= b[1]) & (v <= b[3])
            if inb.sum(): OB.append(p[inb]); OL.append(d[inb])
    P = np.concatenate(P); L = np.concatenate(L)
    print(f"\n=== U-Net [{tag}] pixel-depth vs held-out lidar ({ds.SEQ}) ===")
    print("  range bin    n       med|Δd|   AbsRel   δ<1.25")
    for lo, hi in [(0, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 60)]:
        msk = (L >= lo) & (L < hi)
        if not msk.sum(): continue
        p_, l_ = P[msk], L[msk]
        print(f"  {lo:2d}-{hi:2d} m   {msk.sum():6d}    {np.median(np.abs(p_-l_)):5.2f} m   {np.mean(np.abs(p_-l_)/l_):5.2f}    {np.mean(np.maximum(p_/l_, l_/p_)<1.25):5.2f}")
    ob = np.concatenate(OB); ol = np.concatenate(OL)
    print(f"  OBJECT-box px ({len(ol)}): med|Δd| {np.median(np.abs(ob-ol)):.2f} m  AbsRel {np.mean(np.abs(ob-ol)/ol):.2f}  δ<1.25 {np.mean(np.maximum(ob/ol, ol/ob)<1.25):.2f}")
    def box_depth(pid, b):
        x0, y0, x1, y1 = [int(round(c)) for c in b]; x0 = max(0, x0); y0 = max(0, y0); x1 = min(W, x1); y1 = min(H, y1)
        patch = PRED[pid][y0:y1, x0:x1]; return float(np.median(patch)) if patch.size >= 4 else None
    D = {}
    for pid in evp_pids:
        outs = []
        for dd in CA[pid]["dets"]:
            b = dd["box"]; r = box_depth(pid, b)
            if r is None: continue
            az = CD.bearing((b[0] + b[2]) / 2, cb); outs.append((np.array([r * np.cos(az), r * np.sin(az)]), dd["score"]))
        D[pid] = outs
    print(f"\n  downstream BEV-AP (hard-assign U-Net depth at camera dets): {FP._axis_decomp(D, gt, 2.0)[0]['euclid'][2]:.2f}")
    print(f"  (refs: DPT+affine 0.01 · in-box lidar 0.42 · soft-regress 0.08)", flush=True)

def inband_eval(dataset_name="data_verified_night"):
    """DE-RISK for the lidar-teacher/radar-inference feed-forward predictor: split the trained RGB+radar U-Net's
    held-out depth error by RADAR COVERAGE (in-band = pixel on/near a radar return) x range, vs the RGB-only U-Net.
    Answers whether the binding constraint is COVERAGE (in-band good, out-band mono -> predictor worth building) or
    input/method (in-band also bad). No retrain: loads depth_unet_{,radar_}<seq>.pt."""
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu"); ds = data.variant(dataset_name); cb = CD.geo_calib(ds.SEQ)
    gt = ds._raw_gt(); trp = set(ds.load_split())
    rows = {int(r["pair_idx"]): int(r["lidar_idx"]) for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
    cirow = {int(r["pair_idx"]): int(r["camera_color_idx"]) for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
    CA = FP.build_frcnn_dets(ds)
    evp = [p for p in sorted(gt) if p in CA and p not in trp and p in rows]
    mr = DepthUNet(in_ch=3).to(dev); mr.load_state_dict(torch.load(f"{HERE}/checkpoints/depth_unet_{ds.SEQ}.pt", map_location=dev)); mr.eval()
    mq = DepthUNet(in_ch=5).to(dev); mq.load_state_dict(torch.load(f"{HERE}/checkpoints/depth_unet_radar_{ds.SEQ}.pt", map_location=dev)); mq.eval()
    cpath = f"{HERE}/checkpoints/depth_unet_radarclean_{ds.SEQ}.pt"; mc = None
    if os.path.exists(cpath):
        mc = DepthUNet(in_ch=5).to(dev); mc.load_state_dict(torch.load(cpath, map_location=dev)); mc.eval()
    def full(m, x):
        with torch.no_grad(): lp = m(x[None].to(dev))[0].cpu()
        return torch.exp(F.interpolate(lp[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]).numpy()
    def dil(b, k=2):
        import scipy.ndimage as ndi; return ndi.binary_dilation(b, iterations=k)
    BANDS = [(0, 5), (5, 10), (10, 20), (20, 40)]
    MDLS = ("rgb", "radar", "clean") if mc is not None else ("rgb", "radar")
    acc = {(b, ib, mdl): [] for b in BANDS for ib in ("in", "out") for mdl in MDLS}
    cov_frac = []
    for pid in evp:
        x3 = _unet_frame(ds, cb, cirow, rows, pid, use_radar=False)[0]; x5 = _unet_frame(ds, cb, cirow, rows, pid, use_radar=True)[0]
        pr = full(mr, x3); pq = full(mq, x5)
        pc = full(mc, _unet_frame(ds, cb, cirow, rows, pid, True, clean=True)[0]) if mc is not None else None
        st = radar_stripes(ds, cb, pid)[1]                                        # (H2,W2) radar validity
        cov = dil(F.interpolate(torch.tensor(st)[None, None], size=(H, W), mode="nearest")[0, 0].numpy() > 0, k=3)
        cov_frac.append(cov.mean())
        u, v, d = lidar_px(ds, cb, rows[pid]); inb = cov[v, u]
        for (lo, hi) in BANDS:
            bm = (d >= lo) & (d < hi)
            for ib, mask in (("in", bm & inb), ("out", bm & ~inb)):
                if mask.sum():
                    acc[((lo, hi), ib, "rgb")].append(np.abs(pr[v[mask], u[mask]] - d[mask]))
                    acc[((lo, hi), ib, "radar")].append(np.abs(pq[v[mask], u[mask]] - d[mask]))
                    if mc is not None: acc[((lo, hi), ib, "clean")].append(np.abs(pc[v[mask], u[mask]] - d[mask]))
    print(f"\n=== IN-BAND de-risk ({ds.SEQ}, {len(evp)} eval fr, radar coverage {np.mean(cov_frac):.0%} of pixels) ===")
    print(f"  {'range':8s} | {'IN-BAND (radar covers)':>28s} | {'OUT-BAND (no radar)':>24s}")
    hdr_c = " {:>10s}".format("+clean") if mc is not None else ""
    print(f"  {'':8s} | {'RGB':>8s} {'+radar':>8s}{hdr_c} {'npx':>7s} | {'RGB':>8s} {'+radar':>8s}{hdr_c}")
    for (lo, hi) in BANDS:
        def med(ib, mdl):
            e = acc[((lo, hi), ib, mdl)]; return np.median(np.concatenate(e)) if e else float("nan")
        nin = sum(len(x) for x in acc[((lo, hi), "in", "rgb")])
        cin = f" {med('in','clean'):10.2f}" if mc is not None else ""
        cout = f" {med('out','clean'):10.2f}" if mc is not None else ""
        print(f"  {lo:2d}-{hi:2d} m   | {med('in','rgb'):8.2f} {med('in','radar'):8.2f}{cin} {nin:7d} | {med('out','rgb'):8.2f} {med('out','radar'):8.2f}{cout}")
    print("  (radar helps iff IN-BAND RGB+radar << IN-BAND RGB; coverage is the wall iff OUT-BAND >> IN-BAND)", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", nargs="?", default="affine", choices=["affine", "unet", "inband"])
    ap.add_argument("--dataset", default="data_verified_night"); ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--radar", action="store_true", help="add radar range+valid stripe channels (anchored completion)")
    ap.add_argument("--clean", action="store_true", help="clean radar stripes (bevtop power, ghost/speckle-suppressed) instead of raw CFAR")
    a = ap.parse_args()
    if a.cmd == "inband": inband_eval(a.dataset)
    elif a.cmd == "affine": run(a.dataset)
    else: train_unet(a.dataset, epochs=a.epochs, use_radar=a.radar, clean=a.clean)
