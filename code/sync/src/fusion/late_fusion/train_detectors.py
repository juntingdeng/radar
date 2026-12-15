"""Train the small voxel detectors center-head style on the UNION GT, SCENE-split.

Modalities: lidar (raw scan), radar (strong BEV cells). The trained CAMERA detector lives in camera_detector.py
(2D crops + monocular range regression -- a different architecture, same train split).
Target: each GT object's centre cell -> objectness 1 (classification) + regression (centre offset dx,dy within the
cell, extents w,l). Loss: BCE(objectness, pos-weighted) + L1(box reg on positive cells). Trained ONLY on the train
scenes so the Level-2 eval on test scenes is honest. Each modality only learns objects it has signal for (empty
pillars -> 0 feature -> background), so e.g. lidar naturally gets high miss rate on camera-only objects.

Saves/updates detectors_l2.pt (only the requested modalities are retrained; the rest keep their weights).
Run: python train_detectors.py [lidar radar] [radarbev] [packextra]     (default: lidar+radar, L2 train scenes only)
  radarbev: 2D-BEV radar detector (RadarBEVNet -- dense radar BEV raster instead of CFAR points) -> checkpoints/
    radarbev_{tag}.pt; warps the raster to the lidar frame via the dataset's radar->lidar extrinsic (D.RADAR_R).
    e.g. `python train_detectors.py --dataset data_verified_night radarbev`.
  packextra: BALANCED data-scale training = L2 train frames x3 (keeps glare/night/smoke weight) + ~350 pack day
  frames (stride 20) + ~380 pack night frames (stride 30), epochs=15. The day-only variant (697 day frames)
  closed the day train/test gaps (lidar 0.22->0.08, radar ->~0) but DROWNED night (lidar night miss 0.20->0.35,
  glare 0.42->0.66) -- condition balance is mandatory, not optional.

Models are tiny prototypes on ~120 frames -> weak absolute numbers; the deliverable is the working detector + the
per-modality miss-rate / recoverability it enables.
"""
import os, sys, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import data as data_l2
from voxel_detector import VoxelDetector, decode
import boxes as BX
HERE = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0); np.random.seed(0)
IN_CH = {"lidar": 4, "radar": 3}

def build_target(model, gt_boxes):
    H, W = model.H, model.W
    obj = torch.zeros(H, W); reg = torch.zeros(4, H, W); mask = torch.zeros(H, W)
    fs, ls = model.cell_centers()
    for b in gt_boxes:
        cx = (b[0] + b[2]) / 2; cy = (b[1] + b[3]) / 2; w = b[2] - b[0]; l = b[3] - b[1]
        if not (model.fmin <= cx < model.fmax and model.lmin <= cy < model.lmax): continue
        px = min(max(int((cx - model.fmin) / model.cell), 0), H - 1)
        py = min(max(int((cy - model.lmin) / model.cell), 0), W - 1)
        obj[px, py] = 1; mask[px, py] = 1
        reg[0, px, py] = cx - fs[px]; reg[1, px, py] = cy - ls[py]; reg[2, px, py] = w; reg[3, px, py] = l
    return obj, reg, mask

# ---- CenterNet-style GAUSSIAN objectness: splat each centre over its footprint (vs one hot cell) ----
def _gauss2d(d, sigma):
    a = np.arange(d) - (d - 1) / 2.0; x, y = np.meshgrid(a, a)
    return np.exp(-(x * x + y * y) / (2 * sigma * sigma)).astype(np.float32)

def _draw_gaussian(hm, px, py, radius):
    d = 2 * radius + 1; g = _gauss2d(d, d / 6.0); H, W = hm.shape
    t = min(px, radius); b = min(H - px, radius + 1); l = min(py, radius); r = min(W - py, radius + 1)
    sub = hm[px - t:px + b, py - l:py + r]; gs = g[radius - t:radius + b, radius - l:radius + r]
    np.maximum(sub, gs, out=sub)

def build_target_gaussian(model, gt_boxes, spread_reg=False):
    """Objectness = Gaussian heatmap (peak=1 at centre, decaying over footprint).
    spread_reg=False (default): reg/mask at the peak cell only.
    spread_reg=True: reg/mask ALSO spread over the footprint cells (hm>0.01) -- every covered cell regresses the
    offset to the SHARED centre + the same (w,l), so any firing cell can recover the box (more positive reg samples)."""
    H, W = model.H, model.W
    hm = np.zeros((H, W), np.float32); reg = torch.zeros(4, H, W); mask = torch.zeros(H, W)
    fs, ls = model.cell_centers()
    for b in gt_boxes:
        cx = (b[0] + b[2]) / 2; cy = (b[1] + b[3]) / 2; w = b[2] - b[0]; l = b[3] - b[1]
        if not (model.fmin <= cx < model.fmax and model.lmin <= cy < model.lmax): continue
        px = min(max(int((cx - model.fmin) / model.cell), 0), H - 1)
        py = min(max(int((cy - model.lmin) / model.cell), 0), W - 1)
        radius = max(2, int(0.4 * min(w, l) / model.cell))        # ~0.4x object half-extent in cells
        _draw_gaussian(hm, px, py, radius)
        cells = [(px, py)]
        if spread_reg:                                            # all footprint cells the Gaussian meaningfully covers
            cells = [(ix, iy) for ix in range(max(0, px - radius), min(H, px + radius + 1))
                              for iy in range(max(0, py - radius), min(W, py + radius + 1)) if hm[ix, iy] > 0.01]
        for ix, iy in cells:                                      # offset from THIS cell to the shared centre + size
            mask[ix, iy] = 1
            reg[0, ix, iy] = cx - fs[ix]; reg[1, ix, iy] = cy - ls[iy]; reg[2, ix, iy] = w; reg[3, ix, iy] = l
    return torch.from_numpy(hm), reg, mask

def focal_loss(logits, hm):
    """CenterNet penalty-reduced focal loss. logits/hm: (H,W); hm==1 at peaks, Gaussian elsewhere."""
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = hm.eq(1).float(); neg_w = torch.pow(1 - hm, 4)
    pos_loss = -torch.pow(1 - p, 2) * torch.log(p) * pos
    neg_loss = -neg_w * torch.pow(p, 2) * torch.log(1 - p) * (1 - pos)
    return (pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1)

LAM_SIGMA = 0.5; LAM_RADIUS = 0.5; LOG_A0 = float(np.log(0.4))   # L2 prior weights + radius-coeff anchor log(0.4)
def render_gaussian_torch(model, gt_boxes, log_s, log_a, win=6):
    """Differentiable objectness heatmap. sigma = (2*radius+1)/6 * exp(log_s), radius = exp(log_a)*min(w,l)/cell.
    log_s = global sigma-scale (spread baseline); log_a = log of the size-coefficient (was fixed 0.4) -> size slope.
    reg/mask stay centre-only. Both are degenerate free (focal shrinks by inflating spread), so the caller anchors
    them: LAM_SIGMA*log_s^2 + LAM_RADIUS*(log_a-log0.4)^2."""
    H, W = model.H, model.W
    reg = torch.zeros(4, H, W); mask = torch.zeros(H, W); fs, ls = model.cell_centers(); maps = []
    for b in gt_boxes:
        cx = (b[0] + b[2]) / 2; cy = (b[1] + b[3]) / 2; w = b[2] - b[0]; l = b[3] - b[1]
        if not (model.fmin <= cx < model.fmax and model.lmin <= cy < model.lmax): continue
        px = min(max(int((cx - model.fmin) / model.cell), 0), H - 1)
        py = min(max(int((cy - model.lmin) / model.cell), 0), W - 1)
        radius = torch.exp(log_a) * (min(w, l) / model.cell)               # learnable size-coefficient (was 0.4)
        sigma = (2 * radius + 1) / 6.0 * torch.exp(log_s)                  # learnable spread
        i0, i1 = max(0, px - win), min(H, px + win + 1); j0, j1 = max(0, py - win), min(W, py + win + 1)
        gx, gy = torch.meshgrid((torch.arange(i0, i1).float() - px), (torch.arange(j0, j1).float() - py), indexing="ij")
        g = torch.exp(-(gx * gx + gy * gy) / (2 * sigma * sigma))
        m = torch.zeros(H, W); m[i0:i1, j0:j1] = g; maps.append(m)        # index-put is autograd-safe
        mask[px, py] = 1; reg[0, px, py] = cx - fs[px]; reg[1, px, py] = cy - ls[py]; reg[2, px, py] = w; reg[3, px, py] = l
    hm = torch.stack(maps).amax(0) if maps else torch.zeros(H, W)
    return hm, reg, mask

def frame_pts(f, modality):
    return torch.tensor(f["lidar_pts"] if modality == "lidar" else f["radar_pts"]).float()

def _augment_bev(pts, boxes, rng):
    """BEV augmentation for the data-starved (verified) path: random yaw + lateral flip + scale + translation
    jitter, applied consistently to the point cloud (col0=fwd, col1=lat) and the GT boxes [x1,y1,x2,y2].
    -> (torch pts, list of box arrays). Sweep-validated on lidar: held-out AP ~0.05 -> ~0.13, variance ~halved."""
    th = float(rng.uniform(-0.3, 0.3)); c, s = np.cos(th), np.sin(th)
    flip = -1.0 if rng.random() < 0.5 else 1.0
    sc = float(rng.uniform(0.95, 1.05)); tx, ty = float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1))
    def xf(x, y):
        y = y * flip; return (c * x - s * y) * sc + tx, (s * x + c * y) * sc + ty
    p = np.asarray(pts, np.float32).copy(); p[:, 0], p[:, 1] = xf(p[:, 0], p[:, 1])
    nb = []
    for b in boxes:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; w, l = (b[2] - b[0]) * sc, (b[3] - b[1]) * sc
        cx, cy = xf(cx, cy); nb.append(np.array([cx - w / 2, cy - l / 2, cx + w / 2, cy + l / 2], np.float64))
    return torch.tensor(p).float(), nb

def train_one(modality, in_ch, frames, epochs=80, lr=3e-3, augment=False, stream=False, gaussian=False,
              spread_reg=False, learn_sigma=False, learn_radius=False):
    model = VoxelDetector(in_ch=in_ch)
    log_s = torch.nn.Parameter(torch.zeros(1)) if learn_sigma else None   # learnable log-sigma-scale (prior-anchored)
    log_a = (torch.nn.Parameter(torch.tensor([LOG_A0])) if learn_radius    # learnable radius size-coeff (was 0.4)
             else torch.tensor([LOG_A0]))                                  #   fixed at 0.4 if not learning it
    opt = torch.optim.Adam(list(model.parameters()) + ([log_s] if learn_sigma else [])
                           + ([log_a] if learn_radius else []), lr)
    bt = ((lambda m, bx: build_target_gaussian(m, bx, spread_reg=spread_reg)) if gaussian
          else build_target)                                          # Gaussian heatmap + focal, or one-hot + BCE
    if augment or stream:                                # streaming path: per-epoch, no cached target tensors (memory-safe)
        raw = [(np.asarray(f["lidar_pts"] if modality == "lidar" else f["radar_pts"], np.float32),   # view, not copy
                [np.asarray(u["box"], np.float64) for u in f["union_gt"]]) for f in frames]
        raw = [(p, b) for p, b in raw if len(p)]
        print(f"  [{modality}] {len(raw)} train frames ({'BEV-augmented' if augment else 'streamed'}"
              f"{', gaussian+focal' if gaussian else ''}, {epochs} ep)", flush=True)
        rng = np.random.default_rng(0)
        for ep in range(epochs):
            model.train(); tot = 0.0
            for i in rng.permutation(len(raw)):
                pts, boxes = (_augment_bev(*raw[i], rng) if augment
                              else (torch.tensor(raw[i][0]).float(), raw[i][1]))   # stream = identity (no aug)
                if learn_sigma: obj_t, reg_t, mask = render_gaussian_torch(model, boxes, log_s, log_a)
                else:           obj_t, reg_t, mask = bt(model, boxes)
                out = model(pts); ol = out[0]; reg = out[1:]
                npos = max(1.0, mask.sum().item())
                if learn_sigma:
                    lobj = focal_loss(ol, obj_t) + LAM_SIGMA * (log_s ** 2).sum()   # prior anchors sigma to the rule
                    if learn_radius: lobj = lobj + LAM_RADIUS * ((log_a - LOG_A0) ** 2).sum()
                elif gaussian:
                    lobj = focal_loss(ol, obj_t)
                else:
                    pw = torch.tensor((model.H * model.W) / npos).clamp(5, 200)
                    lobj = F.binary_cross_entropy_with_logits(ol, obj_t, pos_weight=pw)
                lreg = (F.l1_loss(reg, reg_t, reduction="none") * mask).sum() / (npos * 4)
                opt.zero_grad(); (lobj + lreg).backward(); opt.step(); tot += (lobj + lreg).item()
            if ep % 10 == 0 or ep == epochs - 1:
                sx = (f"  sigma_scale={float(torch.exp(log_s)):.3f}"
                      + (f" radius_coef={float(torch.exp(log_a)):.3f}" if learn_radius else "")) if learn_sigma else ""
                print(f"    ep {ep:3d} loss {tot/max(1,len(raw)):.3f}{sx}")
        model.eval()
        if learn_sigma:
            rc = f" radius_coef = {float(torch.exp(log_a)):.3f} (was 0.4)" if learn_radius else ""
            print(f"  [{modality}] learned sigma_scale = {float(torch.exp(log_s)):.3f} (x rule){rc}", flush=True)
        return model
    # ---- L2 path (UNCHANGED): precompute targets once, no augmentation ----
    data = []
    for f in frames:
        pts = frame_pts(f, modality)
        if len(pts) == 0: continue
        gt = [u["box"] for u in f["union_gt"]]
        data.append((pts, *build_target(model, gt)))
    print(f"  [{modality}] {len(data)} train frames")
    for ep in range(epochs):
        model.train(); tot = 0.0; np.random.shuffle(data)
        for pts, obj_t, reg_t, mask in data:
            out = model(pts); ol = out[0]; reg = out[1:]
            npos = max(1.0, mask.sum().item())
            pw = torch.tensor((model.H * model.W) / npos).clamp(5, 200)
            lobj = F.binary_cross_entropy_with_logits(ol, obj_t, pos_weight=pw)
            lreg = (F.l1_loss(reg, reg_t, reduction="none") * mask).sum() / (npos * 4)
            loss = lobj + lreg
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        if ep % 20 == 0 or ep == epochs - 1:
            print(f"    ep {ep:3d} loss {tot/len(data):.3f}")
    model.eval(); return model

def quick_recall(model, modality, frames, iou_thr=0.3):
    """fraction of union-GT objects with a decoded proposal IoU>=thr (sanity of the trained detector)."""
    tp = tot = 0
    for f in frames:
        pts = frame_pts(f, modality)
        if len(pts) == 0: continue
        b, s = decode(model, model(pts), score_thr=0.3, topk=20)
        G = np.stack([u["box"] for u in f["union_gt"]]) if f["union_gt"] else np.zeros((0, 4))
        tot += len(G)
        if len(G) and len(b):
            M = BX.iou_matrix(G, b)
            tp += int((M.max(1) >= iou_thr).sum())
    return tp / max(1, tot)

def train_radarbev(frames, R, epochs=80, lr=3e-3):
    """2D-BEV radar detector (RadarBEVNet): the DENSE radar BEV power field (warped to the lidar frame via the
    radar->lidar extrinsic R, rasterised to the detector grid) -> center head. Same one-hot target + BCE/L1 loss
    as train_one; only the input differs (dense raster vs scatter-max CFAR points). R = identity leaves radar in
    its own frame. -> (model, mu, sd) where mu/sd normalise the raster (train stats, saved with the checkpoint)."""
    from voxel_detector import RadarBEVNet
    R = np.asarray(R, float); m = RadarBEVNet(in_ch=1)
    fmin, fmax, lmin, lmax, cell, Hh, Ww = m.fmin, m.fmax, m.lmin, m.lmax, m.cell, m.H, m.W
    def raster(f):
        bev = np.nan_to_num(np.asarray(f["radar_bev"], float)); fa = np.asarray(f["fa"], float); la = np.asarray(f["la"], float)
        rad = np.zeros((Hh, Ww), np.float32); FA, LA = np.meshgrid(fa, la, indexing="ij")
        LFw = R[0, 0]*FA + R[0, 1]*LA + R[0, 3]; LLw = R[1, 0]*FA + R[1, 1]*LA + R[1, 3]   # radar -> lidar frame
        mm = (LFw >= fmin) & (LFw < fmax) & (LLw >= lmin) & (LLw < lmax) & np.isfinite(bev)
        gx = ((LFw[mm]-fmin)/cell).astype(int); gy = ((LLw[mm]-lmin)/cell).astype(int)
        np.maximum.at(rad, (gx, gy), bev[mm]); return rad
    data = [(raster(f), *build_target(m, [u["box"] for u in f["union_gt"]])) for f in frames]
    allr = np.stack([d[0] for d in data]); mu, sd = float(allr.mean()), float(allr.std() + 1e-6)
    print(f"  [radarbev] {len(data)} train frames, raster mu {mu:.2f} sd {sd:.2f}, {epochs} ep", flush=True)
    opt = torch.optim.Adam(m.parameters(), lr)
    for ep in range(epochs):
        m.train(); np.random.shuffle(data); tot = 0.0
        for rad, obj_t, reg_t, mask in data:
            x = torch.tensor((rad - mu) / sd).float()[None]
            out = m(x); ol = out[0]; reg = out[1:]; npos = max(1.0, mask.sum().item())
            pw = torch.tensor((Hh * Ww) / npos).clamp(5, 200)
            lobj = F.binary_cross_entropy_with_logits(ol, obj_t, pos_weight=pw)
            lreg = (F.l1_loss(reg, reg_t, reduction="none") * mask).sum() / (npos * 4)
            opt.zero_grad(); (lobj + lreg).backward(); opt.step(); tot += (lobj + lreg).item()
        if ep % 20 == 0 or ep == epochs - 1: print(f"    ep {ep:3d} loss {tot/len(data):.3f}")
    m.eval(); return m, mu, sd

if __name__ == "__main__":
    import data
    dataset = "data_l2"                                  # --dataset data_l2 (default) | data_verified
    if "--dataset" in sys.argv:
        i = sys.argv.index("--dataset"); dataset = sys.argv[i + 1]; del sys.argv[i:i + 2]
    D = data.variant(dataset)
    tag = dataset.replace("data_", "")                   # l2 -> detectors_l2.pt ; verified -> detectors_verified.pt
    OUT = f"{HERE}/checkpoints/detectors_{tag}.pt"
    which = [m for m in sys.argv[1:] if m in IN_CH]
    do_radarbev = "radarbev" in sys.argv                 # 2D-BEV radar detector (dense raster, own checkpoint)
    if not which and not do_radarbev: which = ["lidar", "radar"]
    frames = D.load_frames()
    if dataset == "data_l2" and not os.path.exists(f"{HERE}/split.json"):
        pids = sorted({f["pid"] for f in frames}); rng = np.random.default_rng(0); rng.shuffle(pids)
        trp0 = set(pids[:int(0.7 * len(pids))])
        json.dump(dict(note="canonical scene split -- single source of truth", seed=0, train_frac=0.7,
                       n_scenes=len(pids), train_pids=sorted(trp0),
                       test_pids=sorted(set(pids) - trp0)), open(f"{HERE}/split.json", "w"), indent=1)
        print(f"created {HERE}/split.json")
    trp = D.load_split()                                 # each dataset owns its split (split.json / split_verified.json)
    tr = [f for f in frames if f["pid"] in trp]; te = [f for f in frames if f["pid"] not in trp]
    nsc = len({f["pid"] for f in frames})
    extra = []
    if "packextra" in sys.argv and dataset == "data_l2":   # pack_day is the l2 benchmark packs only
        import pack_day
        extra = pack_day.pack_frames("2026.05.08", stride=20) + pack_day.pack_frames("2026.05.11", stride=30)
        tr = tr * 3                                     # oversample L2 frames: glare/smoke exist ONLY there
    elif "dayonly" in sys.argv and dataset == "data_l2":   # L2 DAY-ONLY control: isolates the diversity confound
        import pack_day
        extra = pack_day.pack_frames("2026.05.08", stride=20)   # 05.08 day pack only -- NO night/glare/smoke
        tr = [f for f in tr if f["cls"] == "day_clean"] * 3
        OUT = f"{HERE}/checkpoints/detectors_l2day.pt"                       # separate ckpt (don't clobber detectors_l2.pt)
    elif "bench" in sys.argv and dataset == "data_l2":          # benchmark TRAIN split (stride 5 -- SAME frames as the camera)
        import pack_day
        scope = "day" if "benchday" in sys.argv else "mixed"    # day = 0508 clear only ; mixed = 0508 day + 0511 night
        seqs = ["2026.05.08"] if scope == "day" else ["2026.05.08", "2026.05.11"]
        extra = []                                              # stride 5 = CAM_STRIDE: all 3 modalities on the same frames
        for s in seqs: extra += pack_day.pack_frames(s, stride=5, split="train", l2_guard=False, max_pts=12000)
        tr = []                                                 # train purely on the benchmark train split (val held out)
        OUT = f"{HERE}/checkpoints/detectors_bench_{scope}.pt"
    if "vguard" in sys.argv:                                     # drop 05.08 frames near a verified-eval pid (no v-ev leak)
        gp = set(json.load(open(f"{HERE}/split_verified.json"))["eval_pids"])
        nb = lambda p: any(abs(p - g) <= 50 for g in gp)
        n0e, n0t = len(extra), len(tr)
        extra = [f for f in extra if not (f["seq"] == "2026.05.08" and nb(f["pid"]))]
        tr = [f for f in tr if not (f["seq"] == "2026.05.08" and nb(f["pid"]))]
        OUT = OUT[:-3] + "_vg.pt"
        print(f"[vguard] dropped {n0e-len(extra)} pack + {n0t-len(tr)} L2 frames near verified-eval -> {os.path.basename(OUT)}")
    aug = dataset in ("data_verified", "data_verified_auto")   # data-starved verified set (same recipe, auto labels)
    # Sweep-validated recipe: LIDAR gets BEV augmentation + fewer epochs (held-out AP 0.07 -> ~0.13). RADAR's
    # range-dependent power structure is DISTORTED by BEV augmentation (measured: 0.26 -> 0.15), so radar keeps
    # the L2-style recipe. L2 path entirely unchanged (80 ep / 15 packextra, no augmentation).
    bench = "bench" in sys.argv; gauss = "gaussian" in sys.argv        # gaussian = CenterNet heatmap+focal head
    sreg = "spreadreg" in sys.argv                                     # also spread reg/mask over the footprint
    lrad = "learnradius" in sys.argv                                   # learnable radius size-coeff (implies learnsigma)
    lsig = "learnsigma" in sys.argv or lrad                            # learnable prior-anchored sigma (obj splat)
    if gauss or lsig: OUT = OUT[:-3] + ("_gauss_lsr.pt" if lrad else ("_gauss_ls.pt" if lsig else
                                        ("_gauss_sr.pt" if sreg else "_gauss.pt")))
    def _recipe(m):
        base = dict(gaussian=gauss, spread_reg=sreg, learn_sigma=lsig, learn_radius=lrad)
        if aug and m == "lidar": return dict(epochs=20, augment=True, **base)
        if bench: return dict(epochs=15, augment=False, stream=True, **base)
        return dict(epochs=15 if extra else 80, augment=False, **base)
    print(f"[{dataset}] {len(frames)} frames -> train {len(tr)}+{len(extra)} extra / test {len(te)}  ({nsc} scenes); "
          + ("training lidar: 20ep+aug / others: 80ep" if aug else f"training {which} for {15 if extra else 80} epochs"))
    ck = torch.load(OUT, map_location="cpu") if os.path.exists(OUT) else {}
    models = {m: train_one(m, IN_CH[m], tr + extra, **_recipe(m)) for m in which}
    for m, mod in models.items():
        print(f"union-GT recall@0.3 [{m}]:  test {quick_recall(mod, m, te):.2f}  train {quick_recall(mod, m, tr):.2f}")
        ck[m] = mod.state_dict()
    if which:                                            # only (re)write the voxel checkpoint if voxel modalities trained
        ck["train_pids"] = sorted(trp)
        torch.save(ck, OUT)
        print(f"saved {OUT} (modalities: {[k for k in ck if k != 'train_pids']})")
    if do_radarbev:                                      # 2D-BEV radar detector -> checkpoints/radarbev_{tag}.pt
        R = getattr(D, "RADAR_R", np.eye(4))             # dataset's radar->lidar extrinsic (aligned); identity if absent
        m2d, mu, sd = train_radarbev(tr + extra, R, epochs=15 if extra else 80)
        rbout = f"{HERE}/checkpoints/radarbev_{tag}.pt"
        torch.save(dict(model=m2d.state_dict(), mu=mu, sd=sd, train_pids=sorted(trp)), rbout)
        print(f"saved {rbout}")
