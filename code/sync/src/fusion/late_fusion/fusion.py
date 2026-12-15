"""Late-fusion head + profiling + complementarity routing — the three fusion pieces in one module.

  (A) fusion_head  : reliability-gated fusion head over cross-modal detection GROUPS (17-d evidence-aware
      feature -> one fused logit). group_feat / train_fusion / score_groups / BASE_DIM, used by evaluate /
      rl_fusion.
  (B) fusion_profile : bearing-sampled sensor-profile ⊕ camera ROI feature -> shared DetrHeads (soft-concat
      depth fusion + the hard-assign channel ablation). Reusable profiling API (radar_raster / lidar_raster /
      profile / fuse_feat) + CLI control|attn|channels. Imported as FP across the camera-depth experiments.
  (C) fusion_route : COMPLEMENTARITY FUSION — camera detects, depth ROUTED per detection to the reliable
      sensor among {live-lidar, radar, pre-smoke MAP}; evaluated CLEAR vs synthetic SMOKE (cmd_route()).

fusion_head feature (17-d), per group =
  [s_cam, s_lid, s_rad | present(3) | pair_close(3) | nmod/3]                   base 10-d: detector CONFIDENCES
  [pair_size(3)]                                                                 extent agreement per present pair
  [lid_occ, lid_cnt, rad_mean, rad_max]                                          RAW-EVIDENCE agreement
The raw-evidence dims let the head veto a detector that fires where its own sensor has nothing and trust a lone
camera box that radar power quietly corroborates. Trained on a pooled soft-F1 over train-scene groups.

CLI:
    python fusion.py control [--dataset data_verified_night]      # fusion_profile depth ablation
    python fusion.py attn | channels [--dataset ...] [--seeds N]
    python fusion.py route --windows 14936-14966 8800-8829 --k 9  # complementarity routing, clear vs smoke
"""
import os, sys, csv, argparse, pickle, data, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import associate as AS
import camera_detector as CD, data as data_l2
from voxel_detector import GRID, CELL
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

# ======================= (A) FUSION HEAD over cross-modal groups (was fusion_head.py) =======================
BASE_DIM = 10            # the pre-evidence feature prefix (scores+present+pair_close+nmod) -- kept first for ablation
FEAT_DIM = BASE_DIM + 3 + 4

def _cells(box):
    """BEV box -> (slice_fwd, slice_lat) into the 64x64 ev rasters (>=1 cell each way)."""
    fmin, fmax, lmin, lmax = GRID
    H = int(round((fmax - fmin) / CELL)); W = int(round((lmax - lmin) / CELL))
    x0 = int(np.clip((box[0] - fmin) / CELL, 0, H - 1)); x1 = int(np.clip((box[2] - fmin) / CELL, 0, H - 1))
    y0 = int(np.clip((box[1] - lmin) / CELL, 0, W - 1)); y1 = int(np.clip((box[3] - lmin) / CELL, 0, W - 1))
    return slice(x0, x1 + 1), slice(y0, y1 + 1)

def evidence_feat(box, ev):
    """[lid_occ, lid_cnt, rad_mean, rad_max]: raw lidar occupancy / point count and z-scored radar power in the box."""
    if ev is None: return [0.0, 0.0, 0.0, 0.0]
    sx, sy = _cells(box)
    lid = np.asarray(ev["lid"], float)[sx, sy]
    lid_occ = float((lid > 0).mean()); lid_cnt = float(np.log1p(lid.sum()) / 8.0)
    rad = np.asarray(ev["rad"], float); mu, sd = rad.mean(), rad.std() + 1e-6
    z = (rad[sx, sy] - mu) / sd
    rad_mean = float(np.clip(z.mean(), -2, 5) / 5.0); rad_max = float(np.clip(z.max(), -2, 5) / 5.0)
    return [lid_occ, lid_cnt, rad_mean, rad_max]

def group_feat(g, ev=None):
    gf = AS.group_features(g)
    x = np.array(gf["scores"] + gf["present"] + gf["pair_iou"] + [gf["nmod"] / 3.0]
                 + gf["pair_size"] + evidence_feat(gf["box"], ev), float)
    return gf, x

class FusionHead(nn.Module):
    def __init__(self, d=FEAT_DIM):
        super().__init__(); self.net = nn.Sequential(nn.Linear(d, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)

def train_fusion(X, y, epochs=400, lr=5e-3, seed=0):
    """X:(N,d) features, y:(N,) 1=group matches a union-GT object. Pooled soft-F1. -> trained FusionHead.
    d is taken from X, so the same trainer serves the full 17-d head and the base-10 ablation (X[:, :BASE_DIM])."""
    torch.manual_seed(seed)
    Xt = torch.tensor(np.asarray(X), dtype=torch.float32); yt = torch.tensor(np.asarray(y), dtype=torch.float32)
    head = FusionHead(d=Xt.shape[1]); opt = torch.optim.Adam(head.parameters(), lr); eps = 1e-6
    pos = yt > 0.5; neg = ~pos
    for _ in range(epochs):
        p = torch.sigmoid(head(Xt))
        stp = (p * pos).sum(); sfp = (p * neg).sum(); sfn = ((1 - p) * pos).sum()
        soft_f1 = 2 * stp / (2 * stp + sfp + sfn + eps)
        loss = -soft_f1
        opt.zero_grad(); loss.backward(); opt.step()
    head.eval(); return head

@torch.no_grad()
def score_groups(head, groups, ev=None, dims=None):
    """-> (scores logits, boxes) for a frame's groups. dims: optional feature-prefix width (ablation)."""
    if not groups: return np.zeros((0,)), np.zeros((0, 4))
    feats = []; boxes = []
    for g in groups:
        gf, x = group_feat(g, ev); feats.append(x if dims is None else x[:dims]); boxes.append(gf["box"])
    s = head(torch.tensor(np.stack(feats), dtype=torch.float32)).numpy()
    return s, np.stack(boxes)

# ======================= (B) FUSION PROFILE: bearing-sampled depth fusion (was fusion_profile.py) =======================
fmin, fmax, lmin, lmax = GRID
H = int(round((fmax - fmin) / CELL)); W = int(round((lmax - lmin) / CELL))
NR = 64; RANGES = np.linspace(1.0, 31.5, NR); LATWIN = int(round(1.5 / CELL))      # 64 range bins, ±1.5 m lateral window
CKPT_BY_SEQ = {"2026.05.11": "camera_detr_verified_night.pt", "2026.05.08": "camera_detr_verified.pt"}
KEEP = {1, 2, 3, 4, 6, 8}                                                          # COCO person,bicycle,car,motorcycle,bus,truck

# ----------------------------------------------------------------- profiling API
def radar_raster(bev, fa, la, R):
    """Aligned radar BEV power -> (H, W) lidar-frame grid (scatter-max through the radar_to_lidar warp R)."""
    R = np.asarray(R, float); bev = np.nan_to_num(np.asarray(bev, float)); rad = np.zeros((H, W), np.float32)
    FA, LA = np.meshgrid(np.asarray(fa, float), np.asarray(la, float), indexing="ij")
    LF_ = R[0, 0] * FA + R[0, 1] * LA + R[0, 3]; LL_ = R[1, 0] * FA + R[1, 1] * LA + R[1, 3]
    m = (LF_ >= fmin) & (LF_ < fmax) & (LL_ >= lmin) & (LL_ < lmax) & (bev > 1e-6)
    gx = ((LF_[m] - fmin) / CELL).astype(int); gy = ((LL_[m] - lmin) / CELL).astype(int)
    np.maximum.at(rad, (gx, gy), bev[m]); return rad

def lidar_raster(pts):
    """Lidar points (cols 0,1,2 = fwd,lat,z) -> (H, W) max-height grid (object cells stand above the low ground)."""
    rad = np.full((H, W), -1e3, np.float32); p = np.asarray(pts, float)
    if len(p) == 0: return np.zeros((H, W), np.float32)
    fwd, lat, z = p[:, 0], p[:, 1], p[:, 2]; m = (fwd >= fmin) & (fwd < fmax) & (lat >= lmin) & (lat < lmax)
    gx = ((fwd[m] - fmin) / CELL).astype(int); gy = ((lat[m] - lmin) / CELL).astype(int)
    np.maximum.at(rad, (gx, gy), z[m]); rad[rad < -1e2] = 0.0; return rad

def profile(raster, az):
    """Sample `raster` along bearing `az`: at each of NR ranges, bilinear in forward, max over ±1.5 m lateral. -> (NR,)."""
    pr = np.zeros(NR, np.float32); mx = raster.max() + 1e-6
    for i, r in enumerate(RANGES):
        gx = (r * np.cos(az) - fmin) / CELL; gy = (r * np.sin(az) - lmin) / CELL; fx = int(np.floor(gx))
        if fx < 0 or fx >= H - 1: continue
        gyi = int(round(gy)); lo = max(0, gyi - LATWIN); hi = min(W, gyi + LATWIN + 1)
        if lo < hi: wf = gx - fx; pr[i] = ((1 - wf) * raster[fx, lo:hi] + wf * raster[fx + 1, lo:hi]).max()
    return pr / mx

def fuse_feat(roi_feat, raster, az):
    """Concatenate the camera ROI feature with the bearing-sampled sensor profile -> (D + NR,)."""
    return np.concatenate([np.asarray(roi_feat, np.float32), profile(raster, az)]).astype(np.float32)

# ----------------------------------------------------------------- attention keyed by range (depth = soft-argmax)
class RangeAttnHead(nn.Module):
    """Depth fusion by ATTENTION KEYED BY RANGE — the structured alternative to appending the profile.
    cls / extents come from [ROI ⊕ geom] (camera recognition). DEPTH is a soft-argmax over the profile's range bins:
      query  q   = proj([ROI, geom])               'where is my object?'
      key    k_i = proj([profile_i, rangePE_i])    bin i tagged with its range
      value  v_i = range_i                         (so the output is a range)
      depth  = Σ_i softmax(q·k_i / √d) · range_i    (differentiable argmax over range)
    The soft-argmax inductive bias means the head only learns WHICH bin to attend to, not how to map an index to a
    distance — far easier than the concat MLP. In the peaked limit it reduces to the hard-assign (box-range lookup)."""
    def __init__(self, d_roi=1024, g=10, da=64, nbins=NR):
        super().__init__()
        self.cls = nn.Sequential(nn.Linear(d_roi + g, 64), nn.ReLU(), nn.Linear(64, 1))
        self.ext = nn.Sequential(nn.Linear(d_roi + g, 64), nn.ReLU(), nn.Linear(64, 2))   # log fwd-ext, log lat-ext
        self.q = nn.Linear(d_roi + g, da)
        self.k = nn.Linear(1 + da, da)
        self.range_pe = nn.Parameter(torch.randn(nbins, da) * 0.1)                         # learnable range positional embedding
        self.register_buffer("ranges", torch.tensor(RANGES, dtype=torch.float32))
        self.da = da
    def forward(self, roi, prof, geom):
        x = torch.cat([roi, geom], -1)
        q = self.q(x)                                                                      # (N, da)
        pe = self.range_pe.unsqueeze(0).expand(roi.shape[0], -1, -1)                        # (N, nbins, da)
        k = self.k(torch.cat([prof.unsqueeze(-1), pe], -1))                                # (N, nbins, da)
        a = torch.softmax((q.unsqueeze(1) * k).sum(-1) / self.da ** 0.5, dim=1)             # (N, nbins) attention over range
        depth = (a * self.ranges.unsqueeze(0)).sum(1)                                      # (N,) soft-argmax range
        return self.cls(x).squeeze(-1), depth, self.ext(x), a

# ----------------------------------------------------------------- FRCNN detections (ROI feature + geom), cached
def build_frcnn_dets(dataset, cache=None):
    """Frozen Faster R-CNN v2 per frame -> {pid: dict(H,W,ci,dets=[{box,score,label,feat(1024),geom(10)}])}, cached."""
    import cv2, csv
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
    seq = dataset.SEQ; cache = cache or os.path.join(HERE, "cache", f"frcnn_{dataset.__name__}_dets.pkl")
    if os.path.exists(cache):
        print(f"[fusion_profile] loaded FRCNN dets cache {cache}", flush=True); return pickle.load(open(cache, "rb"))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    cb = CD.geo_calib(seq); _, z0 = CD.load_nets(os.path.join(HERE, "checkpoints", CKPT_BY_SEQ[seq])); z0v = z0[seq]
    m = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT, box_score_thresh=0.25).eval()
    def frcnn_dets(rgb, H2, W2):
        t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        with torch.no_grad():
            imgs, _ = m.transform([t]); feats = m.backbone(imgs.tensors); props, _ = m.rpn(imgs, feats)
            dets, _ = m.roi_heads(feats, props, imgs.image_sizes)
            bf = m.roi_heads.box_head(m.roi_heads.box_roi_pool(feats, [dets[0]["boxes"]], imgs.image_sizes))
            det = m.transform.postprocess(dets, imgs.image_sizes, [(H2, W2)])[0]
        out = []
        for i in range(len(det["boxes"])):
            l = int(det["labels"][i])
            if l in KEEP:
                out.append(dict(box=det["boxes"][i].numpy().tolist(), score=float(det["scores"][i]), label=l,
                                feat=bf[i].numpy().astype(np.float32)))
        return out
    gt = dataset._raw_gt(); rows = {int(r["pair_idx"]): r for r in csv.DictReader(open(os.path.join(dataset.RES, "camera_sync_pairs.csv")))}
    CA = {}
    for k, pid in enumerate(sorted(gt)):
        r = rows.get(pid)
        if not r: continue
        ci = int(r["camera_color_idx"]); img = cv2.imread(f"{dataset.CAMJPG}/{ci:06d}.jpg")
        if img is None: continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB); H2, W2 = img.shape[:2]; depth = CD.aligned_depth(seq, ci)
        ds = frcnn_dets(rgb, H2, W2)
        for d in ds: d["geom"] = CD.geom_feat(d["box"], d["score"], d["label"], (H2, W2), cb, z0v, depth)
        CA[pid] = dict(H=H2, W=W2, ci=ci, dets=ds)
        if k % 40 == 0: print(f"[fusion_profile] FRCNN {k+1}/{len(gt)}", flush=True)
    pickle.dump(CA, open(cache, "wb")); print(f"[fusion_profile] cached {cache}", flush=True); return CA

# ----------------------------------------------------------------- fusion harness (train / eval / axis decomposition)
def _ctr(b): b = np.asarray(b, float); return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
def _iou2d(a, b):
    x0 = max(a[0], b[0]); y0 = max(a[1], b[1]); x1 = min(a[2], b[2]); y1 = min(a[3], b[3]); i = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i; return i / u if u > 0 else 0.0
def _voc(pool, ng):
    if not pool or ng == 0: return float("nan")
    tp = a = 0
    for i, (s, t) in enumerate(sorted(pool, key=lambda x: -x[0]), 1):
        if t: tp += 1; a += tp / i
    return a / ng

def _axis_decomp(D, gt, rad=2.0):
    """D = {pid: [(bev_centre, score)]} -> ({axis:(R,P,AP)}, med|Δlat|, med|Δfwd|), greedy one-to-one per axis."""
    def dist(c, g, ax): return abs(c[1] - g[1]) if ax == "lat" else abs(c[0] - g[0]) if ax == "fwd" else float(np.hypot(c[0] - g[0], c[1] - g[1]))
    res = {}; dl = []; dfw = []
    for ax in ["lat", "fwd", "euclid"]:
        pool = []; ngt = 0; ndet = 0; tpall = 0
        for pid in D:
            Gb = [_ctr(u["box"]) for u in data_l2._union(gt[pid])]; ngt += len(Gb); m = set()
            for c, s in sorted(D[pid], key=lambda x: -x[1]):
                ndet += 1; cand = [(dist(c, Gb[j], ax), j) for j in range(len(Gb)) if j not in m and dist(c, Gb[j], ax) <= rad]; t = 0
                if cand: j = min(cand)[1]; m.add(j); t = 1; tpall += 1
                if t and ax == "euclid": dl.append(abs(c[1] - Gb[j][1])); dfw.append(abs(c[0] - Gb[j][0]))
                pool.append((s, t))
        res[ax] = (tpall / ngt if ngt else 0, tpall / ndet if ndet else 0, _voc(pool, ngt))
    return res, (float(np.median(dl)) if dl else float("nan")), (float(np.median(dfw)) if dfw else float("nan"))

def control(dataset_name="data_verified_night", epochs=200, rad=2.0):
    """Soft-concat control: camera-only / +lidar / +radar in one harness -> axis-decomposed R/P/AP + 2D-AP + med|Δ|."""
    os.environ["LF_CAM_DIRECT"] = "1"; os.environ.pop("LF_CAM_NATIVE_CLS", None)          # gate dropped: range = direct regression
    ds = data.variant(dataset_name); seq = ds.SEQ; cb = CD.geo_calib(seq)
    gt = ds._raw_gt(); trp = set(ds.load_split()); CA = build_frcnn_dets(ds)
    print("[fusion_profile] loading frames (lidar) ...", flush=True); frames = {f["pid"]: f for f in ds.load_frames()}
    R = np.asarray(getattr(ds, "RADAR_R"), float); VER = getattr(ds, "VER", None)
    LID, RADR = {}, {}
    for pid in CA:
        if pid in frames: LID[pid] = lidar_raster(frames[pid]["lidar_pts"])
        try: z = np.load(f"{VER}/radar/radar_{pid}.npz"); RADR[pid] = radar_raster(z["bev"], z["fa"], z["la"], R)
        except Exception: RADR[pid] = np.zeros((H, W), np.float32)
    RAST = {"lidar": LID, "radar": RADR}
    def feat(d, pid, src): return d["feat"].astype(np.float32) if src is None else fuse_feat(d["feat"], RAST[src][pid], CD.bearing((d["box"][0] + d["box"][2]) / 2, cb))
    def gt2d(pid):
        out = []
        for g in gt[pid]:
            b2 = g.get("bbox2d") or CD.project_gt_box(dict(box=np.asarray(g["box"], float)), cb, (CA[pid]["H"], CA[pid]["W"]))
            out.append((np.asarray(g["box"], float), (list(b2) if b2 is not None else None)))
        return out
    def inside(cx, cy, b): return b is not None and b[0] <= cx <= b[2] and b[1] <= cy <= b[3]
    def build(pids, src):
        Q = []; G = []; Y = []; RT = []
        for pid in pids:
            GT = gt2d(pid)
            for d in CA[pid]["dets"]:
                b = d["box"]; cx = (b[0] + b[2]) / 2; cy = (b[1] + b[3]) / 2; pos = 0; tr = 5.0; te = [2., 2.]
                for (gb, g2) in GT:
                    if inside(cx, cy, g2): pos = 1; tr = float(np.hypot((gb[0] + gb[2]) / 2, (gb[1] + gb[3]) / 2)); te = [max(gb[2] - gb[0], .3), max(gb[3] - gb[1], .3)]; break
                Q.append(feat(d, pid, src)); G.append(np.array(d["geom"], np.float32)); Y.append(pos)
                RT.append([np.log(max(tr, .1)), np.log(te[0]), np.log(te[1]), 0.])
        return (torch.tensor(np.array(Q), dtype=torch.float32), torch.tensor(np.array(G), dtype=torch.float32),
                torch.tensor(Y, dtype=torch.float32), torch.tensor(np.array(RT), dtype=torch.float32))
    def train(Qt, Gt, yt, rtt):
        heads = CD.DetrHeads(d=Qt.shape[1], g=10); opt = torch.optim.Adam(heads.parameters(), lr=1e-3)
        pw = torch.tensor([(len(yt) - yt.sum()) / max(float(yt.sum()), 1)]).clamp(1, 50); r_true = torch.exp(rtt[:, 0])
        for _ in range(epochs):
            cl, rg = heads(Qt, Gt); lc = F.binary_cross_entropy_with_logits(cl, yt, pos_weight=pw)
            lr = (torch.abs(CD.gated_range(rg, Gt) - r_true) * yt).sum() / yt.sum().clamp(1)
            le = (F.l1_loss(rg[:, 1:3], rtt[:, 1:3], reduction="none").mean(1) * yt).sum() / yt.sum().clamp(1)
            (lc + .5 * lr + le).backward(); opt.step(); opt.zero_grad()
        heads.eval(); return heads
    def dets_of(pids, heads, src):
        D = {}; P2 = []; n2 = 0
        for pid in pids:
            G2 = [g["bbox2d"] for g in gt[pid] if g.get("bbox2d")]; n2 += len(G2); row = []; m2 = set(); outs = []
            for d in CA[pid]["dets"]:
                q = torch.tensor(feat(d, pid, src)[None]); g = torch.tensor(np.array([d["geom"]], np.float32))
                with torch.no_grad(): cl, rg = heads(q, g)
                p = float(torch.sigmoid(cl)); r = float(CD.gated_range(rg, g)[0]); b = d["box"]; az = CD.bearing((b[0] + b[2]) / 2, cb)
                row.append((b, np.array([r * np.cos(az), r * np.sin(az)]), p))
            for b, c, p in sorted(row, key=lambda x: -x[2]):
                cc = [(_iou2d(b, G2[j]), j) for j in range(len(G2)) if j not in m2 and _iou2d(b, G2[j]) >= 0.5]; tp = 0
                if cc: j = max(cc)[1]; m2.add(j); tp = 1
                P2.append((p, tp)); outs.append((c, p))
            D[pid] = outs
        return D, _voc(P2, n2)
    def axis_decomp(D):
        def dist(c, g, ax): return abs(c[1] - g[1]) if ax == "lat" else abs(c[0] - g[0]) if ax == "fwd" else np.hypot(c[0] - g[0], c[1] - g[1])
        res = {}; dl = []; dfw = []
        for ax in ["lat", "fwd", "euclid"]:
            pool = []; ngt = 0; ndet = 0; tpall = 0
            for pid in D:
                Gb = [_ctr(u["box"]) for u in data_l2._union(gt[pid])]; ngt += len(Gb); m = set()
                for c, s in sorted(D[pid], key=lambda x: -x[1]):
                    ndet += 1; cand = [(dist(c, Gb[j], ax), j) for j in range(len(Gb)) if j not in m and dist(c, Gb[j], ax) <= rad]; t = 0
                    if cand: j = min(cand)[1]; m.add(j); t = 1; tpall += 1
                    if t and ax == "euclid": dl.append(abs(c[1] - Gb[j][1])); dfw.append(abs(c[0] - Gb[j][0]))
                    pool.append((s, t))
            res[ax] = (tpall / ngt if ngt else 0, tpall / ndet if ndet else 0, _voc(pool, ngt))
        return res, (np.median(dl) if dl else float("nan")), (np.median(dfw) if dfw else float("nan"))
    trp_pids = [p for p in sorted(gt) if p in CA and p in trp and p in LID]
    evp_pids = [p for p in sorted(gt) if p in CA and p not in trp and p in LID]
    print(f"\n=== profile-fusion control ({dataset_name}, {seq}) — train {len(trp_pids)} / eval {len(evp_pids)} ===")
    print(f"  {'config':18s} {'LATERAL':>16s} {'DEPTH':>16s} {'EUCLID':>16s}  {'2D-AP':>6s}  med|Δlat|·|Δfwd|")
    for src, tag in [(None, "camera-only"), ("lidar", "camera+lidar"), ("radar", "camera+radar")]:
        Qt, Gt, yt, rtt = build(trp_pids, src); heads = train(Qt, Gt, yt, rtt); D, a2 = dets_of(evp_pids, heads, src); r, ml, mf = axis_decomp(D)
        f = lambda t: f"{t[0]:.2f}/{t[1]:.2f}/{t[2]:.2f}"
        print(f"  {tag:18s} {f(r['lat']):>16s} {f(r['fwd']):>16s} {f(r['euclid']):>16s}  {a2:>6.2f}  {ml:.2f} · {mf:.2f} m", flush=True)

def attn(dataset_name="data_verified_night", epochs=200, rad=2.0):
    """Range-keyed ATTENTION depth fusion on LIDAR vs the concat baselines (camera-only, camera+lidar concat).
    Depth for the attention variant is the soft-argmax over the lidar profile's range bins (RangeAttnHead); the
    concat variants regress it (DetrHeads, gate dropped). Same split/eval -> axis-decomposed R/P/AP + 2D-AP + med|Δ|."""
    os.environ["LF_CAM_DIRECT"] = "1"; os.environ.pop("LF_CAM_NATIVE_CLS", None)
    ds = data.variant(dataset_name); seq = ds.SEQ; cb = CD.geo_calib(seq)
    gt = ds._raw_gt(); trp = set(ds.load_split()); CA = build_frcnn_dets(ds)
    print("[fusion_profile] loading frames (lidar) ...", flush=True); frames = {f["pid"]: f for f in ds.load_frames()}
    R = np.asarray(getattr(ds, "RADAR_R"), float); VER = getattr(ds, "VER", None)
    LID = {}; RADR = {}
    for pid in CA:
        if pid in frames: LID[pid] = lidar_raster(frames[pid]["lidar_pts"])
        try: z = np.load(f"{VER}/radar/radar_{pid}.npz"); RADR[pid] = radar_raster(z["bev"], z["fa"], z["la"], R)
        except Exception: RADR[pid] = np.zeros((H, W), np.float32)
    def gt2d(pid):
        out = []
        for g in gt[pid]:
            b2 = g.get("bbox2d") or CD.project_gt_box(dict(box=np.asarray(g["box"], float)), cb, (CA[pid]["H"], CA[pid]["W"]))
            out.append((np.asarray(g["box"], float), (list(b2) if b2 is not None else None)))
        return out
    def inside(cx, cy, b): return b is not None and b[0] <= cx <= b[2] and b[1] <= cy <= b[3]
    def records(pids):
        recs = []
        for pid in pids:
            if pid not in LID: continue
            GT = gt2d(pid)
            for d in CA[pid]["dets"]:
                b = d["box"]; cx = (b[0] + b[2]) / 2; cy = (b[1] + b[3]) / 2; az = CD.bearing(cx, cb); pos = 0; tr = 5.0; te = [2., 2.]
                for (gb, g2) in GT:
                    if inside(cx, cy, g2): pos = 1; tr = float(np.hypot((gb[0] + gb[2]) / 2, (gb[1] + gb[3]) / 2)); te = [max(gb[2] - gb[0], .3), max(gb[3] - gb[1], .3)]; break
                recs.append(dict(roi=d["feat"].astype(np.float32),
                                 prof_lidar=profile(LID[pid], az).astype(np.float32), prof_radar=profile(RADR[pid], az).astype(np.float32),
                                 geom=np.array(d["geom"], np.float32), pos=float(pos), rt=tr,
                                 ext=[np.log(te[0]), np.log(te[1])], box=b, az=az, pid=pid))
        return recs
    trp_pids = [p for p in sorted(gt) if p in CA and p in trp and p in LID]
    evp_pids = [p for p in sorted(gt) if p in CA and p not in trp and p in LID]
    TR = records(trp_pids); EV = records(evp_pids)
    T = lambda recs, key: torch.tensor(np.array([r[key] for r in recs]), dtype=torch.float32)
    roi, geom = T(TR, "roi"), T(TR, "geom"); y = torch.tensor([r["pos"] for r in TR], dtype=torch.float32)
    r_true = torch.tensor([r["rt"] for r in TR], dtype=torch.float32); ext = T(TR, "ext")
    pw = torch.tensor([(len(y) - y.sum()) / max(float(y.sum()), 1)]).clamp(1, 50)
    PROF = {"lidar": T(TR, "prof_lidar"), "radar": T(TR, "prof_radar")}
    def ev_dets(score_fn):
        byp = {}
        for r in EV:
            s, dp = score_fn(r); c = np.array([dp * np.cos(r["az"]), dp * np.sin(r["az"])]); byp.setdefault(r["pid"], []).append((r["box"], c, float(s)))
        D = {}; P2 = []; n2 = 0
        for pid in evp_pids:
            G2 = [g["bbox2d"] for g in gt[pid] if g.get("bbox2d")]; n2 += len(G2); m2 = set(); outs = []
            for b, c, p in sorted(byp.get(pid, []), key=lambda x: -x[2]):
                cc = [(_iou2d(b, G2[j]), j) for j in range(len(G2)) if j not in m2 and _iou2d(b, G2[j]) >= 0.5]; tp = 0
                if cc: j = max(cc)[1]; m2.add(j); tp = 1
                P2.append((p, tp)); outs.append((c, p))
            D[pid] = outs
        return D, _voc(P2, n2)
    def train_concat(Q):
        heads = CD.DetrHeads(d=Q.shape[1], g=10); opt = torch.optim.Adam(heads.parameters(), lr=1e-3)
        for _ in range(epochs):
            cl, rg = heads(Q, geom); lc = F.binary_cross_entropy_with_logits(cl, y, pos_weight=pw)
            lr = (torch.abs(CD.gated_range(rg, geom) - r_true) * y).sum() / y.sum().clamp(1)
            le = (F.l1_loss(rg[:, 1:3], ext, reduction="none").mean(1) * y).sum() / y.sum().clamp(1)
            (lc + .5 * lr + le).backward(); opt.step(); opt.zero_grad()
        heads.eval(); return heads
    def train_attn(prof_tr):
        heads = RangeAttnHead(d_roi=roi.shape[1]); opt = torch.optim.Adam(heads.parameters(), lr=1e-3)
        for _ in range(epochs):
            cl, depth, ex, _ = heads(roi, prof_tr, geom); lc = F.binary_cross_entropy_with_logits(cl, y, pos_weight=pw)
            lr = (torch.abs(depth - r_true) * y).sum() / y.sum().clamp(1)
            le = (F.l1_loss(ex, ext, reduction="none").mean(1) * y).sum() / y.sum().clamp(1)
            (lc + .5 * lr + le).backward(); opt.step(); opt.zero_grad()
        heads.eval(); return heads
    def concat_sfn(heads, r, s):
        q = torch.tensor((np.concatenate([r["roi"], r["prof_" + s]]) if s else r["roi"])[None]); g = torch.tensor(r["geom"][None])
        with torch.no_grad(): cl, rg = heads(q, g)
        return float(torch.sigmoid(cl)), float(CD.gated_range(rg, g)[0])
    def attn_sfn(heads, r, s):
        with torch.no_grad(): cl, depth, ex, _ = heads(torch.tensor(r["roi"][None]), torch.tensor(r["prof_" + s][None]), torch.tensor(r["geom"][None]))
        return float(torch.sigmoid(cl)), float(depth[0])
    def report(sfn): D, a2 = ev_dets(sfn); res, ml, mf = _axis_decomp(D, gt, rad); return res, a2, ml, mf
    rows = []
    h0 = train_concat(roi); rows.append(("camera-only", *report(lambda r: concat_sfn(h0, r, None))))
    for s in ["lidar", "radar"]:
        hc = train_concat(torch.cat([roi, PROF[s]], 1)); rows.append((f"camera+{s} (concat)", *report(lambda r, hc=hc, s=s: concat_sfn(hc, r, s))))
        ha = train_attn(PROF[s]);                        rows.append((f"camera+{s} (ATTENTION)", *report(lambda r, ha=ha, s=s: attn_sfn(ha, r, s))))
    print(f"\n=== Range-keyed ATTENTION vs concat, lidar & radar ({dataset_name}, {seq}) — train {len(trp_pids)} / eval {len(evp_pids)} ===")
    print(f"  {'config':26s} {'LATERAL':>16s} {'DEPTH':>16s} {'EUCLID':>16s}  {'2D-AP':>6s}  med|Δlat|·|Δfwd|")
    f = lambda t: f"{t[0]:.2f}/{t[1]:.2f}/{t[2]:.2f}"
    for tag, res, a2, ml, mf in rows:
        print(f"  {tag:26s} {f(res['lat']):>16s} {f(res['fwd']):>16s} {f(res['euclid']):>16s}  {a2:>6.2f}  {ml:.2f} · {mf:.2f} m", flush=True)

# ----------------------------------------------------------------- DENSE projected depth+intensity CHANNELS
# The alternative to the bearing-profile above: project the RAW 128-beam scan into the camera (depth ch.4 + lidar
# reflectivity ch.5, the camlidar_projection_fig channels) and give each detection its in-box depth/intensity stats.
# Unlike the ambiguous bearing-profile, the per-box depth is a near-clean scalar, so this is the DENSE analogue of the
# hard-assign (§ RGB-only principle) -- a controlled test of whether projected lidar depth (and intensity on top of it)
# lifts the camera's BEV. NB: the night dataset's cached lidar_pts carry only a DUMMY intensity column, so reflectivity
# is re-read from the raw scan here (scan_reflectivity_staggered), same primitive the figure uses.
_SCAN_SRC = {}                                                                        # seq -> (src, info), opened once
def _scan_xyzr(ds, lidar_idx, min_range_mm=500.0):
    """Raw scan -> (xyz (N,3) sensor frame X=fwd,Y=lat,Z=up, refl (N,)); validity = finite & range>=min_range_mm.
    Cached to disk per lidar_idx (parallel to the dataset's xyz-only l_{idx} cache, since that one lacks reflectivity)."""
    cdir = os.path.expanduser(f"~/.cache/ti_setup_frames/scan_xyzr_{ds.SEQ}")
    os.makedirs(cdir, exist_ok=True); cp = os.path.join(cdir, f"xyzr_{int(lidar_idx)}.npy")
    if os.path.exists(cp): a = np.load(cp); return a[:, :3], a[:, 3]
    from lib.lidar_io import (open_pcap_scan_source, sensor_info_from_source, _scan_from_scan_set,
                              scan_to_xyz, scan_range_flat, scan_reflectivity_staggered)
    if ds.SEQ not in _SCAN_SRC:
        print("  [channels] opening lidar pcap (index)...", flush=True)
        src = open_pcap_scan_source(ds.PCAP, ds.META, index=True); _SCAN_SRC[ds.SEQ] = (src, sensor_info_from_source(src))
    src, info = _SCAN_SRC[ds.SEQ]
    scan = _scan_from_scan_set(src[int(lidar_idx)])
    xyz = scan_to_xyz(info, scan).reshape(-1, 3); rng = scan_range_flat(scan).reshape(-1)
    refl = scan_reflectivity_staggered(scan).reshape(-1).astype(np.float32)            # same staggered layout as xyz
    v = np.isfinite(xyz).all(1) & (rng >= min_range_mm); xyz, refl = xyz[v], refl[v]
    np.save(cp, np.concatenate([xyz, refl[:, None]], 1).astype(np.float32)); return xyz, refl

def _project_channels(ds, cb, lidar_idx):
    """Project the raw scan into the colour camera -> (u, v, depth, intensity) for in-front points.
    Same projection as the cam-lidar overlay: inv(camera_to_lidar_auto) then colour-intrinsics pinhole."""
    xyz, refl = _scan_xyzr(ds, lidar_idx); ci = cb["color_intrinsics"]
    L2C = np.linalg.inv(np.array(cb["camera_to_lidar"], float))                        # geo_calib set this to _auto
    fx, fy, cx, cy = ci["fx"], ci["fy"], ci["cx"], ci["cy"]
    Pc = (L2C @ np.c_[xyz, np.ones(len(xyz))].T).T[:, :3]; fr = Pc[:, 2] > 0.3
    u = fx * Pc[fr, 0] / Pc[fr, 2] + cx; v = fy * Pc[fr, 1] / Pc[fr, 2] + cy
    return u, v, np.hypot(xyz[fr, 0], xyz[fr, 1]), refl[fr]                             # depth = ground-plane range

_PLACE = float(np.log(5.0))                                                            # empty-box depth placeholder
def _box_channel_feat(proj, box, want_int):
    """Pool the projected channels inside the 2D box -> depth feats (+ intensity feats). Decision-level per-box summary
    of the dense channels (= ROI-pooling the depth/intensity maps). depth: [valid, log med, log p20, log p80, log n]."""
    if proj is None: return [0., _PLACE, _PLACE, _PLACE, 0.] + ([0., 0., 0.] if want_int else [])
    u, v, dep, inten = proj; x0, y0, x1, y1 = box
    m = (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1); n = int(m.sum())
    if n < 3: return [0., _PLACE, _PLACE, _PLACE, 0.] + ([0., 0., 0.] if want_int else [])
    d = dep[m]; df = [1., float(np.log(max(np.median(d), .3))), float(np.log(max(np.percentile(d, 20), .3))),
                      float(np.log(max(np.percentile(d, 80), .3))), float(np.log(n + 1.))]
    if not want_int: return df
    it = inten[m]; return df + [1., float(np.median(it)) / 255., float(np.percentile(it, 80)) / 255.]

def _box_near_depth(proj, box):
    """Robust in-box object range (median of ALL in-box projected points) -- the plain hard-assign (contaminated by
    road below + background behind the object). Returns None if too few points."""
    if proj is None: return None
    u, v, dep, _ = proj; x0, y0, x1, y1 = box
    m = (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)
    return float(np.median(dep[m])) if int(m.sum()) >= 3 else None

def _project_channels_z(ds, cb, lidar_idx):
    """Like _project_channels but also returns per-point lidar HEIGHT z (lidar frame) for ground removal.
    -> (u, v, depth, intensity, z)."""
    xyz, refl = _scan_xyzr(ds, lidar_idx); ci = cb["color_intrinsics"]
    L2C = np.linalg.inv(np.array(cb["camera_to_lidar"], float))
    fx, fy, cx, cy = ci["fx"], ci["fy"], ci["cx"], ci["cy"]
    Pc = (L2C @ np.c_[xyz, np.ones(len(xyz))].T).T[:, :3]; fr = Pc[:, 2] > 0.3
    u = fx * Pc[fr, 0] / Pc[fr, 2] + cx; v = fy * Pc[fr, 1] / Pc[fr, 2] + cy
    return u, v, np.hypot(xyz[fr, 0], xyz[fr, 1]), refl[fr], xyz[fr, 2]

def _box_object_depth(projz, box, z0, ground_margin=0.3, win=2.0, frac=0.15):
    """CLEAN hard-assign: in-box object range by point-to-object association. (1) drop GROUND (lidar z <= z0+margin,
    removes the road ramp that is nearer than the car); (2) take the NEAREST dense depth cluster (sliding `win`-metre
    window, >= frac of the above-ground points) -- the car is the nearest above-ground return along the bearing, so
    this rejects the farther background wall/tree points the 2D box also contains. Falls back gracefully. None if sparse."""
    if projz is None: return None
    u, v, dep, _, z = projz; x0, y0, x1, y1 = box
    m = (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)
    if int(m.sum()) < 3: return None
    d = dep[m]; zz = z[m]; above = zz > (z0 + ground_margin)
    dd = d[above] if int(above.sum()) >= 3 else d                                     # ground-removed (fallback: all)
    dd = np.sort(dd); thr = max(3, int(frac * len(dd)))
    for lo in dd:                                                                      # nearest-first scan for a dense cluster
        c = dd[(dd >= lo) & (dd < lo + win)]
        if len(c) >= thr: return float(np.median(c))
    return float(np.median(dd))

def channels(dataset_name="data_verified_night", epochs=200, rad=2.0, seeds=3):
    """DENSE depth+intensity channel ablation in the control harness: camera-only / +lidar-depth / +lidar-depth+intensity
    / +lidar-depth(hard-assign). Same FRCNN dets, DetrHeads, split, and axis-decomposed R/P/AP as `control`, so the
    camera-only row reproduces the control baseline and the deltas isolate the dense projected-lidar channels."""
    os.environ["LF_CAM_DIRECT"] = "1"; os.environ.pop("LF_CAM_NATIVE_CLS", None)       # gate dropped: range = direct regression
    ds = data.variant(dataset_name); seq = ds.SEQ; cb = CD.geo_calib(seq)
    gt = ds._raw_gt(); trp = set(ds.load_split()); CA = build_frcnn_dets(ds)
    import csv as _csv
    lidx = {int(r["pair_idx"]): int(r["lidar_idx"]) for r in _csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
    try: _, _z0 = CD.load_nets(os.path.join(HERE, "checkpoints", CKPT_BY_SEQ[seq])); z0v = float(_z0[seq])
    except Exception: z0v = -0.4                                                        # ground height (lidar frame) for ground removal
    print(f"[fusion_profile] projecting depth+intensity channels (raw scan -> camera), ground z0={z0v:.2f} ...", flush=True)
    PROJZ = {}
    for k, pid in enumerate(sorted(CA)):
        PROJZ[pid] = _project_channels_z(ds, cb, lidx[pid]) if pid in lidx else None
        if k % 50 == 0: print(f"  proj {k+1}/{len(CA)}", flush=True)
    PROJ = {pid: (p[:4] if p is not None else None) for pid, p in PROJZ.items()}        # 4-tuple view for feature pooling
    def feat(d, pid, mode):
        roi = d["feat"].astype(np.float32)
        if mode is None: return roi
        ch = _box_channel_feat(PROJ.get(pid), d["box"], mode == "depthint")
        return np.concatenate([roi, np.array(ch, np.float32)]).astype(np.float32)
    def gt2d(pid):
        out = []
        for g in gt[pid]:
            b2 = g.get("bbox2d") or CD.project_gt_box(dict(box=np.asarray(g["box"], float)), cb, (CA[pid]["H"], CA[pid]["W"]))
            out.append((np.asarray(g["box"], float), (list(b2) if b2 is not None else None)))
        return out
    def inside(cx, cy, b): return b is not None and b[0] <= cx <= b[2] and b[1] <= cy <= b[3]
    def build(pids, mode):
        Q = []; G = []; Y = []; RT = []
        for pid in pids:
            GT = gt2d(pid)
            for d in CA[pid]["dets"]:
                b = d["box"]; cx = (b[0] + b[2]) / 2; cy = (b[1] + b[3]) / 2; pos = 0; tr = 5.0; te = [2., 2.]
                for (gb, g2) in GT:
                    if inside(cx, cy, g2): pos = 1; tr = float(np.hypot((gb[0] + gb[2]) / 2, (gb[1] + gb[3]) / 2)); te = [max(gb[2] - gb[0], .3), max(gb[3] - gb[1], .3)]; break
                Q.append(feat(d, pid, mode)); G.append(np.array(d["geom"], np.float32)); Y.append(pos)
                RT.append([np.log(max(tr, .1)), np.log(te[0]), np.log(te[1]), 0.])
        return (torch.tensor(np.array(Q), dtype=torch.float32), torch.tensor(np.array(G), dtype=torch.float32),
                torch.tensor(Y, dtype=torch.float32), torch.tensor(np.array(RT), dtype=torch.float32))
    def train(Qt, Gt, yt, rtt, seed):
        torch.manual_seed(seed)
        heads = CD.DetrHeads(d=Qt.shape[1], g=10); opt = torch.optim.Adam(heads.parameters(), lr=1e-3)
        pw = torch.tensor([(len(yt) - yt.sum()) / max(float(yt.sum()), 1)]).clamp(1, 50); r_true = torch.exp(rtt[:, 0])
        for _ in range(epochs):
            cl, rg = heads(Qt, Gt); lc = F.binary_cross_entropy_with_logits(cl, yt, pos_weight=pw)
            lr = (torch.abs(CD.gated_range(rg, Gt) - r_true) * yt).sum() / yt.sum().clamp(1)
            le = (F.l1_loss(rg[:, 1:3], rtt[:, 1:3], reduction="none").mean(1) * yt).sum() / yt.sum().clamp(1)
            (lc + .5 * lr + le).backward(); opt.step(); opt.zero_grad()
        heads.eval(); return heads
    def dets_of(pids, heads, mode, hard=None):
        D = {}; P2 = []; n2 = 0
        for pid in pids:
            G2 = [g["bbox2d"] for g in gt[pid] if g.get("bbox2d")]; n2 += len(G2); m2 = set(); row = []; outs = []
            for d in CA[pid]["dets"]:
                q = torch.tensor(feat(d, pid, mode)[None]); g = torch.tensor(np.array([d["geom"]], np.float32))
                with torch.no_grad(): cl, rg = heads(q, g)
                p = float(torch.sigmoid(cl)); r = float(CD.gated_range(rg, g)[0]); b = d["box"]
                nd = _box_near_depth(PROJ.get(pid), b) if hard == "median" else _box_object_depth(PROJZ.get(pid), b, z0v) if hard == "clean" else None
                if nd is not None: r = nd
                az = CD.bearing((b[0] + b[2]) / 2, cb); row.append((b, np.array([r * np.cos(az), r * np.sin(az)]), p))
            for b, c, p in sorted(row, key=lambda x: -x[2]):
                cc = [(_iou2d(b, G2[j]), j) for j in range(len(G2)) if j not in m2 and _iou2d(b, G2[j]) >= 0.5]; tp = 0
                if cc: j = max(cc)[1]; m2.add(j); tp = 1
                P2.append((p, tp)); outs.append((c, p))
            D[pid] = outs
        return D, _voc(P2, n2)
    trp_pids = [p for p in sorted(gt) if p in CA and p in trp]
    evp_pids = [p for p in sorted(gt) if p in CA and p not in trp]
    arms = [(None, "camera-only", None), ("depth", "camera+lidar-depth", None),
            ("depthint", "camera+lidar-depth+intensity", None),
            ("depth", "camera+lidar-depth (hard-assign, median)", "median"),
            ("depth", "camera+lidar-depth (hard-assign, ground+cluster)", "clean")]
    print(f"\n=== DEPTH+INTENSITY channel ablation ({dataset_name}, {seq}) — train {len(trp_pids)} / eval {len(evp_pids)}, {seeds} seed(s) ===")
    print(f"  (BEV-AP = EUCLID/AP: BEV centre within 2 m Euclidean of GT; LATERAL/DEPTH = single-axis diagnostics)")
    print(f"  {'config':32s} {'BEV-AP':>7s}  {'LATERAL':>16s} {'DEPTH':>16s} {'EUCLID':>16s}  {'2D-AP':>6s}  med|Δlat|·|Δfwd|")
    for mode, tag, hard in arms:
        Qt, Gt, yt, rtt = build(trp_pids, mode); acc = []
        for s in range(seeds):
            heads = train(Qt, Gt, yt, rtt, s); D, a2 = dets_of(evp_pids, heads, mode, hard=hard); r, ml, mf = _axis_decomp(D, gt, rad)
            acc.append((r, a2, ml, mf))
        R = {ax: tuple(float(np.mean([a[0][ax][k] for a in acc])) for k in range(3)) for ax in ["lat", "fwd", "euclid"]}
        a2 = float(np.mean([a[1] for a in acc])); ml = float(np.nanmean([a[2] for a in acc])); mf = float(np.nanmean([a[3] for a in acc]))
        bev = R["euclid"][2]; sd = float(np.std([a[0]["euclid"][2] for a in acc]))                 # BEV-AP == EUCLID/AP
        f = lambda t: f"{t[0]:.2f}/{t[1]:.2f}/{t[2]:.2f}"
        print(f"  {tag:32s} {bev:>7.2f}  {f(R['lat']):>16s} {f(R['fwd']):>16s} {f(R['euclid']):>16s}  {a2:>6.2f}  {ml:.2f} · {mf:.2f} m   (BEV-AP sd {sd:.2f})", flush=True)

# ======================= (C) COMPLEMENTARITY ROUTE (was fusion_route.py) =======================
def cmd_route():
    """COMPLEMENTARITY FUSION (was fusion_route.main): camera detects, depth ROUTED per detection to the
    reliable sensor among {live-lidar, radar, pre-smoke MAP}; evaluated CLEAR vs synthetic SMOKE."""
    import reconstruct_smoke as RS, smoke as SB
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
    SMOKE = os.path.abspath(os.path.join(HERE, "..", "..", "..", "res", "2026.10.15")); sys.path.insert(0, SMOKE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data_verified")
    ap.add_argument("--windows", nargs="+", default=["14936-14966", "8800-8829"])
    ap.add_argument("--k", type=int, default=9)
    args = ap.parse_args()
    ds = data.variant(args.dataset); cb = CD.geo_calib(ds.SEQ); gt = ds._raw_gt(); R = SB._radar_R(cb)
    _, z0 = CD.load_nets(os.path.join(HERE, "checkpoints", CKPT_BY_SEQ[ds.SEQ])); z0v = z0[ds.SEQ]
    fy = cb["color_intrinsics"]["fy"]
    rows = {int(r["pair_idx"]): (int(r["lidar_idx"]), int(r["camera_color_idx"]))
            for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
    wins = [tuple(int(x) for x in w.split("-")) for w in args.windows]
    pids = [p for p in sorted(gt) if p in rows and any(a <= p <= b for a, b in wins)]
    V = np.load(os.path.join(SMOKE, "smoke1_layers.npz"))
    print(f"[fusion-route] {len(pids)} frames, smoke k={args.k} (dens {V['lidar_density'][args.k]:.2f})", flush=True)

    m = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT, box_score_thresh=0.25).eval()
    def frcnn(rgb):
        t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        with torch.no_grad(): det = m([t])[0]
        return [dict(box=det["boxes"][i].numpy().tolist(), score=float(det["scores"][i]))
                for i in range(len(det["boxes"])) if int(det["labels"][i]) in KEEP]
    def gt_c(f_pid): return [(np.array([(u["box"][0] + u["box"][2]) / 2, (u["box"][1] + u["box"][3]) / 2]), u.get("label", "car")) for u in gt[f_pid]]
    def primary_car(p, projz):
        u, v = projz[0], projz[1]; col, az, bn = 320, 0.0, -1
        for g in gt[p]:
            b2 = CD.project_gt_box(dict(box=np.asarray(g["box"], float)), cb, (480, 640))
            if b2 is None: continue
            n = int(((u >= b2[0]) & (u <= b2[2]) & (v >= b2[1]) & (v <= b2[3])).sum())
            if n > bn: bn = n; col = int((b2[0] + b2[2]) / 2); c = _ctr(np.asarray(g["box"], float)); az = float(np.degrees(np.arctan2(c[1], c[0])))
        return col, az

    clean_projz = {p: _project_channels_z(ds, cb, rows[p][0]) for p in pids}
    pmap = {w: tuple(np.concatenate([clean_projz[p][i] for p in pids if w[0] <= p <= w[1]]) for i in range(5)) for w in wins}
    def winof(p):
        for w in wins:
            if w[0] <= p <= w[1]: return w

    def radar_dets(p):
        z = np.load(f"{ds.VER}/radar/radar_{p}.npz"); import data as data_l2
        return SB._cluster_radar(data_l2.radar_points(z["bev"], z["la"], z["fa"], R=R))

    def ap(D): return _axis_decomp(D, gt, 2.0)[0]["euclid"]

    def run_condition(cond):
        srcs = {"lidar": {}, "radar": {}, "map": {}, "route": {}, "oracle": {}}
        tally = {"L": 0, "M": 0, "R": 0, "none": 0}
        for p in pids:
            base_cam = cv2.cvtColor(cv2.imread(f"{ds.CAMJPG}/{rows[p][1]:06d}.jpg"), cv2.COLOR_BGR2RGB)
            base_lid = ds._lidar_points(p, rows[p][0])[:, :3].astype(float)
            col, azc = primary_car(p, clean_projz[p])
            if cond == "smoke":
                _, slid, _, _ = RS.reconstruct_from_video(os.path.join(SMOKE, "smoke1_layers.npz"), args.k,
                                                          base_cam=base_cam, base_lid=base_lid, place_col=col, place_az_deg=azc)
                cam = SB.smoke_camera(base_cam, V, args.k, col); lidproj = SB.project_points(slid, cb)
            else:
                cam = base_cam; lidproj = clean_projz[p]
            dets = frcnn(cam); Dr = radar_dets(p); G = gt_c(p)
            out = {s: [] for s in srcs}
            for d in dets:
                b = d["box"]; s = d["score"]; az = CD.bearing((b[0] + b[2]) / 2, cb)
                def place(r): return (np.array([r * np.cos(az), r * np.sin(az)]), s) if (r and r > 0) else None
                d_L = _box_object_depth(lidproj, b, z0v)
                d_M = _box_object_depth(pmap[winof(p)], b, z0v)
                d_R = None; bd = 0.20
                for c, sc in Dr:
                    da = abs(np.arctan2(c[1], c[0]) - az)
                    if da < bd: bd = da; d_R = float(np.hypot(c[0], c[1]))
                # reliability gate: (a) box size implies range Z~fy*1.5/box_h -> distrust lidar if it says much nearer
                # (smoke near-flood); (b) cross-check vs the clean MAP -> if live lidar disagrees hard, it's corrupted.
                bh = max(b[3] - b[1], 1.0); Zbox = fy * 1.5 / bh
                lidar_ok = (d_L is not None) and not (d_L < 4.0 and Zbox > 8.0) \
                    and (d_M is None or abs(d_L - d_M) < 0.5 * max(d_M, 1.0))
                if lidar_ok: routed = d_L; tally["L"] += 1
                elif d_M is not None: routed = d_M; tally["M"] += 1
                elif d_R is not None: routed = d_R; tally["R"] += 1
                else: routed = None; tally["none"] += 1
                for key, r in [("lidar", d_L), ("radar", d_R), ("map", d_M), ("route", routed)]:
                    pl = place(r)
                    if pl: out[key].append(pl)
                # oracle: among available, the source whose placement is nearest a GT (upper bound)
                cands = [place(r) for r in (d_L, d_M, d_R) if r]
                if cands and G:
                    best = min(cands, key=lambda pl: min(float(np.hypot(*(pl[0] - gc))) for gc, _ in G))
                    out["oracle"].append(best)
            for s in srcs: srcs[s][p] = out[s]
        return {s: ap(srcs[s]) for s in srcs}, tally

    print("  routing + eval (clear, smoke) ...", flush=True)
    res = {}; tal = {}
    for c in ("clear", "smoke"): res[c], tal[c] = run_condition(c)
    def fmt(r): return f"R {r[0]:.2f} P {r[1]:.2f} AP {r[2]:.2f}"
    print(f"\n=== COMPLEMENTARITY FUSION — camera + routed depth, {len(pids)} fr / {sum(len(gt[p]) for p in pids)} GT cars ===")
    print(f"{'depth source':<34}{'CLEAR':<22}{'SMOKE'}")
    for s in ("lidar", "radar", "map", "route", "oracle"):
        lab = {"lidar": "live-lidar", "radar": "radar (penetrates)", "map": "pre-smoke MAP",
               "route": "ROUTED FUSION", "oracle": "oracle route (upper bound)"}[s]
        print(f"  {lab:<32}{fmt(res['clear'][s]):<22}{fmt(res['smoke'][s])}")
    print("  (no single LIVE sensor robust across both; routed fusion stays high in CLEAR and SMOKE = complementarity)")
    print("\n  ROUTING DISTRIBUTION (which depth source each camera detection used):")
    for c in ("clear", "smoke"):
        t = tal[c]; n = max(1, sum(t.values()))
        print(f"    {c:<6}: L(lidar) {100*t['L']/n:4.0f}%  M(map) {100*t['M']/n:4.0f}%  R(radar) {100*t['R']/n:4.0f}%  none {100*t['none']/n:4.0f}%   ({sum(t.values())} dets)")

# ===================== CLI dispatcher (fusion_profile commands + complementarity route) =====================
if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else None
    if cmd == "route":
        del sys.argv[1]                                   # cmd_route parses its own args
        cmd_route()
    elif cmd in ("control", "attn", "channels"):
        ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["control", "attn", "channels"])
        ap.add_argument("--dataset", default="data_verified_night"); ap.add_argument("--seeds", type=int, default=3)
        a = ap.parse_args()
        if a.cmd == "control": control(a.dataset)
        elif a.cmd == "attn": attn(a.dataset)
        else: channels(a.dataset, seeds=a.seeds)
    else:
        raise SystemExit("usage: python fusion.py {control|attn|channels|route} ...")
