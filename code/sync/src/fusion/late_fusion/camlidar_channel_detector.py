"""DENSE early-fusion detector: stack the projected lidar DEPTH (ch.4) and INTENSITY (ch.5) onto the RGB image
(exactly the channels in camlidar_projection_fig) and feed the 4/5-channel image to an image detector.

This is the EARLY-FUSION counterpart to fusion_profile.py's per-box pooling: instead of summarising depth inside each
box, the depth/intensity enter at the detector's STEM so every conv feature is depth-aware. On ~200 night frames a
from-scratch detector is hopeless, so the detector is a COCO-pretrained Faster R-CNN with its conv1 channel-INFLATED
(3->5, RGB weights preserved, extra channels zero-init so epoch-0 == the RGB detector); training touches only the
inflated stem + the small detection heads, everything else frozen.

Channels (per colour pixel, 480x640):
  ch.4 DEPTH     = nearest-surface projected lidar range / DMAX, densified by nearest-valid fill, clip [0,1]
  ch.5 INTENSITY = lidar reflectivity of that return / 255,       densified likewise,              clip [0,1]
Built from the cached raw-scan projection (scan_xyzr_<seq>), so no pcap re-read.

CLI:
  python camlidar_channel_detector.py viz   [pid]            # render the 5-channel input (eval_artifacts/dense_channels_fig.png)
  python camlidar_channel_detector.py cache                 # precompute+cache all dense channels
  python camlidar_channel_detector.py train [--channels 5|4|3] [--seeds N] [--epochs N]
"""
import os, sys, json, csv, argparse, data, pickle
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fusion as FP, camera_detector as CD
from scipy.ndimage import distance_transform_edt
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

DMAX = 50.0                                                            # depth-channel normalisation ceiling (m)
H, W = 480, 640                                                        # colour-stream size (05.11)

def _dcache(seq): return os.path.expanduser(f"~/.cache/ti_setup_frames/dense_ch_{seq}")
def _device():
    # MPS crashes (SIGBUS) on torchvision detection (NMS fallback) under torch 2.0.1 -> CPU by default; LF_DET_DEVICE=mps to override.
    want = os.environ.get("LF_DET_DEVICE", "cpu")
    return torch.device("mps" if want == "mps" and torch.backends.mps.is_available() else "cpu")

# ----------------------------------------------------------------- dense channel construction
def dense_channels(ds, cb, lidar_idx):
    """-> (depth (H,W) float32 in [0,1], intens (H,W) in [0,1], valid (H,W) bool).
    Nearest-surface scatter of the projected raw scan, then nearest-valid densify (distance transform). Cached."""
    cp = os.path.join(_dcache(ds.SEQ), f"d_{int(lidar_idx)}.npz")
    if os.path.exists(cp):
        z = np.load(cp); return z["depth"], z["intens"], z["valid"]
    u, v, dep, inten = FP._project_channels(ds, cb, lidar_idx)         # cached raw-scan projection
    m = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (dep > 0)
    ui = u[m].astype(int); vi = v[m].astype(int); d = dep[m]; it = inten[m]
    depth = np.full((H, W), np.inf, np.float32); intens = np.zeros((H, W), np.float32)
    order = np.argsort(-d)                                             # far-first -> nearer surface wins per pixel
    depth[vi[order], ui[order]] = d[order]; intens[vi[order], ui[order]] = it[order]
    valid = np.isfinite(depth)
    if valid.any():
        idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)   # nearest valid pixel
        depth = depth[tuple(idx)]; intens = intens[tuple(idx)]
    else:
        depth = np.zeros((H, W), np.float32)
    depth = np.clip(depth / DMAX, 0, 1).astype(np.float32); intens = np.clip(intens / 255.0, 0, 1).astype(np.float32)
    os.makedirs(_dcache(ds.SEQ), exist_ok=True); np.savez(cp, depth=depth, intens=intens, valid=valid)
    return depth, intens, valid

def _lidx_map(ds):
    return {int(r["pair_idx"]): int(r["lidar_idx"])
            for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}

def build_all_dense(dataset_name="data_verified_night"):
    ds = data.variant(dataset_name); cb = CD.geo_calib(ds.SEQ); lidx = _lidx_map(ds); gt = ds._raw_gt()
    pids = sorted(gt)
    for k, pid in enumerate(pids):
        if pid in lidx: dense_channels(ds, cb, lidx[pid])
        if k % 25 == 0: print(f"  dense {k+1}/{len(pids)}", flush=True)
    print(f"[dense] cached {len(pids)} frames -> {_dcache(ds.SEQ)}", flush=True)

# ----------------------------------------------------------------- visualize the 5-channel input
def viz(pid=16915, dataset_name="data_verified_night"):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ds = data.variant(dataset_name); cb = CD.geo_calib(ds.SEQ); lidx = _lidx_map(ds)
    depth, intens, valid = dense_channels(ds, cb, lidx[pid])
    rows = {int(r["pair_idx"]): r for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
    ci = int(rows[pid]["camera_color_idx"]); img = cv2.cvtColor(cv2.imread(f"{ds.CAMJPG}/{ci:06d}.jpg"), cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(2, 2, figsize=(15, 10)); ax = ax.ravel()
    ax[0].imshow(img); ax[0].set_title(f"(a) RGB (ch.1-3)  pid {pid}")
    d1 = ax[1].imshow(depth * DMAX, cmap="jet", vmin=0, vmax=DMAX); ax[1].set_title(f"(b) DEPTH ch.4 (dense, {int(valid.sum())} measured px)")
    plt.colorbar(d1, ax=ax[1], fraction=0.03, label="depth (m)")
    i1 = ax[2].imshow(intens * 255, cmap="viridis"); ax[2].set_title("(c) INTENSITY ch.5 (dense reflectivity)")
    plt.colorbar(i1, ax=ax[2], fraction=0.03, label="reflectivity")
    fused = img.astype(np.float32) / 255.0; fused[..., 2] = np.clip(fused[..., 2] * 0.4 + depth * 0.6, 0, 1)   # depth into B for a glance
    ax[3].imshow(fused); ax[3].set_title("(d) 5-ch tensor (RGB + depth-tinted) → detector")
    for a in ax: a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"Dense RGB+depth+intensity early-fusion input ({ds.SEQ}, pid {pid}) — fed as a 5-channel image to the detector", fontsize=13)
    out = os.path.join(HERE, "eval_artifacts", "dense_channels_fig.png")
    plt.tight_layout(rect=[0, 0, 1, 0.97]); plt.savefig(out, dpi=120); plt.close(fig)
    print(f"saved {out}", flush=True)

# ----------------------------------------------------------------- channel-inflated Faster R-CNN
BATCH = 8
def build_model(n_ch):
    """COCO Faster R-CNN v2, conv1 inflated 3->n_ch (RGB weights kept, extras ZERO so epoch-0 == RGB), 1-class
    ('object') box predictor. ResNet body frozen except conv1; FPN/RPN/ROI-head trainable (data-appropriate small FT)."""
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    m = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
    inf = m.roi_heads.box_predictor.cls_score.in_features
    m.roi_heads.box_predictor = FastRCNNPredictor(inf, 2)                              # background + object
    if n_ch > 3:
        old = m.backbone.body.conv1; new = nn.Conv2d(n_ch, 64, 7, 2, 3, bias=False)
        with torch.no_grad(): new.weight[:, :3] = old.weight; new.weight[:, 3:] = 0.0  # extras zero -> depth enters only as learned
        m.backbone.body.conv1 = new
        m.transform.image_mean = [0.485, 0.456, 0.406] + [0.0] * (n_ch - 3)            # extra channels already in [0,1]
        m.transform.image_std = [0.229, 0.224, 0.225] + [1.0] * (n_ch - 3)
    m.transform.min_size = (480,); m.transform.max_size = 640                          # keep native res (fast)
    for name, p in m.backbone.body.named_parameters():                                # freeze ResNet body except conv1
        p.requires_grad = name.startswith("conv1")
    return m

# depth-channel source: "lidar" (real projected scan, default) or "unet" (the scene-trained camera-only estimator
# from depth_estimation.py -- same train split, leakage-clean). Lets the SAME 4-ch detector compare measured vs
# estimated depth as its 4th channel.
_DSRC = {"mode": "lidar", "net": None, "cache": {}}
def set_depth_source(mode, ds=None):
    _DSRC["mode"] = mode; _DSRC["cache"] = {}; _DSRC["net"] = None
    if mode == "unet":
        import depth_estimation as DE
        net = DE.DepthUNet(); net.load_state_dict(torch.load(os.path.join(HERE, "checkpoints", f"depth_unet_{ds.SEQ}.pt"), map_location="cpu")); net.eval()
        _DSRC["net"] = net

def _unet_depth(ds, ci):
    """Camera-only estimated depth map (H,W) in [0,1] (same /DMAX normalisation as the lidar channel)."""
    if ci in _DSRC["cache"]: return _DSRC["cache"][ci]
    import depth_estimation as DE
    rgb = cv2.cvtColor(cv2.imread(f"{ds.CAMJPG}/{int(ci):06d}.jpg"), cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(cv2.resize(rgb, (DE.W2, DE.H2)).astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    with torch.no_grad(): lp = _DSRC["net"](t)[0]
    dm = torch.exp(F.interpolate(lp[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]).numpy()
    out = np.clip(dm / DMAX, 0, 1).astype(np.float32); _DSRC["cache"][ci] = out; return out

def _img(ds, cb, ci, lidar_idx, n_ch):
    """-> (n_ch, H, W) float tensor: RGB/255 (+ dense depth (+ dense intensity)). ch.4 source set by set_depth_source."""
    bgr = cv2.imread(f"{ds.CAMJPG}/{ci:06d}.jpg")
    t = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).permute(2, 0, 1)
    if n_ch == 3: return t
    if _DSRC["mode"] == "zero":                                                        # NULL CONTROL: same live protocol, zero channel
        return torch.cat([t, torch.zeros(1, t.shape[1], t.shape[2])], 0)               # isolates protocol drift from channel content
    if _DSRC["mode"] == "unet":
        return torch.cat([t, torch.from_numpy(_unet_depth(ds, ci))[None]], 0)          # estimated depth; no intensity analogue
    depth, intens, _ = dense_channels(ds, cb, lidar_idx)
    chs = [t, torch.from_numpy(depth)[None]] + ([torch.from_numpy(intens)[None]] if n_ch == 5 else [])
    return torch.cat(chs, 0)

def _frames(ds, pids):
    rows = {int(r["pair_idx"]): r for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
    lidx = _lidx_map(ds); gt = ds._raw_gt(); out = []
    for pid in pids:
        if pid not in rows or pid not in lidx: continue
        gobj = [g for g in gt[pid] if g.get("bbox2d")]
        out.append(dict(pid=pid, ci=int(rows[pid]["camera_color_idx"]), lidar_idx=lidx[pid],
                        g2=[g["bbox2d"] for g in gobj],
                        gtr=[float(np.hypot((g["box"][0] + g["box"][2]) / 2, (g["box"][1] + g["box"][3]) / 2)) for g in gobj]))
    return out

def _evaluate(m, ds, cb, EV, gt, n_ch, dev):
    """2D-AP (IoU>=0.5) + BEV-AP (hard-assign in-box lidar depth + analytic bearing -> euclid centre match)."""
    m.eval(); pool2d = []; n2 = 0; D = {}
    for fr in EV:
        img = _img(ds, cb, fr["ci"], fr["lidar_idx"], n_ch).to(dev)
        with torch.no_grad(): out = m([img])[0]
        bx = out["boxes"].cpu().numpy(); sc = out["scores"].cpu().numpy()
        G2 = fr["g2"]; n2 += len(G2); mk = set(); proj = FP._project_channels(ds, cb, fr["lidar_idx"]); outs = []
        for i in np.argsort(-sc):
            b = bx[i]; s = float(sc[i])
            cc = [(FP._iou2d(b, G2[j]), j) for j in range(len(G2)) if j not in mk and FP._iou2d(b, G2[j]) >= 0.5]; tp = 0
            if cc: j = max(cc)[1]; mk.add(j); tp = 1
            pool2d.append((s, tp))
            nd = FP._box_near_depth(proj, b); az = CD.bearing((b[0] + b[2]) / 2, cb)
            if nd is not None: outs.append((np.array([nd * np.cos(az), nd * np.sin(az)]), s))
        D[fr["pid"]] = outs
    res, ml, mf = FP._axis_decomp(D, gt, 2.0)
    return dict(ap2=FP._voc(pool2d, n2), bev=res["euclid"][2], lat=res["lat"][2], dep=res["fwd"][2], ml=ml, mf=mf)

def train(dataset_name="data_verified_night", channels=(3, 4, 5), seeds=1, epochs=8):
    """Early-fusion ablation: fine-tune the channel-inflated detector for each of RGB / RGB+D / RGB+D+I under an
    IDENTICAL protocol (zero-init extras => same epoch-0), then report 2D-AP + BEV-AP(hard-assign) on the eval split."""
    ds = data.variant(dataset_name); cb = CD.geo_calib(ds.SEQ); dev = _device()
    trp = sorted(ds.load_split()); evp = [p for p in sorted(ds._raw_gt()) if p not in set(ds.load_split())]
    gt = ds._raw_gt(); TR = [f for f in _frames(ds, trp) if f["g2"]]; EV = _frames(ds, evp)   # train on frames with GT
    print(f"[channel-detector] dev={dev} train {len(TR)} / eval {len(EV)} | channels {list(channels)} | {seeds} seed(s), {epochs} ep", flush=True)
    rows = []
    for n_ch in channels:
        accs = []
        for s in range(seeds):
            torch.manual_seed(s)
            m = build_model(n_ch).to(dev); opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-4)
            for ep in range(epochs):
                m.train(); np.random.seed(1000 * s + ep); order = np.random.permutation(len(TR)); tot = 0.0
                for bi in range(0, len(order), BATCH):
                    opt.zero_grad()
                    for j in order[bi:bi + BATCH]:
                        fr = TR[j]; img = _img(ds, cb, fr["ci"], fr["lidar_idx"], n_ch).to(dev)
                        boxes = torch.tensor(np.array(fr["g2"], np.float32)).reshape(-1, 4).to(dev)
                        tgt = {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64, device=dev)}
                        ld = m([img], [tgt]); l = sum(ld.values()); l.backward(); tot += float(l)
                    opt.step()
                print(f"  ch{n_ch} seed{s} ep{ep} loss {tot/len(TR):.3f}", flush=True)
            accs.append(_evaluate(m, ds, cb, EV, gt, n_ch, dev))
        a = {k: float(np.nanmean([x[k] for x in accs])) for k in accs[0]}
        rows.append((n_ch, a)); print(f"  -> ch{n_ch}: 2D-AP {a['ap2']:.2f}  BEV-AP {a['bev']:.2f}  LAT {a['lat']:.2f}  DEP {a['dep']:.2f}", flush=True)
    tag = {3: "RGB", 4: "RGB+depth", 5: "RGB+depth+intensity"}
    print(f"\n=== DENSE early-fusion channel-inflated detector ({ds.SEQ}) — train {len(TR)} / eval {len(EV)}, {seeds} seed(s) x {epochs} ep ===")
    print(f"  (2D-AP = IoU>=0.5 detection; BEV-AP = hard-assign in-box lidar depth + bearing, euclid centre <=2 m)")
    print(f"  {'input channels':24s} {'2D-AP':>6s}  {'BEV-AP':>7s}  {'LAT-AP':>7s}  {'DEP-AP':>7s}")
    for n_ch, a in rows:
        print(f"  {tag[n_ch]:24s} {a['ap2']:>6.2f}  {a['bev']:>7.2f}  {a['lat']:>7.2f}  {a['dep']:>7.2f}", flush=True)

# ----------------------------------------------------------------- DETR early-fusion (MPS-capable)
# DETR is NMS-free, so (unlike torchvision FRCNN) it runs on MPS. Its OWN Hungarian set-loss SIGBUSes on MPS
# (torch 2.0.1), but we never use it: DETR is a frozen feature extractor whose decoder query embeddings feed the
# repo's small BCE+L1 heads (camera_detector.DetrHeads) -- that backprop path IS MPS-stable. Only conv1 (channel-
# inflated 3->n_ch, extras zero-init) is unfrozen, so the depth/intensity channels perturb every query embedding.
class InflatedStem(nn.Module):
    """conv1 replacement: FROZEN pretrained RGB conv + a zero-init trainable conv on the extra (depth/intensity)
    channels, summed. At init output == frozen RGB conv (so RGB detection is UNCHANGED); the depth channels can only
    ADD a learned perturbation. Only `extra` trains -> depth enters without destabilising DETR's own candidates."""
    def __init__(self, rgb_conv, n_extra):
        super().__init__()
        self.rgb = rgb_conv
        for p in self.rgb.parameters(): p.requires_grad = False
        self.extra = None
        if n_extra > 0:
            self.extra = nn.Conv2d(n_extra, 64, 7, 2, 3, bias=False); nn.init.zeros_(self.extra.weight)
    def forward(self, x):
        o = self.rgb(x[:, :3])
        return o if self.extra is None else o + self.extra(x[:, 3:])

def build_detr(n_ch, dev):
    """DETR with conv1 -> InflatedStem(n_ch-3). Returns (model, trainable_extra_params)."""
    from transformers import DetrForObjectDetection
    import transformers; transformers.logging.set_verbosity_error()
    m = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")
    bb = m.model.backbone.conv_encoder.model
    stem = InflatedStem(bb.conv1, n_ch - 3); bb.conv1 = stem
    for p in m.parameters(): p.requires_grad = False
    extra = []
    if stem.extra is not None:
        for p in stem.extra.parameters(): p.requires_grad = True
        extra = list(stem.extra.parameters())
    return m.to(dev), extra

def _detr_pixels(img, dev):
    """(n_ch,H,W) in [0,1] -> (1,n_ch,H,W) with RGB imagenet-normalised, extra channels passed through."""
    x = img.clone(); x[:3] = (x[:3] - IMAGENET_MEAN) / IMAGENET_STD; return x[None].to(dev)

def _detr_cands(m, img, cb, z0, dev, grad=False, thr=CD.CAND_THR):
    """One DETR pass -> vehicle/person query candidates [dict(q tensor(256), score, label, box, geom)]."""
    px = _detr_pixels(img, dev); H, W = img.shape[1], img.shape[2]
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx: out = m(pixel_values=px)
    probs = out.logits.softmax(-1)[0, :, :-1]; emb = out.last_hidden_state[0]
    pmax, cls = probs.max(1); cands = []
    for qi in range(probs.shape[0]):
        c = int(cls[qi]); p = float(pmax[qi])
        if c not in CD.VEHICLE_PERSON_COCO or p < thr: continue
        cx, cy, w, h = out.pred_boxes[0, qi].detach().cpu().numpy()
        box = [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]
        cands.append(dict(q=emb[qi], score=p, label=c, box=box,
                          geom=CD.geom_feat(box, p, c, (H, W), cb, z0, depth=None)))   # depth via channels, NOT geom
    return cands

def _match_recs(cands, g2, gtr):
    """Attach (pos, log GT-range target) to each candidate by 2D-centre-in-GT-box."""
    for c in cands:
        b = c["box"]; cx = (b[0] + b[2]) / 2; cy = (b[1] + b[3]) / 2; c["pos"] = 0; c["rt"] = np.log(max(5.0, .1))
        for k, gb in enumerate(g2):
            if gb[0] <= cx <= gb[2] and gb[1] <= cy <= gb[3]: c["pos"] = 1; c["rt"] = float(np.log(max(gtr[k], .1))); break
    return cands

def _extract_frozen(base_m, ds, cb, z0v, frames, dev):
    """One frozen-DETR pass per frame -> [(frame, [cand dicts with numpy q, geom, pos, rt])]. Reused as the RGB arm
    and as the head warm-start for the depth arms (depth only ADDS to these features via the zero-init extra conv)."""
    data = []
    for i, f in enumerate(frames):
        img = _img(ds, cb, f["ci"], f["lidar_idx"], 3)
        cands = _match_recs(_detr_cands(base_m, img, cb, z0v, dev, grad=False), f["g2"], f["gtr"])
        data.append((f, [dict(q=c["q"].detach().cpu().numpy(), geom=np.array(c["geom"], np.float32),
                              pos=c["pos"], rt=c["rt"], box=c["box"]) for c in cands]))
        if i % 60 == 0: print(f"    frozen-extract {i+1}/{len(frames)}", flush=True)
    return data

def _train_heads(recs, dev, epochs, heads=None, lr=1e-3):
    """Train DetrHeads on cached (q, geom) records -> BCE cls + L1 range (LF_CAM_DIRECT)."""
    Q = torch.tensor(np.array([r["q"] for r in recs]), device=dev); G = torch.tensor(np.array([r["geom"] for r in recs]), device=dev)
    y = torch.tensor([r["pos"] for r in recs], dtype=torch.float32, device=dev); rt = torch.tensor([r["rt"] for r in recs], dtype=torch.float32, device=dev)
    heads = heads or CD.DetrHeads(d=256, g=10).to(dev); opt = torch.optim.Adam(heads.parameters(), lr=lr)
    pw = torch.tensor([(len(y) - y.sum()) / max(float(y.sum()), 1)], device=dev).clamp(1, 50)
    for _ in range(epochs):
        cl, rg = heads(Q, G); l = F.binary_cross_entropy_with_logits(cl, y, pos_weight=pw) + .5 * (torch.abs(CD.gated_range(rg, G) - torch.exp(rt)) * y).sum() / y.sum().clamp(1)
        l.backward(); opt.step(); opt.zero_grad()
    heads.eval(); return heads

def _score_eval(per_frame_rows, ds, cb, gt):
    """per_frame_rows: {pid: (g2, lidar_idx, [(box, p, r)])} -> 2D-AP + BEV-soft + BEV-hard."""
    pool = []; n2 = 0; Dsoft = {}; Dhard = {}
    for pid, (G2, lidx, rows) in per_frame_rows.items():
        n2 += len(G2); mk = set(); proj = FP._project_channels(ds, cb, lidx); so = []; ho = []
        for b, sc, rr in sorted(rows, key=lambda x: -x[1]):
            cc = [(FP._iou2d(b, G2[j]), j) for j in range(len(G2)) if j not in mk and FP._iou2d(b, G2[j]) >= 0.5]; tp = 0
            if cc: mk.add(max(cc)[1]); tp = 1
            pool.append((sc, tp)); az = CD.bearing((b[0] + b[2]) / 2, cb)
            so.append((np.array([rr * np.cos(az), rr * np.sin(az)]), sc)); nd = FP._box_near_depth(proj, b)
            if nd is not None: ho.append((np.array([nd * np.cos(az), nd * np.sin(az)]), sc))
        Dsoft[pid] = so; Dhard[pid] = ho
    return dict(ap2=FP._voc(pool, n2), bev_soft=FP._axis_decomp(Dsoft, gt, 2.0)[0]["euclid"][2],
                bev_hard=FP._axis_decomp(Dhard, gt, 2.0)[0]["euclid"][2])

def _eval_cached(heads, data, ds, cb, dev, gt):
    rows = {}
    for f, recs in data:
        rr = []
        if recs:
            Q = torch.tensor(np.array([r["q"] for r in recs]), device=dev); G = torch.tensor(np.array([r["geom"] for r in recs]), device=dev)
            with torch.no_grad(): cl, rg = heads(Q, G); rng = CD.gated_range(rg, G).cpu().numpy(); p = torch.sigmoid(cl).cpu().numpy()
            rr = [(recs[i]["box"], float(p[i]), float(rng[i])) for i in range(len(recs))]
        rows[f["pid"]] = (f["g2"], f["lidar_idx"], rr)
    return _score_eval(rows, ds, cb, gt)

def _eval_live(m, heads, ds, cb, z0v, EV, dev, gt):
    rows = {}
    for f in EV:
        img = _img(ds, cb, f["ci"], f["lidar_idx"], _N_CH); cands = _detr_cands(m, img, cb, z0v, dev, grad=False); rr = []
        if cands:
            Q = torch.stack([c["q"] for c in cands]); G = torch.tensor(np.array([c["geom"] for c in cands], np.float32), device=dev)
            with torch.no_grad(): cl, rg = heads(Q, G); rng = CD.gated_range(rg, G).cpu().numpy(); p = torch.sigmoid(cl).cpu().numpy()
            rr = [(cands[i]["box"], float(p[i]), float(rng[i])) for i in range(len(cands))]
        rows[f["pid"]] = (f["g2"], f["lidar_idx"], rr)
    return _score_eval(rows, ds, cb, gt)

_N_CH = 3
def train_detr(dataset_name="data_verified_night", channels=(3, 4, 5), seeds=1, epochs=12, depth_src="lidar"):
    """DETR early-fusion: RGB arm = FROZEN DETR + head trained to convergence on cached features (reproduces the
    README night 2D-AP ~0.40). Depth arms = those heads warm-started, then a short LIVE phase where the zero-init
    extra-channel conv (depth/intensity) + heads train so the channels refine the query embeddings. BCE+L1, no Hungarian."""
    global _N_CH
    os.environ["LF_CAM_DIRECT"] = "1"
    ds = data.variant(dataset_name); cb = CD.geo_calib(ds.SEQ); dev = _device()
    set_depth_source(depth_src, ds)
    _, z0 = CD.load_nets(os.path.join(HERE, "checkpoints", FP.CKPT_BY_SEQ[ds.SEQ])); z0v = z0[ds.SEQ]
    gt = ds._raw_gt(); trp = sorted(ds.load_split()); evp = [p for p in sorted(gt) if p not in set(ds.load_split())]
    TR = [f for f in _frames(ds, trp) if f["g2"]]; EV = _frames(ds, evp)
    print(f"[detr-channels] dev={dev} train {len(TR)} / eval {len(EV)} | channels {list(channels)} | depth-src {depth_src} | {seeds} seed x {epochs} live-ep", flush=True)
    base_m, _ = build_detr(3, dev)                                                      # frozen DETR, shared feature source
    print("[detr-channels] extracting frozen features (train+eval, native 480) ...", flush=True)
    TRb = _extract_frozen(base_m, ds, cb, z0v, TR, dev); EVb = _extract_frozen(base_m, ds, cb, z0v, EV, dev)
    TRrecs = [r for _, rs in TRb for r in rs]
    rows = []
    for n_ch in channels:
        _N_CH = n_ch; accs = []
        for s in range(seeds):
            torch.manual_seed(s)
            heads = _train_heads(TRrecs, dev, epochs=300)                               # converge head on frozen RGB features
            if n_ch == 3:
                accs.append(_eval_cached(heads, EVb, ds, cb, dev, gt)); continue
            m, extra = build_detr(n_ch, dev)                                            # frozen RGB conv + zero-init extra
            opt = torch.optim.Adam([{"params": extra, "lr": 1e-4}, {"params": heads.parameters(), "lr": 3e-4}])
            for ep in range(epochs):                                                    # short LIVE phase: let depth refine features
                np.random.seed(1000 * s + ep); order = np.random.permutation(len(TR)); tot = 0.0; nb = 0
                for bi in range(0, len(order), BATCH):
                    opt.zero_grad(); did = False
                    for j in order[bi:bi + BATCH]:
                        fr = TR[j]; img = _img(ds, cb, fr["ci"], fr["lidar_idx"], n_ch)
                        cands = _match_recs(_detr_cands(m, img, cb, z0v, dev, grad=True), fr["g2"], fr["gtr"])
                        if not cands: continue
                        Q = torch.stack([c["q"] for c in cands]); G = torch.tensor(np.array([c["geom"] for c in cands], np.float32), device=dev)
                        y = torch.tensor([c["pos"] for c in cands], dtype=torch.float32, device=dev); rt = torch.tensor([c["rt"] for c in cands], dtype=torch.float32, device=dev)
                        cl, rg = heads(Q, G); pw = torch.tensor([(len(y) - y.sum()) / max(float(y.sum()), 1)], device=dev).clamp(1, 50)
                        l = F.binary_cross_entropy_with_logits(cl, y, pos_weight=pw) + .5 * (torch.abs(CD.gated_range(rg, G) - torch.exp(rt)) * y).sum() / y.sum().clamp(1)
                        l.backward(); tot += float(l); did = True
                    if did: opt.step(); nb += 1
                print(f"  ch{n_ch} seed{s} live-ep{ep} loss {tot/max(nb,1):.3f}", flush=True)
            accs.append(_eval_live(m, heads, ds, cb, z0v, EV, dev, gt))
        a = {k: float(np.nanmean([x[k] for x in accs])) for k in accs[0]}; rows.append((n_ch, a))
        print(f"  -> ch{n_ch}: 2D-AP {a['ap2']:.2f}  BEV-soft {a['bev_soft']:.2f}  BEV-hard {a['bev_hard']:.2f}", flush=True)
    tag = {3: "RGB (frozen DETR)", 4: "RGB+depth", 5: "RGB+depth+intensity"}
    print(f"\n=== DETR early-fusion channel ablation ({ds.SEQ}, dev={dev}) — train {len(TR)} / eval {len(EV)}, {seeds} seed, {epochs} live-ep ===")
    print(f"  (RGB=frozen DETR+converged head; depth=+zero-init extra-conv, warm-started heads; 2D-AP IoU>=0.5; BEV-hard=hard-assign in-box lidar depth)")
    print(f"  {'input channels':24s} {'2D-AP':>6s}  {'BEV-soft':>8s}  {'BEV-hard':>8s}")
    for n_ch, a in rows:
        print(f"  {tag[n_ch]:24s} {a['ap2']:>6.2f}  {a['bev_soft']:>8.2f}  {a['bev_hard']:>8.2f}", flush=True)

# ----------------------------------------------------------------- reproduce the README backbone-swap DETR row
def _ap2d(rows):
    """rows = {pid: (g2, [(box, score)])} -> 2D-AP (VOC, IoU>=0.5, greedy one-to-one per frame)."""
    pool = []; n2 = 0
    for pid, (G2, dets) in rows.items():
        n2 += len(G2); mk = set()
        for b, sc in sorted(dets, key=lambda x: -x[1]):
            cc = [(FP._iou2d(b, G2[j]), j) for j in range(len(G2)) if j not in mk and FP._iou2d(b, G2[j]) >= 0.5]; tp = 0
            if cc: mk.add(max(cc)[1]); tp = 1
            pool.append((sc, tp))
    return FP._voc(pool, n2)

def reproduce_row(dataset_name="data_verified_night"):
    """Reproduce the README backbone-swap DETR row for ONE sequence (canonical recipe):
      native 2D-AP      = DETR's OWN detections (processor-800, camera_detector.detr_queries), conf-ranked
      +head 2D-AP tr/ev = DetrHeads on query embeddings, score = head cls (in-sample train AP + held-out eval AP)
      +head BEV-AP tr/ev= same head, range = gated D435+mono (the camera's OWN depth-lift), euclid centre <=2 m
    """
    import cv2
    os.environ.pop("LF_CAM_DIRECT", None)                                               # canonical GATED D435+mono range (not direct)
    ds = data.variant(dataset_name); cb = CD.geo_calib(ds.SEQ); dev = torch.device("cpu")
    _, z0 = CD.load_nets(os.path.join(HERE, "checkpoints", FP.CKPT_BY_SEQ[ds.SEQ])); z0v = z0[ds.SEQ]
    gt = ds._raw_gt(); trp = set(ds.load_split())
    rowscsv = {int(r["pair_idx"]): r for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
    def extract(pids, tag):
        cp = os.path.join(HERE, "cache", f"detr_repro_{ds.SEQ}_{tag}.pkl")
        if os.path.exists(cp): print(f"    loaded {cp}", flush=True); return pickle.load(open(cp, "rb"))
        data = []
        for n, pid in enumerate(pids):
            if pid not in rowscsv: continue
            ci = int(rowscsv[pid]["camera_color_idx"]); gobj = [g for g in gt[pid] if g.get("bbox2d")]
            g2 = [g["bbox2d"] for g in gobj]; gtr = [float(np.hypot((g["box"][0] + g["box"][2]) / 2, (g["box"][1] + g["box"][3]) / 2)) for g in gobj]
            img = cv2.imread(f"{ds.CAMJPG}/{ci:06d}.jpg")
            if img is None: continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB); H, W = rgb.shape[:2]; depth = CD.aligned_depth(ds.SEQ, ci)
            recs = []
            for d in CD.detr_queries(rgb, thr=0.05):                                     # canonical processor-800 DETR
                b = d["bbox2d"]; cx = (b[0] + b[2]) / 2; cy = (b[1] + b[3]) / 2; pos = 0; tr = 5.0
                for k, gb in enumerate(g2):
                    if gb[0] <= cx <= gb[2] and gb[1] <= cy <= gb[3]: pos = 1; tr = gtr[k]; break
                recs.append(dict(q=d["q"], score=d["score"], box=b, pos=pos, rt=np.log(max(tr, .1)),
                                 geom=np.array(CD.geom_feat(b, d["score"], d["label"], (H, W), cb, z0v, depth), np.float32)))
            data.append(dict(pid=pid, g2=g2, recs=recs))
            if n % 40 == 0: print(f"    extract {n+1}/{len(pids)}", flush=True)
        os.makedirs(os.path.dirname(cp), exist_ok=True); pickle.dump(data, open(cp, "wb")); return data
    TRb = extract([p for p in sorted(gt) if p in trp and gt[p]], "train"); EVb = extract([p for p in sorted(gt) if p not in trp], "eval")
    native = _ap2d({f["pid"]: (f["g2"], [(r["box"], r["score"]) for r in f["recs"]]) for f in EVb})   # native: full conf curve
    # AP = full PR curve: DETR candidates decoded at conf 0.05 (the whole set); the head re-scores ALL of them and AP is
    # threshold-free over that set (no CAND_THR filter -- that would truncate the curve / cap recall). TRAIN set only is
    # restricted to confident candidates (CAND_THR) to cut label noise, matching camera_detector's training recipe.
    allrecs = [r for f in TRb for r in f["recs"]]
    train_recs = allrecs if os.environ.get("LF_REPRO_FULLTRAIN") else [r for r in allrecs if r["score"] >= CD.CAND_THR]
    heads = _train_heads(train_recs, dev, 300)
    def ev(data):
        r2d = {}; Dbev = {}
        for f in data:
            rs = f["recs"]                                                               # EVAL: full decoded set, threshold-free
            r2d[f["pid"]] = (f["g2"], []); Dbev[f["pid"]] = []
            if rs:
                Q = torch.tensor(np.array([r["q"] for r in rs])); G = torch.tensor(np.array([r["geom"] for r in rs]))
                with torch.no_grad(): cl, rg = heads(Q, G); rng = CD.gated_range(rg, G).numpy(); p = torch.sigmoid(cl).numpy()
                for i, r in enumerate(rs):
                    b = r["box"]; az = CD.bearing((b[0] + b[2]) / 2, cb)
                    r2d[f["pid"]][1].append((b, float(p[i])))
                    Dbev[f["pid"]].append((np.array([rng[i] * np.cos(az), rng[i] * np.sin(az)]), float(p[i])))
        return _ap2d(r2d), FP._axis_decomp(Dbev, gt, 2.0)[0]["euclid"][2]
    tr2d, trbev = ev(TRb); ev2d, evbev = ev(EVb)
    print(f"\n=== DETR-r50 backbone-swap row reproduction ({ds.SEQ}) — train {len(TRb)} / eval {len(EVb)} ===")
    print(f"  native 2D-AP (eval)        : {native:.2f}")
    print(f"  + head 2D-AP  (tr -> eval) : {tr2d:.2f} -> {ev2d:.2f}")
    print(f"  + head BEV-AP (tr -> eval) : {trbev:.2f} -> {evbev:.2f}   (camera own mono/D435 depth-lift)", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["viz", "cache", "train", "reproduce"])
    ap.add_argument("pid", nargs="?", type=int, default=16915)
    ap.add_argument("--dataset", default="data_verified_night"); ap.add_argument("--backend", default="detr", choices=["detr", "frcnn"])
    ap.add_argument("--channels", default="3,4,5"); ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--depthsrc", default="lidar", choices=["lidar", "unet", "zero"], help="4th-channel source: real projected lidar or the camera-only U-Net estimate")
    a = ap.parse_args()
    if a.cmd == "viz": viz(a.pid, a.dataset)
    elif a.cmd == "cache": build_all_dense(a.dataset)
    elif a.cmd == "reproduce": reproduce_row(a.dataset)
    elif a.backend == "frcnn": train(a.dataset, tuple(int(c) for c in a.channels.split(",")), a.seeds, a.epochs)
    else: train_detr(a.dataset, tuple(int(c) for c in a.channels.split(",")), a.seeds, a.epochs, depth_src=a.depthsrc)
