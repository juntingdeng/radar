"""Radar refinement toolbox — four subcommands merged losslessly from the former standalone scripts
radar_forward.py / radar_rescorer.py / radar_rl.py / radar_temporal.py. Each original entry point is preserved
verbatim as cmd_forward / cmd_rescorer / cmd_rl / cmd_temporal; every function, class, constant, and import is
retained. Run:  python radar.py {forward|rescorer|rl|temporal} [original args...]

--- forward   (was radar_forward.py) ---
Learned radar FORWARD model F: lidar-BEV -> radar-BEV power (well-posed, info-decreasing), + a forward-model
LIKELIHOOD clutter rejector for radar detections (attacks radar PRECISION, not recall). Canonical night 6-fold CV.

Phase 1: F(lidar 3-ch BEV) -> radar BEV power. Trained with random lidar subsample augmentation so F is robust to
         the sparse single-car template used at inference. Validate: held-out Pearson corr(F(lidar), real radar) +
         real-vs-synth figure. (F is also a reusable radar simulator.)
Phase 2: car template (synthetic car points at a BEV cell) -> F -> expected car radar footprint; likelihood ell =
         normalised shape-match between the OBSERVED radar patch and the car footprint. (a) AUC(ell; GT-car vs
         random-clutter patches); (b) re-score the radar detector's dets by ell -> precision/AP vs baseline.
Run: python radar.py forward --phase 1 --folds 1   (validate F first)  |  --phase 2 --folds 6

--- rescorer  (was radar_rescorer.py) ---
LEARNED track rescorer for radar — the next rung above the classical tracker (radar temporal) toward the
oracle ceiling (oracle_ceiling.py): a small net imitates the ORACLE keep/drop labels from observable evidence.

Per detection: TRACK features (raw score, track-mean score, support hits/age, capped hits, age, speed, static
occupancy) ⊕ APPEARANCE (11x11-cell log-power patch of the aligned radar BEV raster around the det — the
patch-CNN cue that separates object from clutter where persistence cannot: walls and parked cars both persist,
but their return SHAPE differs). Labels: per-frame greedy-matcher TP/FP (the oracle's keep/drop), available on
train windows because GT exists there.

Leakage-safe leave-one-fold-out: every detection is HELD-OUT w.r.t. its detector (fold j's dets on fold j's eval
window, cached by the temporal subcommand); the rescorer for fold k trains on folds j != k and is tested on fold k
— no fold-k frames ever seen. New score = sigmoid(logit); position optionally Kalman-smoothed ("+adj").

CLI:  python radar.py rescorer [--seeds 3] [--epochs 40]

--- rl        (was radar_rl.py) ---
RL ADJUSTER for radar detections — learns WHEN to drop / keep / MOVE each detection, rewarded against GT at
TRAINING time only; at inference the policy is FROZEN and sees no GT (state = observable evidence only).

Why RL above the supervised rescorer (0.157): the rescorer can only RE-RANK — it cannot move a detection, and the
oracle says adjustment is worth +0.17 (drop 0.672 -> adjust 0.839). The policy's action set makes relocation a
first-class decision, and the GT-derived reward teaches WHICH evidence patterns deserve a move (near-miss on a car
edge) vs a drop (wall) vs a keep — not merely imitating per-det TP labels.

State  (inference-observable): 11x11 BEV log-power patch + 7 track feats (same encoder family as the rescorer).
Action (19): 0 drop | 1 keep | 2 snap-to-local-power-peak (<=2.5 m, from the patch) | 3..18 move 8 directions x {1,2} m.
Reward (train only, per frame, greedy one-to-one GT consumption in ranking order):
        kept/moved det captures an available GT  ->  +1.0   (move pays a -0.05 effort cost)
        kept/moved det captures nothing          ->  -0.15  (FP kept)
        drop a det that WOULD have captured      ->  -1.0   (killed a TP)
        drop a det that captures nothing         ->  +0.05  (correct suppression)
Train: warm-start (5 ep supervised keep-vs-drop from the oracle labels) then REINFORCE with value baseline +
entropy bonus. Leakage-safe leave-one-fold-out on the same cached held-out detections as the rescorer.
Inference: argmax action; emitted score = 1 - p(drop) (full-curve AP ranking); GT never touched.

CLI:  python radar.py rl [--seeds 3] [--epochs 40]

--- temporal  (was radar_temporal.py) ---
RADAR temporal refinement baseline — the non-learned floor of the keep/drop/adjust agent pipeline.

Same canonical night 6-fold CV, folds + per-fold radar ckpts + matcher from oracle_ceiling.py. Per eval segment
(contiguous pids, ego quasi-static -> world frame == sensor frame, no odometry), single-frame CFAR-voxel detections
are run through a light tracker and RESCORED (never deleted -- AP is full-curve, ranking is what moves):

  associate   greedy nearest det<->track at predicted position, gate GATE m
  Kalman-lite constant-velocity: pos/vel exponential update (alpha), predict 1 frame ahead
  M-of-N      track support hits/(age) modulates the det score multiplicatively
  static occ  per-segment occupancy map from the detections themselves (unsupervised, radar-only -> leakage-safe):
              fraction of segment frames with a det within OCC_R of the location; occ>OCC_HI + |vel|~0 = permanent
              structure -> downweight. (Tradeoff documented: parked cars are also permanent; tempcfar lost them too.)

Variants reported per fold (mean +/- sd), vs the single-frame baseline and the oracle ceiling:
  base        raw single-frame scores (should reproduce oracle_ceiling baseline 0.068)
  mofn        score * track-support rescoring
  mofn+occ    + static-occupancy downweight
  mofn+adj    + ADJUST: matched tracks smooth position (Kalman estimate replaces raw det centre)

CLI:  python radar.py temporal [--gate 2.5] [--alpha 0.5] [--w 0.8] [--occhi 0.8] [--occw 0.7]
"""
# ---- merged imports (deduplicated: identical name+semantics kept once) ----
import os, sys, json, argparse, data, pickle
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import oracle_ceiling as OC, train_detectors as TD, fusion as FP
from voxel_detector import VoxelDetector, decode, GRID, CELL

# The former radar_temporal / radar_rescorer modules are now THIS module; their helpers live below. The original
# cross-references `RT.<name>` (rescorer -> temporal) and `RR.<name>` (rl -> rescorer) are preserved verbatim by
# aliasing both to this module so e.g. RT.segments / RR.NF / RR.build_records resolve to the in-module definitions.

DEV = torch.device("cpu")
FMIN, FMAX, LMIN, LMAX = GRID; Hh = int((FMAX - FMIN) / CELL); Ww = int((LMAX - LMIN) / CELL)   # 64x64


# ==========================================================================================================
# ========================  forward  (was radar_forward.py)  ===============================================
# ==========================================================================================================

def lidar_bev_multi(pts, sub=None, rng=None):
    """lidar points (fwd,lat,z,intensity) -> (3,H,W): max-height, log1p-count, max-intensity. sub = keep fraction."""
    p = np.asarray(pts, np.float32)
    if sub is not None and len(p) > 10:
        n = max(10, int(len(p) * sub)); idx = (rng or np.random).choice(len(p), n, replace=False); p = p[idx]
    hgt = np.full((Hh, Ww), -3.0, np.float32); cnt = np.zeros((Hh, Ww), np.float32); inten = np.zeros((Hh, Ww), np.float32)
    m = (p[:, 0] >= FMIN) & (p[:, 0] < FMAX) & (p[:, 1] >= LMIN) & (p[:, 1] < LMAX)
    p = p[m]
    if len(p):
        gx = ((p[:, 0] - FMIN) / CELL).astype(int); gy = ((p[:, 1] - LMIN) / CELL).astype(int)
        np.maximum.at(hgt, (gx, gy), p[:, 2]); np.add.at(cnt, (gx, gy), 1.0)
        it = p[:, 3] if p.shape[1] > 3 else np.ones(len(p), np.float32); np.maximum.at(inten, (gx, gy), it)
    return np.stack([np.clip(hgt, -3, 5) / 5.0, np.log1p(cnt) / 4.0, inten / (inten.max() + 1e-6)], 0)


def radar_target(f, R):
    r = FP.radar_raster(f["radar_bev"], f["fa"], f["la"], R).astype(np.float32)        # (H,W) radar power on grid
    return np.log1p(np.clip(r, 0, None))                                               # compress dynamic range


class RadarForward(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, c, 3, 1, 1), nn.BatchNorm2d(c), nn.ReLU(),
            nn.Conv2d(c, c, 3, 1, 1), nn.BatchNorm2d(c), nn.ReLU(),
            nn.Conv2d(c, c, 3, 1, 1), nn.BatchNorm2d(c), nn.ReLU(),
            nn.Conv2d(c, 1, 1))
    def forward(self, x): return self.net(x)[:, 0]                                      # (B,H,W)


def train_F(frames, R, epochs=60, seed=0, aug=False):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    Fm = RadarForward().to(DEV)
    tgt = [torch.tensor(radar_target(f, R)).float() for f in frames]
    xin = [torch.tensor(lidar_bev_multi(f["lidar_pts"])).float() for f in frames] if not aug else None
    opt = torch.optim.Adam(Fm.parameters(), 2e-3)
    for ep in range(epochs):
        Fm.train(); order = rng.permutation(len(frames))
        for i in order:
            x = (xin[i] if not aug else torch.tensor(lidar_bev_multi(frames[i]["lidar_pts"], sub=rng.uniform(0.5, 1.0), rng=rng)).float())[None].to(DEV)
            pred = Fm(x)[0]; loss = F.l1_loss(pred, tgt[i].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
    Fm.eval(); return Fm


@torch.no_grad()
def synth(Fm, f):
    x = torch.tensor(lidar_bev_multi(f["lidar_pts"])).float()[None].to(DEV); return Fm(x)[0].cpu().numpy()


def validate_F(Fm, frames, R):
    corr = []; l1 = []
    for f in frames:
        s = synth(Fm, f); r = radar_target(f, R)
        a, b = s.ravel(), r.ravel()
        if b.std() > 1e-6 and a.std() > 1e-6: corr.append(float(np.corrcoef(a, b)[0, 1]))
        l1.append(float(np.abs(s - r).mean()))
    return np.mean(corr), np.mean(l1)


def fig_validate(Fm, frames, R, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sel = frames[:: max(1, len(frames) // 3)][:3]
    fig, axs = plt.subplots(len(sel), 3, figsize=(12, 4 * len(sel)), facecolor="white")
    if len(sel) == 1: axs = axs[None, :]
    for r, f in enumerate(sel):
        lb = lidar_bev_multi(f["lidar_pts"]); s = synth(Fm, f); rt = radar_target(f, R)
        vmax = max(rt.max(), s.max(), 1e-3)
        axs[r, 0].imshow(lb[0], origin="lower", cmap="viridis"); axs[r, 0].set_title(f"lidar BEV (height) pid {f['pid']}", fontsize=9)
        axs[r, 1].imshow(rt, origin="lower", cmap="magma", vmin=0, vmax=vmax); axs[r, 1].set_title("REAL radar BEV", fontsize=9)
        axs[r, 2].imshow(s, origin="lower", cmap="magma", vmin=0, vmax=vmax); axs[r, 2].set_title("SYNTH radar F(lidar)", fontsize=9)
        for a in axs[r]: a.axis("off")
    fig.suptitle("Phase 1 — radar forward model F(lidar)->radar: real vs synthetic", fontsize=13)
    import matplotlib.pyplot as plt2; plt.tight_layout(rect=[0, 0, 1, 0.97]); plt.savefig(out, dpi=115, facecolor="white"); plt.close(fig)


def cmd_forward():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, default=1); ap.add_argument("--folds", type=int, default=1)
    ap.add_argument("--ef", type=int, default=60)
    args = ap.parse_args()
    OC.set_dataset("data_verified_night"); DN = data.variant("data_verified_night")
    R = np.asarray(getattr(DN, "RADAR_R", np.eye(4)), float)
    print("[fwd] loading night frames ...", flush=True)
    frames_all = {f["pid"]: f for f in DN.load_frames()}
    corrs = []; l1s = []
    for k in range(args.folds):
        fd = json.load(open(os.path.join(OC.FOLD_DIR, f"fold{k}.json")))
        tr = [frames_all[p] for p in fd["train_pids"] if p in frames_all]
        ev = [frames_all[p] for p in fd["eval_pids"] if p in frames_all]
        print(f"=== fold {k}: train F on {len(tr)} frames ===", flush=True)
        Fm = train_F(tr, R, epochs=args.ef)
        c, l = validate_F(Fm, ev, R); corrs.append(c); l1s.append(l)
        print(f"  fold{k}: held-out corr(F(lidar),radar) {c:.3f}  L1 {l:.3f}", flush=True)
        if k == 0: fig_validate(Fm, ev, R, os.path.join(HERE, "eval_artifacts", "radar_forward_validate.png"))
    print(f"\n=== Phase 1: radar forward model — night {args.folds}-fold ===")
    print(f"  held-out corr(F(lidar), real radar): {np.mean(corrs):.3f}   L1 {np.mean(l1s):.3f}")
    print(f"  (corr >~0.5 and the synth figure resembling real radar -> F validated, proceed to Phase 2)")


# ==========================================================================================================
# ========================  temporal  (was radar_temporal.py)  =============================================
# ==========================================================================================================
# NOTE: defined before `rescorer` because the rescorer's build_records calls these via the RT.* alias.

RH = int(round((FMAX - FMIN) / CELL)); RW = int(round((LMAX - LMIN) / CELL))

def segments(pids):
    """contiguous pid runs (a fold's eval window may have 2)."""
    pids = sorted(pids); segs = [[pids[0]]]
    for p in pids[1:]:
        (segs[-1].append(p) if p - segs[-1][-1] <= 5 else segs.append([p]))
    return segs

def fold_dets_cam(k, frames):
    """per-frame full-curve CAMERA dets (canonical gated propose, fold-k heads) -> {pid: [(centre, score)]}, cached."""
    cp = os.path.join(OC.FOLD_DIR, f"cam_dets_fold{k}.pkl")
    if os.path.exists(cp): return pickle.load(open(cp, "rb"))
    os.environ.pop("LF_CAM_DIRECT", None)                                     # canonical gated D435+mono range
    import camera_detector as CD
    nets = CD.load_nets(os.path.join(OC.CKPT_DIR, f"fold{k}_camera.pt"))
    fd = json.load(open(os.path.join(OC.FOLD_DIR, f"fold{k}.json")))
    out = {}
    for pid in fd["eval_pids"]:
        if pid not in frames: continue
        out[pid] = [(np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]), float(p["score"]))
                    for p in CD.propose(frames[pid], nets) for b in [p["bev_box"]]]
    pickle.dump(out, open(cp, "wb")); return out

def fold_dets(k, frames):
    """per-frame full-decode radar dets for fold k's eval pids -> {pid: [(centre(2,), score)]}, cached."""
    import torch
    from voxel_detector import VoxelDetector, decode
    cp = os.path.join(OC.FOLD_DIR, f"radar_dets_fold{k}.pkl")
    if os.path.exists(cp): return pickle.load(open(cp, "rb"))
    ck = torch.load(os.path.join(OC.CKPT_DIR, f"fold{k}_detectors.pt"), map_location="cpu")
    m = VoxelDetector(in_ch=3); m.load_state_dict(ck["radar"]); m.eval()
    fd = json.load(open(os.path.join(OC.FOLD_DIR, f"fold{k}.json")))
    out = {}
    for pid in fd["eval_pids"]:
        if pid not in frames: continue
        with torch.no_grad(): o = m(torch.tensor(frames[pid]["radar_pts"]).float())
        pb, ps = decode(m, o, score_thr=0.05, topk=100, nms_thr=0.5)
        out[pid] = [(np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]), float(s)) for b, s in zip(pb, ps)]
    pickle.dump(out, open(cp, "wb")); return out

def track_segment(pids, dets, gate, alpha, max_miss=3):
    """-> per pid: list of (raw_centre, raw_score, smoothed_centre, hits, age, speed). Greedy gated association +
    constant-velocity exponential Kalman-lite."""
    tracks = []; out = {}
    for pid in pids:
        for t in tracks: t["pred"] = t["pos"] + t["vel"]                      # predict
        taken = set(); rows = []
        for c, s in sorted(dets.get(pid, []), key=lambda x: -x[1]):
            cand = [(float(np.hypot(*(c - t["pred"]))), i) for i, t in enumerate(tracks)
                    if i not in taken and float(np.hypot(*(c - t["pred"]))) <= gate]
            if cand:
                _, i = min(cand); taken.add(i); t = tracks[i]
                v_obs = c - t["pos"]; t["vel"] = (1 - alpha) * t["vel"] + alpha * v_obs
                t["pos"] = (1 - alpha) * t["pred"] + alpha * c
                t["hits"] += 1; t["age"] += 1; t["miss"] = 0
            else:
                t = dict(pos=c.copy(), vel=np.zeros(2), hits=1, age=1, miss=0, pred=c.copy(), ssum=0.0); tracks.append(t)
            t["ssum"] = t.get("ssum", 0.0) + s                                 # pooled raw-score evidence along the track
            rows.append((c, s, t["pos"].copy(), t["hits"], t["age"], float(np.hypot(*t["vel"])), t["ssum"] / t["hits"]))
        for i, t in enumerate(tracks):
            if i not in taken: t["miss"] += 1; t["age"] += 1
        tracks = [t for t in tracks if t["miss"] <= max_miss]
        out[pid] = rows
    return out

def occupancy(pids, dets, occ_r):
    """unsupervised static map: cluster det locations across the segment -> fraction-of-frames occupied."""
    locs = []                                                                  # [(centre, set(frames))]
    for pid in pids:
        for c, _ in dets.get(pid, []):
            for L in locs:
                if float(np.hypot(*(c - L[0]))) <= occ_r: L[1].add(pid); break
            else: locs.append((c.copy(), {pid}))
    n = len(pids)
    return [(c, len(fs) / n) for c, fs in locs], occ_r

def occ_at(occmap, c):
    locs, r = occmap
    for lc, f in locs:
        if float(np.hypot(*(c - lc))) <= r: return f
    return 0.0

def cmd_temporal():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", type=float, default=2.5); ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--w", type=float, default=0.8, help="track-support rescore weight: s' = s*((1-w) + w*hits/age)")
    ap.add_argument("--occhi", type=float, default=0.8); ap.add_argument("--occw", type=float, default=0.7)
    ap.add_argument("--vstat", type=float, default=0.15, help="speed (m/frame) below which a track counts as static")
    a = ap.parse_args()
    ds = data.variant("data_verified_night")
    print("[radar-temporal] loading frames ...", flush=True)
    frames = {f["pid"]: f for f in ds.load_frames()}
    gt = {pid: [(np.array([(u["box"][0] + u["box"][2]) / 2, (u["box"][1] + u["box"][3]) / 2]), u.get("label", "car"))
                for u in f["union_gt"]] for pid, f in frames.items()}
    VARIANTS = ["base", "mofn", "mofn+occ", "mofn+adj", "tmean", "tmean+adj"]
    res = {v: [] for v in VARIANTS}
    for k in range(OC.NFOLD):
        dets = fold_dets(k, frames); pids = sorted(dets)
        per_variant = {v: {} for v in VARIANTS}
        for seg in segments(pids):
            tr = track_segment(seg, dets, a.gate, a.alpha)
            occmap = occupancy(seg, dets, occ_r=1.0)
            for pid in seg:
                for v in VARIANTS: per_variant[v].setdefault(pid, [])
                for c, s, sm, hits, age, spd, smean in tr[pid]:
                    sup = hits / max(age, 1)                                   # track support in [0,1]
                    s_m = s * ((1 - a.w) + a.w * sup)
                    s_o = s_m * ((1 - a.occw) if (occ_at(occmap, c) > a.occhi and spd < a.vstat) else 1.0)
                    s_t = smean * ((1 - a.w) + a.w * min(hits, 3) / 3)         # pooled evidence x capped-hits confirm
                    per_variant["base"][pid].append((c, s))
                    per_variant["mofn"][pid].append((c, s_m))
                    per_variant["mofn+occ"][pid].append((c, s_o))
                    per_variant["mofn+adj"][pid].append((sm if hits >= 2 else c, s_m))
                    per_variant["tmean"][pid].append((c, s_t))
                    per_variant["tmean+adj"][pid].append((sm if hits >= 2 else c, s_t))
        for v in VARIANTS:
            pool = []; ng = 0; ntp = 0; nd = 0
            for pid in pids:
                g = gt[pid]; ng += len(g)
                flags, _ = OC._match(per_variant[v][pid], g)
                pool += [(s, t) for s, t, _ in flags]; ntp += sum(t for _, t, _ in flags); nd += len(flags)
            res[v].append(dict(ap=OC._voc(pool, ng), r=ntp / ng if ng else 0, p=ntp / nd if nd else 0))
        print(f"  fold{k}: " + "  ".join(f"{v} {res[v][-1]['ap']:.3f}" for v in VARIANTS), flush=True)
    print(f"\n=== RADAR temporal baseline — night 6-fold CV (gate {a.gate}, alpha {a.alpha}, w {a.w}, "
          f"occ>{a.occhi}*{a.occw}, vstat {a.vstat}) ===")
    print(f"  {'variant':10s} {'AP':>14s} {'R':>12s} {'P':>12s}")
    for v in VARIANTS:
        f_ = lambda key: f"{np.mean([r[key] for r in res[v]]):.3f} ±{np.std([r[key] for r in res[v]]):.3f}"
        print(f"  {v:10s} {f_('ap'):>14s} {f_('r'):>12s} {f_('p'):>12s}")
    print(f"  (refs: single-frame baseline 0.068 ±0.030 · oracle-drop 0.672 · oracle-adjust 0.839)", flush=True)


# RT.<name> references from the former radar_rescorer module now resolve to this module's temporal helpers.
RT = sys.modules.get(__name__) or sys.modules["__main__"]


# ==========================================================================================================
# ========================  rescorer  (was radar_rescorer.py)  =============================================
# ==========================================================================================================
# NOTE: `from voxel_detector import GRID, CELL` and FMIN/FMAX/LMIN/LMAX are already imported/defined above
# (identical), so only the rescorer-specific constants are added here.

PR = 5                                                                         # patch radius (cells) -> 11x11 (5.5 m)
NF = 7                                                                         # track-feature dim

class Rescorer(nn.Module):
    """11x11 patch CNN (+track feats) -> TP logit. Tiny on purpose (patch-CNN memory: capacity-saturated ~3K).
    in_ch: 1 (radar power | lidar height) or 2 (fusion: radar ⊕ lidar). nf: track-feature dim (7, or 10 fusion)."""
    def __init__(self, in_ch=1, nf=NF):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(in_ch, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))   # 1 divides any size (MPS-safe)
        self.head = nn.Sequential(nn.Linear(16 + nf, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, patch, feats):
        if patch.dim() == 3: patch = patch[:, None]
        z = self.conv(patch).flatten(1)
        return self.head(torch.cat([z, feats], 1)).squeeze(-1)

def build_records(frames, gt, sensor="radar", ds_name="data_verified_night"):
    """For every fold: tracker features + patch + oracle TP label per held-out detection.
    sensor='radar': radar dets + radar-BEV-power patch. sensor='camera': camera propose dets + LIDAR max-height
    patch (the camera has no BEV map of its own — its placement evidence is lidar, per the RGB-only principle).
    -> {fold: dict(pids, by_pid={pid: [(centre, smoothed, feats(NF), patch, y)]})}"""
    R = np.asarray(getattr(data.variant(ds_name), "RADAR_R", np.eye(4)), float)   # day has no RADAR_R -> identity (canonical)
    rast = {}
    def raster(pid):
        if pid not in rast:
            f = frames[pid]
            rr = np.log1p(np.maximum(FP.radar_raster(f["radar_bev"], f["fa"], f["la"], R), 0)).astype(np.float32)
            lr = np.maximum(FP.lidar_raster(f["lidar_pts"]), 0).astype(np.float32)
            rast[pid] = (rr, lr) if sensor == "fusion" else (lr,) if sensor == "camera" else (rr,)
        return rast[pid]
    def patch(pid, c):
        chans = raster(pid); px = int(round((c[0] - FMIN) / CELL)); py = int(round((c[1] - LMIN) / CELL))
        out = np.zeros((len(chans), 2 * PR + 1, 2 * PR + 1), np.float32)
        x0, x1 = max(0, px - PR), min(RH, px + PR + 1); y0, y1 = max(0, py - PR), min(RW, py + PR + 1)
        for ci, g in enumerate(chans):
            if x1 > x0 and y1 > y0: out[ci, x0 - px + PR:x1 - px + PR, y0 - py + PR:y1 - py + PR] = g[x0:x1, y0:y1]
            s = out[ci].std(); out[ci] = (out[ci] - out[ci].mean()) / (s if s > 1e-6 else 1.0)
        return out[0] if len(chans) == 1 else out
    folds = {}
    for k in range(OC.NFOLD):
        if sensor == "fusion":                                               # union pool: radar + camera dets per frame
            radD = RT.fold_dets(k, frames); camD = RT.fold_dets_cam(k, frames)
            dets = {}; srcmap = {}
            for pid in sorted(set(radD) | set(camD)):
                dets[pid] = list(radD.get(pid, [])) + list(camD.get(pid, []))
                sm = {}
                for tag, DD in ((0.0, radD.get(pid, [])), (1.0, camD.get(pid, []))):
                    for cc, ss in DD: sm[(round(float(cc[0]), 4), round(float(cc[1]), 4), round(float(ss), 6))] = tag
                srcmap[pid] = sm
        else:
            dets = (RT.fold_dets_cam if sensor == "camera" else RT.fold_dets)(k, frames); srcmap = None
        pids = sorted(dets); by_pid = {}
        for seg in RT.segments(pids):
            tr = RT.track_segment(seg, dets, gate=2.5, alpha=0.5)
            occ = RT.occupancy(seg, dets, occ_r=1.0)
            for pid in seg:
                rows = tr[pid]
                D = [(c, s) for c, s, *_ in rows]
                flags, _ = OC._match(D, gt[pid])                               # oracle labels, but D order != flags order
                lab = {}                                                        # score-sorted greedy -> map back by identity
                for (s, t, c) in flags: lab[(round(float(c[0]), 4), round(float(c[1]), 4), round(float(s), 6))] = t
                by_pid[pid] = []
                for c, s, sm, hits, age, spd, smean in rows:
                    key = (round(float(c[0]), 4), round(float(c[1]), 4), round(float(s), 6))
                    y = lab.get(key, 0)
                    fb = [s, smean, hits / max(age, 1), min(hits, 5) / 5.0, np.log1p(age), spd, RT.occ_at(occ, c)]
                    if srcmap is not None:                                     # fusion: cross-sensor evidence feats
                        is_cam = srcmap[pid].get(key, 0.0)
                        oth = [cc for cc, ss in dets[pid]
                               if srcmap[pid].get((round(float(cc[0]), 4), round(float(cc[1]), 4), round(float(ss), 6)), 0.0) != is_cam]
                        nd = min([float(np.hypot(*(c - o))) for o in oth], default=10.0)
                        fb += [is_cam, np.log1p(min(nd, 10.0)), min(sum(1 for o in oth if float(np.hypot(*(c - o))) <= 3.0), 5) / 5.0]
                    feats = np.array(fb, np.float32)
                    by_pid[pid].append((c, (sm if hits >= 2 else c), feats, patch(pid, c), y))
        folds[k] = dict(pids=pids, by_pid=by_pid)
        n = sum(len(v) for v in by_pid.values()); npos = sum(r[4] for v in by_pid.values() for r in v)
        print(f"  fold{k}: {n} dets ({npos} TP, {n-npos} FP)", flush=True)
    return folds

def cmd_rescorer():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--sensor", default="radar", choices=["radar", "camera", "fusion"])
    ap.add_argument("--dataset", default="data_verified_night", choices=["data_verified_night", "data_verified"])
    a = ap.parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    OC.set_dataset(a.dataset); ds = data.variant(a.dataset)
    print(f"[rescorer] loading frames ({a.dataset}) ...", flush=True)
    frames = {f["pid"]: f for f in ds.load_frames()}
    gt = {pid: [(np.array([(u["box"][0] + u["box"][2]) / 2, (u["box"][1] + u["box"][3]) / 2]), u.get("label", "car"))
                for u in f["union_gt"]] for pid, f in frames.items()}
    print("[rescorer] building track+patch records (all folds) ...", flush=True)
    folds = build_records(frames, gt, sensor=a.sensor, ds_name=a.dataset)
    res = {v: [] for v in ("learned", "learned+adj")}
    for k in range(OC.NFOLD):
        tr_recs = [r for j in range(OC.NFOLD) if j != k for v in folds[j]["by_pid"].values() for r in v]
        P = torch.tensor(np.stack([r[3] for r in tr_recs])); X = torch.tensor(np.stack([r[2] for r in tr_recs]))
        y = torch.tensor([float(r[4]) for r in tr_recs])
        mu, sd = X.mean(0), X.std(0).clamp(1e-3)                               # standardize feats on TRAIN stats
        X = (X - mu) / sd
        pw = torch.tensor([(len(y) - y.sum()) / y.sum().clamp(1)]).clamp(1, 30)
        aps = {v: [] for v in res}
        for seed in range(a.seeds):
            torch.manual_seed(seed)
            p0 = tr_recs[0][3]; m = Rescorer(in_ch=(p0.shape[0] if p0.ndim == 3 else 1), nf=len(tr_recs[0][2])).to(dev)
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            n = len(y); idx = np.arange(n)
            for ep in range(a.epochs):
                np.random.seed(seed * 100 + ep); np.random.shuffle(idx)
                for b in range(0, n, 4096):
                    j = idx[b:b + 4096]
                    logit = m(P[j].to(dev), X[j].to(dev))
                    loss = F.binary_cross_entropy_with_logits(logit, y[j].to(dev), pos_weight=pw.to(dev))
                    loss.backward(); opt.step(); opt.zero_grad()
            m.eval()
            dump = {}                                                          # pid -> [(pos, score)] for pooled re-aggregation
            for v in res:
                pool = []; ng = 0
                for pid in folds[k]["pids"]:
                    recs = folds[k]["by_pid"][pid]; g = gt[pid]; ng += len(g)
                    if recs:
                        Pe = torch.tensor(np.stack([r[3] for r in recs])).to(dev)
                        Xe = ((torch.tensor(np.stack([r[2] for r in recs])) - mu) / sd).to(dev)
                        with torch.no_grad(): sc = torch.sigmoid(m(Pe, Xe)).cpu().numpy()
                        D = [((recs[i][1] if v.endswith("adj") else recs[i][0]), float(sc[i])) for i in range(len(recs))]
                    else: D = []
                    if v == "learned": dump[pid] = D
                    flags, _ = OC._match(D, g); pool += [(s, t) for s, t, _ in flags]
                aps[v].append(OC._voc(pool, ng))
            dp = os.path.join(OC.FOLD_DIR, f"dump_rescorer_{a.sensor}_fold{k}.pkl")
            old = pickle.load(open(dp, "rb")) if os.path.exists(dp) else {}
            old[seed] = dump; pickle.dump(old, open(dp, "wb"))
        for v in res: res[v].append(float(np.mean(aps[v])))
        print(f"  fold{k}: learned {res['learned'][-1]:.3f}  learned+adj {res['learned+adj'][-1]:.3f}  "
              f"(train {len(y)} dets, {a.seeds} seeds)", flush=True)
    print(f"\n=== LEARNED track rescorer [{a.sensor}/{a.dataset}] — 6-fold CV ({a.seeds} seeds x {a.epochs} ep) ===")
    for v, rs in res.items():
        print(f"  {v:12s} AP {np.mean(rs):.3f} ±{np.std(rs):.3f}")
    print("  (ladder: single-frame 0.068 · classical tracker 0.093 · THIS · oracle-drop 0.672 / adjust 0.839)", flush=True)


# RR.<name> references from the former radar_rl module now resolve to this module's rescorer helpers (NF,
# build_records, etc.).
RR = sys.modules.get(__name__) or sys.modules["__main__"]


# ==========================================================================================================
# ========================  rl  (was radar_rl.py)  =========================================================
# ==========================================================================================================

NA = 19
DIRS = [np.array([np.cos(t), np.sin(t)]) for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
# AP-aligned rewards: full-curve AP barely punishes a low-ranked kept FP (-0.05) and barely rewards deleting junk
# (+0.02) -- so "keep" is the default for the AMBIENT TP-rate (keep EV > drop EV at p(TP) ~ 0.024 < ambient 0.037)
# and the policy must EARN its drops. The kill penalty applies per LOST GT, not per dropped det (see frame_reward).
R_TP, R_FP, R_KILL, R_CLEAN, C_MOVE = 1.0, -0.05, -1.0, 0.02, -0.02
RADIUS = OC.RADIUS

class Policy(nn.Module):
    def __init__(self, in_ch=1, nf=RR.NF):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(in_ch, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.trunk = nn.Sequential(nn.Linear(16 + nf, 64), nn.ReLU())
        self.pi = nn.Linear(64, NA); self.v = nn.Linear(64, 1)
    def forward(self, patch, feats):
        if patch.dim() == 3: patch = patch[:, None]
        z = self.trunk(torch.cat([self.conv(patch).flatten(1), feats], 1))
        return self.pi(z), self.v(z).squeeze(-1)

def peak_delta(patch):
    """offset (m) to the strongest cell within the patch (<=2.5 m) — the appearance-guided snap target.
    Multi-channel (fusion) patches use the channel MEAN (combined radar+lidar evidence)."""
    if patch.ndim == 3: patch = patch.mean(0)
    i = int(np.argmax(patch)); r, c = divmod(i, patch.shape[-1]); pr = patch.shape[0] // 2
    return np.array([(r - pr) * CELL, (c - pr) * CELL])

def act_pos(c, ai, pk):
    if ai <= 1: return c
    if ai == 2: return c + pk
    d = ai - 3; return c + DIRS[d % 8] * (1.0 if d < 8 else 2.0)

def frame_reward(order, acts, poss, gts):
    """COUNTERFACTUAL two-pass reward -> per-det reward (and TP flags).
    Pass 1: kept/moved dets consume GT greedily in ranking order (+R_TP / R_FP).
    Pass 2: a DROPPED det is punished (R_KILL) only if its GT ended UNCAPTURED by any kept det AND this is the
    highest-ranked dropped det that could have saved it — dropping a duplicate near an already-captured GT is a
    GOOD dedup action (R_CLEAN). Fixes the collapse mode where every dropped det near one car took the kill
    penalty (per-det instead of per-lost-GT), which made drop-all look optimal."""
    used = set(); rew = np.zeros(len(order), np.float32); tp = np.zeros(len(order), bool)
    for idx in order:                                                          # pass 1: kept dets
        a = acts[idx]
        if a == 0: continue
        p = poss[idx]
        cand = [(float(np.hypot(*(p - g))), j) for j, (g, lb) in enumerate(gts)
                if j not in used and float(np.hypot(*(p - g))) <= RADIUS.get(lb, 2.0)]
        if cand: used.add(min(cand)[1]); rew[idx] = R_TP + (C_MOVE if a >= 2 else 0.0); tp[idx] = True
        else: rew[idx] = R_FP + (C_MOVE if a >= 2 else 0.0)
    killed = set()
    for idx in order:                                                          # pass 2: dropped dets, counterfactual
        if acts[idx] != 0: continue
        p = poss[idx]
        cand = [(float(np.hypot(*(p - g))), j) for j, (g, lb) in enumerate(gts)
                if j not in used and j not in killed and float(np.hypot(*(p - g))) <= RADIUS.get(lb, 2.0)]
        if cand: killed.add(min(cand)[1]); rew[idx] = R_KILL                   # this drop LOST that GT
        else: rew[idx] = R_CLEAN                                               # junk or duplicate -> good drop
    return rew, tp

def dense_q_rewards(recs, acts, gts):
    """EXACT one-at-a-time counterfactual: r[i, a] = det i's two-pass reward with action a while the OTHER dets
    hold their current actions. Computable because GT makes training a perfect simulator — every action of every
    det gets a supervised target (the dense signal REINFORCE's rare move-sampling never delivers)."""
    n = len(recs); R = np.zeros((n, NA), np.float32)
    base_pos = [act_pos(recs[i][0], int(acts[i]), recs[i][5]) for i in range(n)]
    order = np.arange(n)
    for i in range(n):
        c = recs[i][0]
        if not any(float(np.hypot(*(c - g))) <= 5.0 for g, _ in gts):          # fast path: no GT reachable by any action
            R[i, 0] = R_CLEAN; R[i, 1] = R_FP; R[i, 2:] = R_FP + C_MOVE; continue
        for a in range(NA):
            acts2 = acts.copy(); acts2[i] = a
            poss = list(base_pos); poss[i] = act_pos(recs[i][0], a, recs[i][5])
            rew, _ = frame_reward(order, acts2, poss, gts)
            R[i, a] = rew[i]
    return R

def cmd_rl():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=300, help="MAX RL epochs; early-stops on reward plateau")
    ap.add_argument("--patience", type=int, default=30, help="early-stop: epochs without reward improvement")
    ap.add_argument("--warm", type=int, default=5); ap.add_argument("--ent", type=float, default=0.02)
    ap.add_argument("--fold", type=int, default=None, help="run a single fold (for parallel fold processes)")
    ap.add_argument("--batch", type=int, default=32, help="frames per policy-gradient step")
    ap.add_argument("--algo", default="q", choices=["q", "pg"], help="q = dense counterfactual Q (all-action supervision); pg = REINFORCE")
    ap.add_argument("--sensor", default="radar", choices=["radar", "camera", "fusion"])
    ap.add_argument("--dataset", default="data_verified_night", choices=["data_verified_night", "data_verified"])
    a = ap.parse_args()
    dev = torch.device("cpu")                                                  # tiny net: cpu beats mps per-batch overhead
    OC.set_dataset(a.dataset); ds = data.variant(a.dataset)
    print(f"[radar-rl] loading frames ({a.dataset}) ...", flush=True)
    frames = {f["pid"]: f for f in ds.load_frames()}
    gt = {pid: [(np.array([(u["box"][0] + u["box"][2]) / 2, (u["box"][1] + u["box"][3]) / 2]), u.get("label", "car"))
                for u in f["union_gt"]] for pid, f in frames.items()}
    print("[radar-rl] building track+patch records ...", flush=True)
    folds = RR.build_records(frames, gt, sensor=a.sensor, ds_name=a.dataset)                                       # (c, smoothed, feats, patch, oracle-y)
    for k in folds:                                                            # precompute per-det snap targets
        for pid, recs in folds[k]["by_pid"].items():
            folds[k]["by_pid"][pid] = [(c, sm, f_, p_, y, peak_delta(p_)) for c, sm, f_, p_, y in recs]
    res = []
    for k in range(OC.NFOLD):
        if a.fold is not None and k != a.fold: continue
        raw = [(pid, folds[j]["by_pid"][pid], gt[pid]) for j in range(OC.NFOLD) if j != k for pid in folds[j]["pids"]]
        allf = np.stack([r[2] for _, recs, _ in raw for r in recs])
        mu, sd = allf.mean(0), np.maximum(allf.std(0), 1e-3)
        def prep(recs):                                                        # tensors ONCE (the old loop re-stacked every epoch)
            P = torch.tensor(np.stack([r[3] for r in recs]))
            X = torch.tensor((np.stack([r[2] for r in recs]) - mu) / sd, dtype=torch.float32)
            return P, X
        TRF = [(pid, recs, g, *prep(recs)) for pid, recs, g in raw if recs]
        EVF = [(pid, folds[k]["by_pid"][pid], gt[pid], *prep(folds[k]["by_pid"][pid]))
               for pid in folds[k]["pids"] if folds[k]["by_pid"][pid]]
        ev_empty_gt = sum(len(gt[pid]) for pid in folds[k]["pids"] if not folds[k]["by_pid"][pid])
        fold_aps = []; stats = None
        for seed in range(a.seeds):
            torch.manual_seed(seed); np.random.seed(seed)
            r0 = TRF[0][1][0]; m = Policy(in_ch=(r0[3].shape[0] if r0[3].ndim == 3 else 1), nf=len(r0[2])).to(dev)
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            ally = torch.tensor([1 if r[4] else 0 for _, recs, _, _, _ in TRF for r in recs], dtype=torch.long)
            allP = torch.cat([P for *_, P, _ in TRF]); allX = torch.cat([X for *_, X in TRF])
            for ep in range(a.warm if a.algo == "pg" else 0):                  # warm start only for pg (q is dense from ep0)
                idx = torch.randperm(len(ally))
                for b in range(0, len(idx), 4096):
                    j = idx[b:b + 4096]; lg, _ = m(allP[j], allX[j])
                    F.cross_entropy(lg[:, :2], ally[j]).backward(); opt.step(); opt.zero_grad()
            best = -1e9; best_ep = -1; best_state = None
            for ep in range(a.epochs):
                order_f = np.random.permutation(len(TRF)); tot = 0.0; nfr = 0
                for bi in range(0, len(order_f), a.batch):
                    fs = [TRF[i] for i in order_f[bi:bi + a.batch]]
                    P = torch.cat([f[3] for f in fs]); X = torch.cat([f[4] for f in fs])
                    lg, val = m(P, X)                                           # ONE forward for the whole frame-batch
                    if a.algo == "q":                                           # dense counterfactual Q: every action supervised
                        acts_all = lg.argmax(1).detach().numpy()
                        Rt = np.zeros((len(P), NA), np.float32); o = 0
                        for pid, recs, g, Pf, Xf in fs:
                            n = len(recs); sl = slice(o, o + n)
                            Rt[sl] = dense_q_rewards(recs, acts_all[sl], g)
                            tot += float(Rt[sl][np.arange(n), acts_all[sl]].sum()); o += n; nfr += 1
                        F.mse_loss(lg, torch.tensor(Rt)).backward()             # logits head doubles as Q(s,·)
                        opt.step(); opt.zero_grad()
                        continue
                    dist = torch.distributions.Categorical(logits=lg)           # --algo pg: REINFORCE
                    acts = dist.sample(); keepp = (1.0 - torch.softmax(lg, 1)[:, 0]).detach().numpy()
                    rew = np.zeros(len(P), np.float32); o = 0
                    for pid, recs, g, Pf, Xf in fs:                             # per-frame reward on the slice
                        n = len(recs); sl = slice(o, o + n)
                        orderd = np.argsort(-keepp[sl])
                        poss = [act_pos(recs[i][0], int(acts[sl][i]), recs[i][5]) for i in range(n)]
                        rew[sl], _ = frame_reward(orderd, acts[sl].numpy(), poss, g)
                        o += n; nfr += 1
                    rt = torch.tensor(rew); adv = rt - val.detach()
                    adv = (adv - adv.mean()) / adv.std().clamp(1e-4)            # advantage normalisation
                    (-(dist.log_prob(acts) * adv).mean() + 0.5 * F.mse_loss(val, rt)
                     - a.ent * dist.entropy().mean()).backward()
                    opt.step(); opt.zero_grad(); tot += float(rew.sum())
                mr = tot / max(nfr, 1)
                if mr > best + 1e-3: best = mr; best_ep = ep; best_state = {kk: v.clone() for kk, v in m.state_dict().items()}
                if ep % 20 == 19: print(f"    fold{k} seed{seed} ep{ep} mean frame reward {mr:+.3f} (best {best:+.3f} @ep{best_ep})", flush=True)
                if ep - best_ep >= a.patience:
                    print(f"    fold{k} seed{seed} early-stop @ep{ep} (plateau since ep{best_ep}, best {best:+.3f})", flush=True); break
            if best_state is not None: m.load_state_dict(best_state)           # evaluate the best-reward policy
            # ---- frozen-policy eval on fold k (argmax, no GT) ----
            m.eval(); pool = []; ng = ev_empty_gt; act_ct = np.zeros(3); dump = {}
            for pid, recs, g, P, X in EVF:
                ng += len(g); D = []
                with torch.no_grad(): lg, _ = m(P, X)
                ai = lg.argmax(1).numpy()
                if a.algo == "q": sc = torch.sigmoid(lg[:, 1:].max(1).values - lg[:, 0]).numpy()   # margin best-keep vs drop
                else: sc = (1.0 - torch.softmax(lg, 1)[:, 0]).numpy()
                for i, r in enumerate(recs):
                    act_ct[0 if ai[i] == 0 else (1 if ai[i] == 1 else 2)] += 1
                    if ai[i] == 0: continue                                    # dropped
                    D.append((act_pos(r[0], int(ai[i]), r[5]), float(sc[i])))
                flags, _ = OC._match(D, g); pool += [(s, t) for s, t, _ in flags]
                dump[pid] = D
            import pickle as _pk
            dp = os.path.join(OC.FOLD_DIR, f"dump_{a.algo}_{a.sensor}_fold{k}.pkl")
            old = _pk.load(open(dp, "rb")) if os.path.exists(dp) else {}
            old[seed] = dump; _pk.dump(old, open(dp, "wb"))
            ap = OC._voc(pool, ng)
            fold_aps.append(0.0 if (np.isnan(ap) and ng > 0) else ap)          # empty det set with GT present = AP 0, not nan
            stats = act_ct / max(act_ct.sum(), 1)
            print(f"    fold{k} seed{seed}: AP {fold_aps[-1]:.3f}", flush=True)
        res.append(float(np.mean(fold_aps)))
        print(f"  fold{k}: RL AP {res[-1]:.3f} (seeds sd {np.std(fold_aps):.3f}; action mix drop/keep/move = "
              f"{stats[0]:.2f}/{stats[1]:.2f}/{stats[2]:.2f})", flush=True)
    tag = (f"fold {a.fold}" if a.fold is not None else "6-fold CV") + f" [{a.sensor}/{a.algo}/{a.dataset}]"
    print(f"\n=== RL adjuster — {tag} ({a.seeds} seeds, warm {a.warm} + <= {a.epochs} RL ep, patience {a.patience}) ===")
    print(f"  RL (drop/keep/move policy)  AP {np.mean(res):.3f} ±{np.std(res):.3f}")
    print("  (ladder: single-frame 0.068 · tracker 0.093 · supervised rescorer 0.157 · THIS · oracle 0.672/0.839)", flush=True)


# ==========================================================================================================
# ========================  dispatcher  ====================================================================
# ==========================================================================================================

if __name__ == "__main__":
    import sys
    _cmd = sys.argv.pop(1)   # remove subcommand so each function's own argparse/sys.argv still works
    {"forward": cmd_forward, "rescorer": cmd_rescorer, "rl": cmd_rl, "temporal": cmd_temporal}[_cmd]()
