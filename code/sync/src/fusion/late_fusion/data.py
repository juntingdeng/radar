"""Unified dataset BACKBONE for late_fusion -- ONE file replacing data_l2 + data_verified{,_night,_auto}.

Two layers live here:

  (1) the L2 API (verbatim from the old data_l2): load_frames(conditions=...), load_split() (reads
      split.json), apply_smoke, load_depth, _load_labels, _smoke_lib, _smoke, paths/constants. So
      `import data as data_l2` gives EVERYTHING data_l2 had (helpers + L2 dataset + split).

  (2) the verified variant namespaces (day / night / auto), built exactly as before as types.ModuleType
      objects with SEQ/RES/CAMJPG/VER/PCAP/META/GTQ/SPLIT/load_frames/load_split/write_split/_raw_gt/
      _lidar_points (+ night RADAR_R). Reach them by name via `variant(name)`.

Shared pure helpers (radar CFAR point extraction, GT boxing, provenance-union) are defined below at module level, so `data.radar_points` / `data._gt_for` / `data._union` etc. resolve
unchanged (identical to the old data_l2 re-exports).

variant(name) is the string-plugin resolver that replaces `importlib.import_module(<dataset name>)`:
  "data_verified"       (or "verified")       -> day
  "data_verified_night" (or "verified_night") -> night
  "data_verified_auto"  (or "verified_auto")  -> auto
  "data_l2" / "data" / anything else          -> this module (the L2 API)
The "data_" prefix is optional. See the per-variant / per-helper docstrings below for behaviour.

----- per-variant sources (unchanged from the original files) -----
  camera : camera_extracted/color/{cam_idx}.jpg       (BGR->RGB, same loader as camera_detector)
  lidar  : pcap scan {lidar_idx} via lib.lidar_io      (per-seq scan cache; night caches to an ISOLATED dir)
  radar  : <seq>_verify/radar/radar_{pid}.npz (bev,la,fa) -> radar_points (CFAR cells)
  GT     : day   = verified boxes (res/benchmark_v1/gt_queue_0508*/{queue_*.csv, verified_*.json})
           night = verified_0511_night330.json, CLIPPED to the detector grid (far headlight boxes dropped)
           auto  = benchmark_v1/labels/{train,val,test_clear}.json '0508_<pid>' via _gt_for/_union
"""
import os, sys, json, glob, csv, collections, types
import numpy as np
import boxes as BX

# Shared pure helpers (radar CFAR point extraction, GT boxing, provenance-union) -- inlined (was dataset_common.py).
CAM_PROV = {"yolo_camera_projection", "yolo_lidar_frustum"}
LR_PROV = {"lidar_radar_proposal", "glare_lidar", "glare_lidar_dense", "radar_doppler_rescue",
           "glare_moving", "glare_glare_dense"}


def _provenance(src):
    if src in CAM_PROV: return "cam"
    if src in LR_PROV:  return "lidarradar"
    return "verified"                                                    # test_glare_verified / unknown


def radar_points(bev, la, fa, excess_db=6.0, cap=3200, R=None):
    """Strong radar cells by PER-RANGE excess over the local ring floor (CFAR-style), NOT a global percentile.
    Radar power falls steeply with range and the global top-4% is owned by a few huge scatterers (walls), which
    starved both far AND near objects (measured: 44% of day GT boxes received ZERO cells). A cell is kept iff its
    power exceeds the median of its own 2 m radial ring by excess_db; the point's power feature = that excess,
    comparable across range. Cap swept on day GT: signal-in-box 0.70/0.78/0.87/0.94 at 400/800/1600/3200
    -> 3200 (~3.5% of the wedge; the old global-p96/cap-400 gave 0.56). -> (M,3) (fwd, lat, excess_dB).
    R (4x4 radar_to_lidar extrinsic, optional): if given, the kept cells' (fwd,lat) are transformed from the RADAR
    frame into the LIDAR frame so they align with the lidar-frame GT. The CFAR ring floor is still computed in the
    RADAR range (power falls with range from the radar, so that is correct); ONLY the output coordinates move."""
    b = np.nan_to_num(np.asarray(bev, float))
    FA, LA = np.meshgrid(np.asarray(fa, float), np.asarray(la, float), indexing="ij")
    rings = np.clip((np.hypot(FA, LA) / 2.0).astype(int), 0, 29)
    valid = b > 1e-6                                                     # inside the beamformed wedge
    floor = np.full_like(b, np.inf)
    gmed = np.median(b[valid]) if valid.any() else 0.0
    for r in range(30):
        m = valid & (rings == r)
        if m.any(): floor[rings == r] = np.median(b[m]) if m.sum() >= 20 else gmed
    exc = np.where(valid, b - floor, -np.inf)
    yy, xx = np.where(exc >= excess_db)
    if len(yy) == 0: return np.zeros((0, 3), np.float32)
    pw = exc[yy, xx]
    if len(yy) > cap:                                                    # keep the strongest excess
        k = np.argsort(pw)[::-1][:cap]; yy, xx, pw = yy[k], xx[k], pw[k]
    rf = np.asarray(fa, float)[yy]; rl = np.asarray(la, float)[xx]       # radar-frame (forward, lateral)
    if R is not None:                                                    # -> lidar frame (align with GT)
        R = np.asarray(R, float)
        rf, rl = (R[0, 0]*rf + R[0, 1]*rl + R[0, 3], R[1, 0]*rf + R[1, 1]*rl + R[1, 3])
    return np.stack([rf, rl, pw], 1).astype(np.float32)


def radar_points_bevtop(bev, la, fa, pct=1.0, R=None):
    """ALTERNATIVE radar point source: the top `pct` percent of BEV cells by RAW power (a global area threshold),
    NOT the per-range CFAR excess of radar_points. Keeps the strongest `pct`% of the wedge regardless of range, so
    near walls/scatterers dominate (the opposite bias to CFAR, which equalises across range). Feature = power minus
    the global valid-cell median (excess, ~comparable scale to CFAR). R warps (fwd,lat) into the lidar frame (align
    with GT), identical to radar_points. -> (M,3) (fwd, lat, excess)."""
    b = np.nan_to_num(np.asarray(bev, float)); fa = np.asarray(fa, float); la = np.asarray(la, float)
    valid = b > 1e-6
    if not valid.any(): return np.zeros((0, 3), np.float32)
    thr = np.percentile(b[valid], 100.0 - float(pct))                   # keep cells >= the (100-pct) percentile
    yy, xx = np.where(valid & (b >= thr))
    if len(yy) == 0: return np.zeros((0, 3), np.float32)
    pw = b[yy, xx] - np.median(b[valid])                                # excess over global median
    rf = fa[yy]; rl = la[xx]
    if R is not None:
        R = np.asarray(R, float)
        rf, rl = (R[0, 0]*rf + R[0, 1]*rl + R[0, 3], R[1, 0]*rf + R[1, 1]*rl + R[1, 3])
    return np.stack([rf, rl, pw], 1).astype(np.float32)


def _gt_for(sample_id, labels, fwd_lo=0.0, fwd_hi=50.0):
    """Full GT boxes for a frame -> list of dict(box, prov, fwd, lat, label). BEV box from forward/lateral."""
    out = []
    for b in labels.get(sample_id, []):
        if "forward" not in b or "lateral" not in b: continue
        fc = (b["forward"][0] + b["forward"][1]) / 2
        if not (fwd_lo <= fc <= fwd_hi): continue
        out.append(dict(box=BX.to_bev(b["forward"], b["lateral"]), prov=_provenance(b.get("source", "?")),
                        fwd=tuple(b["forward"]), lat=tuple(b["lateral"]), label=b.get("label", "car"),
                        bbox2d=b.get("bbox_xyxy")))                  # native 2D box (None for lidar/radar-raised)
    return out


def _union(gt, iou_thr=0.3):
    """Merge GT across provenance into real objects. -> list of dict(box, provs:set, members, label).
    label = majority class among the merged members (ties -> the seed/biggest member's class)."""
    if not gt: return []
    B = np.stack([g["box"] for g in gt]); used = np.zeros(len(gt), bool); groups = []
    order = np.argsort([(g["box"][2]-g["box"][0])*(g["box"][3]-g["box"][1]) for g in gt])[::-1]  # big first
    for i in order:
        if used[i]: continue
        ious = BX.iou_matrix(B[i:i+1], B)[0]; members = np.where((ious >= iou_thr) & (~used))[0]
        used[members] = True
        mb = B[members]; box = np.array([mb[:, 0].min(), mb[:, 1].min(), mb[:, 2].max(), mb[:, 3].max()])
        labs = [gt[m]["label"] for m in members]
        lab = max(set(labs), key=lambda l: (labs.count(l), l == gt[i]["label"]))
        nat = [gt[m]["bbox2d"] for m in members if gt[m].get("bbox2d")]
        bb2 = max(nat, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if nat else None   # native 2D box, if any member has one
        groups.append(dict(box=box, provs=set(gt[m]["prov"] for m in members), members=[int(m) for m in members],
                           label=lab, bbox2d=bb2))
    return groups


HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))      # late_fusion/fusion/src/sync -> .../code
RL_ENV = os.path.expanduser("~/.cache/ti_setup_frames/rl_env")
NCACHE = os.path.expanduser("~/.cache/ti_setup_frames/lidar_scan_cache")
DCACHE = os.path.expanduser("~/.cache/ti_setup_frames/day08_lidar")
LABELS = os.path.join(CODE, "sync", "res", "benchmark_v1", "labels")
CAM_EXTRACT = {  # extracted camera dirs (for depth-lift later); local copies
    "2026.05.11": os.path.expanduser("~/CMU/Research/mobile_data_local/2026.05.11/camera_extracted"),
    "2026.05.08": os.path.expanduser("~/CMU/Research/mobile_data_local/2026.05.08/camera_extracted"),
}


# ====================================================================================================
# L2 API -- verbatim from the old data_l2 (load_frames / load_split + smoke + depth + labels).
# `import data as data_l2` gives EVERYTHING data_l2 had.
# ====================================================================================================
def load_split():
    """Canonical scene split -- the SINGLE source of truth (late_fusion/split.json). Returns the set of TRAIN pids;
    a scene (pid) not in it is TEST. Every trainer and eval must read this, never a checkpoint/pkl copy."""
    return set(json.load(open(os.path.join(HERE, "split.json")))["train_pids"])


def _load_labels():
    lab = {}
    for f in ["train", "val", "test_clear", "test_glare", "test_glare_verified"]:
        p = os.path.join(LABELS, f + ".json")
        if os.path.exists(p):
            for k, v in json.load(open(p)).items():
                lab.setdefault(k, []).extend(v)
    return lab


# ---------------- day_smoke: composite the corrected 10.15 smoke layers onto clean 05.08 frames ----------------
# Same calibrated recipe as rl_modality/build_env_multi.py (camera alpha/airlight matte, lidar beam-exact occlusion
# + transplanted backscatter via reconstruct_smoke._lidar_apply, radar BEV weighted delta), same deterministic layer
# pick (i*5 % len(lib)), so the two pipelines see the SAME degraded frames. Layers are real measured smoke.
_smoke = {}
def _smoke_lib():
    if not _smoke:
        import sys
        sys.path.insert(0, os.path.join(CODE, "sync", "res", "2026.10.15"))
        import reconstruct_smoke as RS
        L = np.load(os.path.join(RL_ENV, "smoke_library_corrected.npz"), allow_pickle=True)
        _smoke.update(RS=RS, lib=list(L["lib"]), clean_bev=np.nan_to_num(L["clean_bev"].astype(float)),
                      Blum=float(np.percentile(L["clean_cam"].astype(float).mean(2), 50)))
    return _smoke


def apply_smoke(i, cam, lid, bev, gt):
    """Degrade a clean day frame (cam uint8 (480,640,3), lid (N,3), bev (301,601)) with the i-th smoke layer.
    GT is only used to mirror the layer onto the object side (image-left objects <-> mean GT lateral > 0)."""
    S = _smoke_lib(); lay = S["lib"][(i * 5) % len(S["lib"])]
    ratio = float(np.percentile(cam.astype(float).mean(2), 50)) / S["Blum"]
    lats = [(g["lat"][0] + g["lat"][1]) / 2 for g in gt]
    flip = bool(lats and np.mean(lats) > 0)                          # lat>0 projects image-left (lat ~ -X_cam)
    a = lay["alpha"].astype(float); Af = lay["airlight"].astype(float) * ratio
    bs = lay["backscatter"].astype(float).copy()
    w = lay["bev_w"].astype(float); d = np.nan_to_num(lay["bev_smoke"].astype(float)) - S["clean_bev"]
    if flip:
        a = a[:, ::-1]; Af = Af[:, ::-1]; bs[:, 1] *= -1; w = w[:, ::-1]; d = d[:, ::-1]
    cam_s = np.clip(cam.astype(float) * (1 - a[..., None]) + Af * a[..., None], 0, 255).astype(np.uint8)
    lid_s = S["RS"]._lidar_apply(lid.astype(float), bs).astype(np.float32)
    bev_s = bev + w * np.clip(d, 0, None)
    return cam_s, lid_s, bev_s


def load_depth(seq, cam_idx):
    """On-demand depth frame (H,W) uint16 mm from the extracted dir, or None."""
    import cv2
    p = os.path.join(CAM_EXTRACT.get(seq, ""), "depth", f"{int(cam_idx):06d}.png")
    if not os.path.exists(p): return None
    return cv2.imread(p, cv2.IMREAD_UNCHANGED)


def load_frames(conditions=("night_clean", "night_glare", "day_clean", "day_smoke")):
    labels = _load_labels()
    seq_of = {"night_clean": "2026.05.11", "night_glare": "2026.05.11", "day_clean": "2026.05.08", "day_smoke": "2026.05.08"}
    srcs = {"night_clean": ("scenes50.npz", NCACHE), "night_glare": ("glare.npz", NCACHE),
            "day_clean": ("day.npz", DCACHE), "day_smoke": ("day.npz", DCACHE)}
    frames = []
    for cls in conditions:
        npz, lcache = srcs[cls]; seq = seq_of[cls]
        S = np.load(os.path.join(RL_ENV, npz), allow_pickle=True)
        meta = json.loads(str(S["meta"])); la, fa = S["la"], S["fa"]
        for i, mt in enumerate(meta):
            cam = S["cams"][i].astype(np.uint8)
            if cam.max() == 0: continue
            lp = os.path.join(lcache, f"l_{mt['lidar_idx']}.npy")
            if not os.path.exists(lp): continue
            lid = np.load(lp).astype(np.float32)
            bev = np.nan_to_num(S["bevs"][i].astype(float))
            sid = f"{seq[5:7]}{seq[8:10]}_{mt['pid']:06d}"               # 2026.05.11 -> 0511_013890
            gt = _gt_for(sid, labels)
            if cls == "day_smoke":
                cam, lid, bev = apply_smoke(i, cam, lid, bev, gt)
            if lid.shape[1] == 3:                                        # x,y,z -> add dummy intensity
                lid = np.concatenate([lid, np.ones((len(lid), 1), np.float32)], 1)
            frames.append(dict(fid=f"{cls}:{mt['pid']}", cls=cls, seq=seq, pid=int(mt["pid"]),
                               cam_idx=int(mt.get("cam_idx", -1)), cam=cam, lidar_pts=lid,
                               radar_bev=bev, radar_pts=radar_points(bev, la, fa), la=la, fa=fa,
                               gt=gt, union_gt=_union(gt)))
    return frames


# ====================================================================================================
# VERIFIED variant backbone -- ONE logic path for day / night / auto; each a drop-in for the L2 API
# (same load_frames / load_split interface), differing only in source paths + GT + radar input.
#
# Each variant namespace exposes every attribute consumers touch (grepped across the package):
#   SEQ, RES, CAMJPG, VER, PCAP, META, GTQ, SPLIT, load_frames, load_split, write_split, _raw_gt,
#   _lidar_points   (+ night: RADAR_R).
# ====================================================================================================
SYNC = os.path.join(CODE, "sync")
GTQ = os.path.join(SYNC, "res", "benchmark_v1")                       # benchmark root (day GT + auto labels)
sys.path.insert(0, HERE)                                              # voxel_detector lives beside this file
sys.path.insert(0, os.path.join(SYNC, "src"))                         # `lib.lidar_io`
sys.path.insert(0, os.path.join(SYNC, "src", "camera_projection"))   # `yolo_to_lidar._lidar_points_at`


# ---------------------------------------------------------------------------------------------------
# Shared loader -- parameterised by a per-variant config object; every variant runs the SAME code path.
# ---------------------------------------------------------------------------------------------------
def _lidar_points_impl(cfg, pid, lidar_idx):
    """pid != lidar_idx, so cache strictly on the SYNCED lidar index (l_{pid} would load a temporally
    offset wrong scan -- original bug fix). Night writes the scan back to its ISOLATED cache dir; day does not."""
    p = f"{cfg.LSC}/l_{int(lidar_idx)}.npy"
    if os.path.exists(p):
        a = np.load(p).astype(np.float32)
        return a if a.shape[1] == 4 else np.concatenate([a, np.ones((len(a), 1), np.float32)], 1)
    if cfg._src is None:
        from lib.lidar_io import open_pcap_scan_source, sensor_info_from_source
        print(f"  [{cfg.name}] opening lidar pcap (index)...", flush=True)
        cfg._src = open_pcap_scan_source(cfg.PCAP, cfg.META, index=True)
        cfg._info = sensor_info_from_source(cfg._src)
    from yolo_to_lidar import _lidar_points_at
    xyz = _lidar_points_at(cfg._src, cfg._info, int(lidar_idx)).astype(np.float32)
    out = np.concatenate([xyz, np.ones((len(xyz), 1), np.float32)], 1)
    if cfg.cache_lidar:
        os.makedirs(cfg.LSC, exist_ok=True)
        np.save(p, out)                                               # cache for repeat runs (night-isolated dir)
    return out


def _queued_pids(cfg):
    """DAY-style queue pids from the gt_queue_0508* CSVs (used by the day/auto split builder + _raw_gt)."""
    q = set()
    for f in glob.glob(os.path.join(cfg.GTQ, "gt_queue_0508*", "queue*.csv")):
        q |= {int(r["pair_idx"]) for r in csv.DictReader(open(f))}
    return sorted(q)


def _raw_gt_day(cfg):
    """DAY: pid -> list of raw GT box dicts. [] for the reviewed-empty frames (kept as negatives)."""
    raw = collections.defaultdict(list)
    for f in glob.glob(os.path.join(cfg.GTQ, "gt_queue_0508*", "verified*.json")):
        if "bak" in f: continue
        for k, boxes in json.load(open(f))["objects"].items():
            raw[int(k)].extend(boxes)
    gt = {}
    for pid in _queued_pids(cfg):
        g = []
        for b in raw.get(pid, []):
            if "forward" not in b or "lateral" not in b: continue
            g.append(dict(box=BX.to_bev(b["forward"], b["lateral"]), prov="verified",
                          label=b.get("label", "car"), bbox2d=b.get("bbox_xyxy")))
        gt[pid] = g
    return gt


def _raw_gt_night(cfg):
    """NIGHT: pid -> raw GT boxes, CLIPPED to the detector grid (box CENTRE inside [0,32]x[-16,16],
    matching evaluate.py's fc/lc). [] for reviewed-empty frames (kept as negatives)."""
    d = json.load(open(cfg.SPLIT))
    pids = sorted(d["train_pids"] + d["eval_pids"])
    raw = json.load(open(cfg.ANN))["objects"]
    fmin, fmax, lmin, lmax = cfg.GRID
    gt = {}; nclip = 0
    for pid in pids:
        g = []
        for b in raw.get(str(pid), []):
            if "forward" not in b or "lateral" not in b: continue
            fc = (b["forward"][0] + b["forward"][1]) / 2.0
            lc = (b["lateral"][0] + b["lateral"][1]) / 2.0
            if not ((fmin <= fc <= fmax) and (lmin <= lc <= lmax)):
                nclip += 1; continue                                 # drop GT outside the detector grid
            g.append(dict(box=BX.to_bev(b["forward"], b["lateral"]), prov="verified",
                          label=b.get("label", "car"), bbox2d=b.get("bbox_xyxy")))
        gt[pid] = g
    if nclip:
        print(f"  [{cfg.name}] clipped {nclip} GT box(es) with centre outside grid {cfg.GRID}", flush=True)
    return gt


def _load_frames(cfg, conditions=None):
    """-> list of frame dicts in the L2 format (conditions ignored; all frames cls=cfg.cls).
    AUTO post-processing (GT swap to the benchmark auto-labels) is applied via cfg.post if set."""
    import cv2
    rows = {int(r["pair_idx"]): r for r in csv.DictReader(open(os.path.join(cfg.RES, "camera_sync_pairs.csv")))}
    gt = cfg._raw_gt(); frames = []
    for i, pid in enumerate(sorted(gt)):
        r = rows.get(pid)
        if not r: continue
        ci = int(r["camera_color_idx"])
        fp = f"{cfg.CAMJPG}/{ci:06d}.jpg"; img = cv2.imread(fp)
        if img is None: continue
        cam = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        lid = cfg._lidar_points(pid, r["lidar_idx"])
        z = np.load(f"{cfg.VER}/radar/radar_{pid}.npz")
        bev = np.nan_to_num(z["bev"].astype(float)); fa = np.asarray(z["fa"]); la = np.asarray(z["la"])
        frames.append(dict(fid=f"ver:{pid}", cls=cfg.cls, seq=cfg.SEQ, pid=int(pid), cam_idx=ci, cam=cam,
                           lidar_pts=lid, radar_bev=bev, radar_pts=cfg._radar_pts(bev, la, fa, pid),
                           la=la, fa=fa, gt=gt[pid], union_gt=_union(gt[pid])))
        if i % 50 == 0: print(f"  [{cfg.name}] {i+1}/{len(gt)} frames", flush=True)
    if cfg.post is not None:
        frames = cfg.post(frames)
    return frames


def _write_split_day(cfg, gap=50, n_eval=100, seed=0):
    """Group pids into windows (consecutive pairs <= gap apart); fill the EVAL set first with WHOLE windows
    until ~n_eval (overshoots to a window boundary), TRAIN = the rest. Clean partition (train + eval = all,
    no temporal leakage). Eval-windows-first ordering matches the original split so results reproduce."""
    pids = _queued_pids(cfg); segs = [[pids[0]]]
    for p in pids[1:]:
        (segs[-1].append(p) if p - segs[-1][-1] <= gap else segs.append([p]))
    rng = np.random.default_rng(seed); idx = list(rng.permutation(len(segs)))
    ev = set(); k = 0
    while k < len(idx) and len(ev) < n_eval:
        ev |= set(segs[idx[k]]); k += 1
    tr = set(p for p in pids if p not in ev)        # train = the rest (absorbs any leftover windows; no "unused")
    json.dump(dict(note="window-disjoint split of the 330 verified-day frames; whole capture windows "
                        "(consecutive pairs <= gap) go entirely to train or eval -> no temporal leakage. "
                        "EVAL windows are picked first (reproduces the original split); train = the rest.",
                   gap=gap, seed=seed, n_segments=len(segs), n_train=len(tr), n_eval=len(ev),
                   train_pids=sorted(tr), eval_pids=sorted(ev)),
              open(cfg.SPLIT, "w"), indent=1)
    return tr, ev


def _load_split_day(cfg):
    """Window-disjoint train pids (materialised to split_verified.json on first use)."""
    if not os.path.exists(cfg.SPLIT):
        _write_split_day(cfg)
    return set(json.load(open(cfg.SPLIT))["train_pids"])


def _load_split_night(cfg):
    """Window-disjoint train pids (split_verified_night.json was materialised from the user-chosen ranges;
    this loader never rewrites it)."""
    return set(json.load(open(cfg.SPLIT))["train_pids"])


# ---------------------------------------------------------------------------------------------------
# NIGHT radar-input switch (LF_RADAR_PTS = cfar | bevtopN | tempcfarW). Unsupervised (raw radar only,
# no GT) -> leakage-safe across CV folds. See radar_points / radar_points_bevtop for cfar/bevtop.
#   cfar     (default) -- per-range CFAR excess over the local ring floor.
#   bevtopN            -- top-N% of BEV cells by raw power.
#   tempcfarW          -- TEMPORAL background masking (window +/-W frames, default W=8): the scene is
#                         exactly static frame-to-frame (phase shift 0.0), so per BEV cell the static
#                         clutter has a high temporal median while a moving car is transient; background =
#                         per-cell median over the local window, foreground = current - background, cells
#                         whose foreground excess >= EXC dB become points (a temporal CFAR subtracting
#                         persistent clutter). 6-fold CV: radar-voxel AP 0.106->0.186 (precision 0.10->0.16).
# ---------------------------------------------------------------------------------------------------
_TEMP_EXC = 6.0; _TEMP_CAP = 3200


def _make_night_radar(cfg):
    """Return a radar-point function f(bev, la, fa, pid) honouring LF_RADAR_PTS, closed over cfg.RADAR_R."""
    mode = os.environ.get("LF_RADAR_PTS", "cfar").lower()
    R = cfg.RADAR_R
    bev_cache = {}

    def _load_bev(pid):
        if pid not in bev_cache:
            fp = f"{cfg.VER}/radar/radar_{pid}.npz"
            bev_cache[pid] = np.nan_to_num(np.load(fp)["bev"].astype(float)) if os.path.exists(fp) else None
        return bev_cache[pid]

    def _tempcfar(bev, la, fa, pid, W):
        frames = [b for p in range(pid - W, pid + W + 1)
                  if (b := _load_bev(p)) is not None and b.shape == bev.shape]
        if len(frames) < 5:                                          # not enough window history -> plain CFAR
            return radar_points(bev, la, fa, R=R)
        fg = bev - np.median(np.stack(frames, 0), 0)                 # foreground = current - static-clutter background
        yy, xx = np.where((bev > 1e-6) & (fg >= _TEMP_EXC))          # within the wedge, transient excess over baseline
        if len(yy) == 0: return np.zeros((0, 3), np.float32)
        pw = fg[yy, xx]
        if len(yy) > _TEMP_CAP:
            k = np.argsort(pw)[::-1][:_TEMP_CAP]; yy, xx, pw = yy[k], xx[k], pw[k]
        rf = np.asarray(fa, float)[yy]; rl = np.asarray(la, float)[xx]; Rm = np.asarray(R, float)
        rf, rl = Rm[0, 0]*rf + Rm[0, 1]*rl + Rm[0, 3], Rm[1, 0]*rf + Rm[1, 1]*rl + Rm[1, 3]   # radar -> lidar frame
        return np.stack([rf, rl, pw], 1).astype(np.float32)

    if mode.startswith("tempcfar"):
        W = int(mode[len("tempcfar"):] or "8")
        return lambda bev, la, fa, pid: _tempcfar(bev, la, fa, pid, W)
    if mode.startswith("bevtop"):
        pct = float(mode[len("bevtop"):] or "1")
        return lambda bev, la, fa, pid: radar_points_bevtop(bev, la, fa, pct=pct, R=R)
    return lambda bev, la, fa, pid: radar_points(bev, la, fa, R=R)


# ---------------------------------------------------------------------------------------------------
# AUTO GT swap -- replace each day frame's gt/union_gt with the benchmark_v1 auto-labels (same pids/sensors).
# ---------------------------------------------------------------------------------------------------
def _make_auto_post(cfg):
    """Return a post-processor that swaps verified GT -> benchmark auto-labels ('0508_<pid>')."""
    auto = {}

    def _auto_labels():
        if not auto:
            for lf in ("train.json", "val.json", "test_clear.json"):
                objs = json.load(open(os.path.join(cfg.GTQ, "labels", lf)))
                objs = objs.get("objects", objs)
                for k, v in objs.items():
                    if k.startswith("0508_"):
                        auto[k] = v
        return auto

    def post(frames):
        lab = _auto_labels(); kept = []
        for f in frames:
            gt = _gt_for(f"0508_{f['pid']:06d}", lab)                # auto boxes, same provenance+range as L2
            f["gt"] = gt
            f["union_gt"] = _union(gt)
            f["cls"] = cfg.cls
            kept.append(f)
        nobj = sum(len(f["union_gt"]) for f in kept)
        print(f"  [{cfg.name}] {len(kept)} frames, AUTO union-GT objects {nobj}")
        return kept

    return post


# ---------------------------------------------------------------------------------------------------
# Build the three variant namespaces. Each is a real module object with all attributes bound, so
# consumers see a normal module (exactly as the old data_verified{,_night,_auto} modules did).
# ---------------------------------------------------------------------------------------------------
def _build_variant(name, seq, res_sub, camjpg_seq, pcap, meta, ver_sub, lsc_sub,
                   cls, raw_gt_fn, split_fn, write_split_fn, split_path,
                   cache_lidar, radar_fn, post_fn, ann=None, grid=None, radar_r=None):
    m = types.ModuleType(name)
    m.name = name
    m.SEQ = seq
    m.RES = os.path.join(SYNC, "res", *res_sub)
    m.CAMJPG = os.path.expanduser(f"~/CMU/Research/mobile_data_local/{camjpg_seq}/camera_extracted/color")
    m.PCAP = os.path.expanduser(pcap)
    m.META = os.path.expanduser(meta)
    m.VER = os.path.expanduser(f"~/.cache/ti_setup_frames/{ver_sub}")
    m.LSC = os.path.expanduser(f"~/.cache/ti_setup_frames/{lsc_sub}")
    m.GTQ = GTQ
    m.SPLIT = split_path
    m.cls = cls
    m.cache_lidar = cache_lidar
    m.ANN = ann
    m.GRID = grid
    m._src = m._info = None
    if radar_r is not None:
        m.RADAR_R = radar_r
    # bind per-variant radar point source (day/auto = plain CFAR; night = LF_RADAR_PTS switch)
    m._radar_pts = radar_fn(m) if radar_fn is _make_night_radar else radar_fn
    m.post = (post_fn(m) if post_fn is _make_auto_post else post_fn)
    # bind the shared loaders to this cfg
    m._raw_gt = (lambda _m=m: raw_gt_fn(_m)) if raw_gt_fn.__code__.co_argcount == 1 else raw_gt_fn
    m._lidar_points = lambda pid, lidar_idx, _m=m: _lidar_points_impl(_m, pid, lidar_idx)
    m.load_frames = lambda conditions=None, _m=m: _load_frames(_m, conditions)
    m.load_split = lambda _m=m: split_fn(_m)
    if write_split_fn is not None:
        m.write_split = lambda gap=50, n_eval=100, seed=0, _m=m: write_split_fn(_m, gap=gap, n_eval=n_eval, seed=seed)
    return m


_DAY_PCAP = "~/CMU/Research/mobile_data_local/2026.05.08/lidar/2026058_1734_47_OS-0-128_122519000479-001.pcap"
_DAY_META = "~/CMU/Research/mobile_data_local/2026.05.08/lidar/2026058_1734_47_OS-0-128_122519000479.json"
_NIGHT_PCAP = "~/CMU/Research/mobile_data_local/2026.05.11/lidar/20260511_2137_35_OS-0-128_122519000479.pcap"
_NIGHT_META = "~/CMU/Research/mobile_data_local/2026.05.11/lidar/20260511_2137_35_OS-0-128_122519000479.json"

# ---------- day ----------
day = _build_variant(
    name="data_verified", seq="2026.05.08", res_sub=("2026.05.08", "17-34-27"),
    camjpg_seq="2026.05.08", pcap=_DAY_PCAP, meta=_DAY_META,
    ver_sub="day0508_verify", lsc_sub="lidar_scan_cache", cls="day_verified",
    raw_gt_fn=_raw_gt_day, split_fn=_load_split_day, write_split_fn=_write_split_day,
    split_path=os.environ.get("LF_DAY_SPLIT") or os.path.join(HERE, "split_verified.json"),   # env override for CV folds
    cache_lidar=False, radar_fn=(lambda bev, la, fa, pid: radar_points(bev, la, fa)),
    post_fn=None)

# ---------- night ----------
from voxel_detector import GRID                                       # (fmin, fmax, lmin, lmax)
sys.path.insert(0, os.path.join(SYNC, "src", "calibration"))          # extrinsic_io (same resolver edit_labels uses)
from extrinsic_io import get_extrinsic                                # noqa: E402
_NIGHT_RES = os.path.join(SYNC, "res", "2026.05.11", "21.37.07")
# EXACT radar->lidar the label editor used for the panel warp: get_extrinsic prefers radar_to_lidar_auto over the
# hand-picked radar_to_lidar (0511: auto = -4.4 deg, hand = +15.1 deg -- opposite). GT was labelled against THIS.
_NIGHT_RADAR_R = get_extrinsic(json.load(open(os.path.join(_NIGHT_RES, "calibration.json"))), "radar_to_lidar")[0]
night = _build_variant(
    name="data_verified_night", seq="2026.05.11", res_sub=("2026.05.11", "21.37.07"),
    camjpg_seq="2026.05.11", pcap=_NIGHT_PCAP, meta=_NIGHT_META,
    ver_sub="night0511_verify", lsc_sub="lidar_scan_cache_0511", cls="night_verified",   # NIGHT-only: l_{idx} would collide w/ day
    raw_gt_fn=_raw_gt_night, split_fn=_load_split_night, write_split_fn=None,
    split_path=os.environ.get("LF_NIGHT_SPLIT") or os.path.join(HERE, "split_verified_night.json"),  # env override for CV folds
    cache_lidar=True, radar_fn=_make_night_radar, post_fn=None,
    ann=os.path.join(SYNC, "res", "benchmark_v1", "gt_queue", "verified_0511_night330.json"),
    grid=GRID, radar_r=_NIGHT_RADAR_R)

# ---------- auto ----------  (SAME day frames + split; GT swapped to benchmark_v1 auto-labels)
auto = _build_variant(
    name="data_verified_auto", seq="2026.05.08", res_sub=("2026.05.08", "17-34-27"),
    camjpg_seq="2026.05.08", pcap=_DAY_PCAP, meta=_DAY_META,
    ver_sub="day0508_verify", lsc_sub="lidar_scan_cache", cls="day_auto",
    raw_gt_fn=_raw_gt_day, split_fn=_load_split_day, write_split_fn=_write_split_day,
    split_path=os.environ.get("LF_DAY_SPLIT") or os.path.join(HERE, "split_verified.json"),   # reuse split_verified.json (identical 210/120)
    cache_lidar=False, radar_fn=(lambda bev, la, fa, pid: radar_points(bev, la, fa)),
    post_fn=_make_auto_post)


# ====================================================================================================
# variant(name): string-plugin resolver replacing importlib.import_module(<dataset name>).
# ====================================================================================================
_VARIANTS = {"data_verified": day, "verified": day,
             "data_verified_night": night, "verified_night": night,
             "data_verified_auto": auto, "verified_auto": auto}


def variant(name):
    """Resolve a dataset name to its module/namespace.
      data_verified / verified            -> day
      data_verified_night / verified_night-> night
      data_verified_auto / verified_auto  -> auto
      data_l2 / data / None / unknown     -> this module (the L2 API; legacy importlib.import_module("data_l2"))
    The 'data_' prefix is optional (tolerated)."""
    if name is None:
        return sys.modules[__name__]
    key = str(name)
    v = _VARIANTS.get(key) or _VARIANTS.get("data_" + key)
    return v if v is not None else sys.modules[__name__]


if __name__ == "__main__":
    import collections as _c
    fr = load_frames()
    print(f"L2 frames: {len(fr)}  by condition: {dict(_c.Counter(f['cls'] for f in fr))}  split {len(load_split())}")
    for nm in ("data_verified", "data_verified_night", "data_verified_auto"):
        v = variant(nm)
        print(f"{nm}: SEQ {v.SEQ}  frames {len(v.load_frames())}")
