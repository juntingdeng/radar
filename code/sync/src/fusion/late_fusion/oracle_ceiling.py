"""ORACLE CEILING for the temporal keep/drop/adjust pipeline — canonical night 6-fold window-CV, camera + radar.

Question: if a temporal agent judged every single-frame detection PERFECTLY (TP -> keep, FP -> drop, near-miss ->
adjust), what AP would the current detectors reach? This brackets the maximum payoff of any temporal-refinement
agent BEFORE building one.

Math: with all FPs dropped, every retained det is a TP -> precision 1 at every rank -> AP == full-decode recall.
So  oracle-DROP AP  = the detector's recall ceiling, and  oracle-ADJUST AP  additionally converts FPs within
ADJ_R (5 m) of an unmatched GT into TPs (the best any "move the box next frame" action could do).

Canonical pieces reused (nothing re-implemented): fold trainers are the SHIPPED CLIs run per fold via
LF_NIGHT_SPLIT (camera_detector.py --dataset data_verified_night mixed ; train_detectors.py --dataset
data_verified_night radar); camera eval dets = CD.load_nets + CD.propose (full-curve emit 0.05, gated D435+mono
range); radar eval dets = VoxelDetector + decode(score_thr=0.05, topk=100, nms 0.5) exactly as evaluate.py bev.
BEV TP = centre distance <= RADIUS[gt label] (2 m cars / 1 m person), greedy by score — the canonical matcher.

CLI:
  python oracle_ceiling.py folds              # build eval_artifacts/cvfolds/fold{0..5}.json (window-disjoint, gap>=50)
  python oracle_ceiling.py train [k]          # train fold k (or all) via the canonical CLIs; stash ckpts in checkpoints/cvfolds/
  python oracle_ceiling.py measure            # per-fold baseline AP | oracle-drop AP | oracle-adjust AP -> table
"""
import os, sys, json, glob, shutil, subprocess, data
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
FOLD_DIR = os.path.join(HERE, "eval_artifacts", "cvfolds")
CKPT_DIR = os.path.join(HERE, "checkpoints", "cvfolds")
SPLIT0 = os.path.join(HERE, "split_verified_night.json")
DSNAME = "data_verified_night"; ENVVAR = "LF_NIGHT_SPLIT"
CAM_CKPT = "camera_detr_verified_night.pt"; DET_CKPT = "detectors_verified_night.pt"

def set_dataset(name):
    """Point the whole harness (folds/ckpts/env/trainer targets) at a dataset: night (default) or day."""
    global DSNAME, ENVVAR, CAM_CKPT, DET_CKPT, FOLD_DIR, CKPT_DIR, SPLIT0
    DSNAME = name; day = (name == "data_verified")
    ENVVAR = "LF_DAY_SPLIT" if day else "LF_NIGHT_SPLIT"
    CAM_CKPT = "camera_detr_verified.pt" if day else "camera_detr_verified_night.pt"
    DET_CKPT = "detectors_verified.pt" if day else "detectors_verified_night.pt"
    sub = "cvfolds_day" if day else "cvfolds"
    FOLD_DIR = os.path.join(HERE, "eval_artifacts", sub); CKPT_DIR = os.path.join(HERE, "checkpoints", sub)
    SPLIT0 = os.path.join(HERE, "split_verified.json" if day else "split_verified_night.json")
GAP = 50; NFOLD = 6; ADJ_R = 5.0
RADIUS = {"car": 2., "truck": 2., "bus": 2., "person": 1., "bicycle": 1., "motorcycle": 1.}

# ----------------------------------------------------------------- folds
def make_folds():
    d = json.load(open(SPLIT0)); pids = sorted(d["train_pids"] + d["eval_pids"])
    segs = [[pids[0]]]
    for p in pids[1:]:
        (segs[-1].append(p) if p - segs[-1][-1] <= 5 else segs.append([p]))
    segs.sort(key=len, reverse=True)
    folds = [[] for _ in range(NFOLD)]
    for s in segs: min(folds, key=lambda f: sum(len(x) for x in f)).append(s)   # balance frame counts
    os.makedirs(FOLD_DIR, exist_ok=True)
    for k, f in enumerate(folds):
        ev = sorted(p for s in f for p in s)
        tr = [p for p in pids if p not in set(ev) and all(abs(p - e) >= GAP for e in (ev[0], ev[-1]))]
        tr = [p for p in tr if min(abs(p - e) for e in ev) >= GAP]              # strict gap to every eval pid
        json.dump(dict(train_pids=tr, eval_pids=ev, note=f"cv fold {k} (window-disjoint, gap>={GAP})"),
                  open(os.path.join(FOLD_DIR, f"fold{k}.json"), "w"))
        print(f"fold{k}: train {len(tr)} / eval {len(ev)}  (segments {len(f)}, eval range {ev[0]}-{ev[-1]})")

# ----------------------------------------------------------------- per-fold canonical training
def train_folds(only=None):
    os.makedirs(CKPT_DIR, exist_ok=True)
    cam0 = os.path.join(HERE, "checkpoints", CAM_CKPT)
    det0 = os.path.join(HERE, "checkpoints", DET_CKPT)
    for p in (cam0, det0):                                                      # protect the shipped canonical ckpts
        if os.path.exists(p) and not os.path.exists(p + ".pre_cv_bak"): shutil.copy(p, p + ".pre_cv_bak")
    for k in range(NFOLD):
        if only is not None and k != only: continue
        camk = os.path.join(CKPT_DIR, f"fold{k}_camera.pt"); detk = os.path.join(CKPT_DIR, f"fold{k}_detectors.pt")
        if os.path.exists(camk) and os.path.exists(detk):
            print(f"fold{k}: already trained, skip", flush=True); continue
        env = dict(os.environ, **{ENVVAR: os.path.join(FOLD_DIR, f"fold{k}.json")})
        print(f"=== fold {k}: camera (canonical mixed) ===", flush=True)
        subprocess.run([sys.executable, "camera_detector.py", "--dataset", DSNAME, "mixed"],
                       cwd=HERE, env=env, check=True)
        shutil.copy(cam0, camk)
        print(f"=== fold {k}: radar voxel (canonical) ===", flush=True)
        subprocess.run([sys.executable, "train_detectors.py", "--dataset", DSNAME, "radar"],
                       cwd=HERE, env=env, check=True)
        shutil.copy(det0, detk)
    for p in (cam0, det0):                                                      # restore shipped ckpts
        if os.path.exists(p + ".pre_cv_bak"): shutil.copy(p + ".pre_cv_bak", p)
    print("done; shipped checkpoints restored", flush=True)

# ----------------------------------------------------------------- oracle measurement
def _voc(pool, ng):
    if not pool or ng == 0: return float("nan")
    tp = a = 0
    for i, (s, t) in enumerate(sorted(pool, key=lambda x: -x[0]), 1):
        if t: tp += 1; a += tp / i
    return a / ng

def _match(dets, gts):
    """dets=[(centre,score)] greedy by score vs gts=[(centre,label)]; -> (flags per det, matched-gt idx set)."""
    used = set(); flags = []
    for c, s in sorted(dets, key=lambda x: -x[1]):
        cand = [(float(np.hypot(*(c - g))), j) for j, (g, lb) in enumerate(gts)
                if j not in used and float(np.hypot(*(c - g))) <= RADIUS.get(lb, 2.0)]
        if cand: used.add(min(cand)[1]); flags.append((s, 1, c))
        else: flags.append((s, 0, c))
    return flags, used

def measure():
    import torch
    os.environ.pop("LF_CAM_DIRECT", None)                                       # canonical gated range
    import camera_detector as CD, data as data_l2
    from voxel_detector import VoxelDetector, decode
    ds = data.variant(DSNAME)
    print(f"[oracle] loading frames ({DSNAME}) ...", flush=True)
    frames = {f["pid"]: f for f in ds.load_frames()}
    gt = {pid: [(np.array([(u["box"][0] + u["box"][2]) / 2, (u["box"][1] + u["box"][3]) / 2]), u.get("label", "car"))
                for u in f["union_gt"]] for pid, f in frames.items()}
    rows = {m: [] for m in ("camera", "radar")}
    for k in range(NFOLD):
        fd = json.load(open(os.path.join(FOLD_DIR, f"fold{k}.json"))); ev = [p for p in fd["eval_pids"] if p in frames]
        nets = CD.load_nets(os.path.join(CKPT_DIR, f"fold{k}_camera.pt"))
        ck = torch.load(os.path.join(CKPT_DIR, f"fold{k}_detectors.pt"), map_location="cpu")
        assert not (set(ck.get("train_pids", [])) & set(ev)), f"fold{k}: train/eval leakage!"   # memory: check ckpt train_pids
        rmodel = VoxelDetector(in_ch=3); rmodel.load_state_dict(ck["radar"]); rmodel.eval()
        dets = {"camera": {}, "radar": {}}
        for pid in ev:
            f = frames[pid]
            dets["camera"][pid] = [(np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]), p["score"])
                                   for p in CD.propose(f, nets) for b in [p["bev_box"]]]
            pts = torch.tensor(f["radar_pts"]).float()
            with torch.no_grad(): out = rmodel(pts)
            pb, ps = decode(rmodel, out, score_thr=0.05, topk=100, nms_thr=0.5)   # permissive full-curve (evaluate.py)
            dets["radar"][pid] = [(np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]), float(s)) for b, s in zip(pb, ps)]
        for m in rows:
            pool = []; ng = 0; ntp = 0; nd = 0; nadj = 0
            for pid in ev:
                g = gt[pid]; ng += len(g)
                flags, used = _match(dets[m][pid], g)
                pool += [(s, t) for s, t, _ in flags]; ntp += sum(t for _, t, _ in flags); nd += len(flags)
                un_g = [g[j][0] for j in range(len(g)) if j not in used]          # oracle-ADJUST: snap FP -> unmatched GT <= ADJ_R
                for s, t, c in sorted((x for x in flags if x[1] == 0), key=lambda x: -x[0]):
                    if not un_g: break
                    dd = [float(np.hypot(*(c - u))) for u in un_g]; j = int(np.argmin(dd))
                    if dd[j] <= ADJ_R: nadj += 1; un_g.pop(j)
            base = _voc(pool, ng); rec = ntp / ng if ng else 0; prec = ntp / nd if nd else 0
            rows[m].append(dict(fold=k, base=base, rec=rec, prec=prec, drop=rec, adj=(ntp + nadj) / ng if ng else 0))
            print(f"  fold{k} {m:6s}: base AP {base:.3f}  R {rec:.2f}  P {prec:.2f}  | oracle-drop {rec:.3f}  oracle-adjust {(ntp+nadj)/ng:.3f}", flush=True)
    print(f"\n=== ORACLE CEILING — night 6-fold window-CV (BEV centre<=radius, full decode) ===")
    print(f"  {'modality':8s} {'baseline AP':>14s} {'oracle-DROP AP':>16s} {'oracle-ADJUST AP':>18s}   (mean ± sd over folds)")
    for m, rs in rows.items():
        f_ = lambda key: f"{np.mean([r[key] for r in rs]):.3f} ±{np.std([r[key] for r in rs]):.3f}"
        print(f"  {m:8s} {f_('base'):>14s} {f_('drop'):>16s} {f_('adj'):>18s}")

if __name__ == "__main__":
    if "--dataset" in sys.argv:
        i = sys.argv.index("--dataset"); set_dataset(sys.argv[i + 1]); del sys.argv[i:i + 2]
    cmd = sys.argv[1] if len(sys.argv) > 1 else "measure"
    if cmd == "folds": make_folds()
    elif cmd == "train": train_folds(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    else: measure()
