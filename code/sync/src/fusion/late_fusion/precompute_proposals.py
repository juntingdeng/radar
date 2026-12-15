"""Run all three detectors on every frame ONCE and cache per-modality BEV proposals + union GT (DETR is slow).
Also caches per-frame RAW-EVIDENCE rasters (lidar occupancy count, radar BEV power) on the detector GRID so the
fusion head can score cross-modal agreement with the raw sensors, not just with the other detectors.
Downstream (fusion_head, eval_l2) read proposals_l2.pkl so they don't re-run detectors each time."""
import os, sys, pickle, numpy as np, torch
import data as data_l2, camera_detector as CD
from voxel_detector import VoxelDetector, RadarBEVNet, decode, GRID, CELL
HERE = os.path.dirname(os.path.abspath(__file__))
_FMIN, _FMAX, _LMIN, _LMAX = GRID
_H = int(round((_FMAX - _FMIN) / CELL)); _W = int(round((_LMAX - _LMIN) / CELL))

def evidence_grids(f):
    """-> lid (64,64) uint16 point count per cell, rad (64,64) float16 max BEV power per cell, on GRID/CELL."""
    fmin, fmax, lmin, lmax = GRID
    H = int(round((fmax - fmin) / CELL)); W = int(round((lmax - lmin) / CELL))
    lid = np.zeros((H, W), np.uint16)
    P = f["lidar_pts"]
    if len(P):
        m = (P[:, 0] >= fmin) & (P[:, 0] < fmax) & (P[:, 1] >= lmin) & (P[:, 1] < lmax)
        px = ((P[m, 0] - fmin) / CELL).astype(int); py = ((P[m, 1] - lmin) / CELL).astype(int)
        np.add.at(lid, (px, py), 1)
    rad = np.zeros((H, W), np.float32)
    bev = f["radar_bev"]; fa = np.asarray(f["fa"], float); la = np.asarray(f["la"], float)
    fi, li = np.meshgrid(np.arange(len(fa)), np.arange(len(la)), indexing="ij")
    mm = (fa[fi] >= fmin) & (fa[fi] < fmax) & (la[li] >= lmin) & (la[li] < lmax)
    gx = ((fa[fi[mm]] - fmin) / CELL).astype(int); gy = ((la[li[mm]] - lmin) / CELL).astype(int)
    np.maximum.at(rad, (gx, gy), bev[fi[mm], li[mm]])
    return lid, rad.astype(np.float16)

def load_detectors(path=None):
    ck = torch.load(path or f"{HERE}/checkpoints/detectors_l2.pt", map_location="cpu")
    lidar = VoxelDetector(in_ch=4); lidar.load_state_dict(ck["lidar"]); lidar.eval()
    radar = VoxelDetector(in_ch=3); radar.load_state_dict(ck["radar"]); radar.eval()
    return lidar, radar

# AP is the area under the FULL PR curve, so the proposal cache emits the WHOLE ranked detection set BY DEFAULT
# (score_thr=0, topk=50) — anything less truncates the curve and understates AP (see README "Why detector AP is low").
# The operating point (0.3 / top-20) is a DEPLOYMENT/viz filter applied downstream, NOT baked into the eval cache;
# callers that want it (e.g. window.py) pass thr/topk explicitly. Env LF_VOXEL_THR/LF_VOXEL_TOPK override the default
# (e.g. set 0.3 / 20 to reproduce the old operating-point proposals).
EVAL_VOXEL_THR  = float(os.environ.get("LF_VOXEL_THR",  "0.0"))
EVAL_VOXEL_TOPK = int(  os.environ.get("LF_VOXEL_TOPK", "50"))

def voxel_props(model, pts, thr=None, topk=None):
    if len(pts) == 0: return []
    thr  = EVAL_VOXEL_THR  if thr  is None else thr
    topk = EVAL_VOXEL_TOPK if topk is None else topk
    b, s = decode(model, model(torch.tensor(pts).float()), score_thr=thr, topk=topk, nms_thr=0.2)
    return [(bb.tolist(), float(ss)) for bb, ss in zip(b, s)]

# --- radar-bev backend (dense BEV power raster + 2D CNN) -- alternative to the voxel radar detector. Scored
# through the SAME decode + evaluate.py matching as voxel, so voxel-vs-bev is apples-to-apples. R warps the
# radar fan into the lidar/GT frame (data_verified_night.RADAR_R); identity for day. ---
def _rad_raster(bev, fa, la, R):
    fa = np.asarray(fa, float); la = np.asarray(la, float); rad = np.zeros((_H, _W), np.float32)
    FA, LA = np.meshgrid(fa, la, indexing="ij")
    if R is None: LFw, LLw = FA, LA
    else:         LFw, LLw = R[0, 0]*FA + R[0, 1]*LA + R[0, 3], R[1, 0]*FA + R[1, 1]*LA + R[1, 3]
    mm = (LFw >= _FMIN) & (LFw < _FMAX) & (LLw >= _LMIN) & (LLw < _LMAX) & np.isfinite(bev)
    gx = ((LFw[mm]-_FMIN)/CELL).astype(int); gy = ((LLw[mm]-_LMIN)/CELL).astype(int)
    np.maximum.at(rad, (gx, gy), bev[mm]); return rad

def radarbev_props(model, mu, sd, f, R, thr=None, topk=None):
    thr  = EVAL_VOXEL_THR  if thr  is None else thr
    topk = EVAL_VOXEL_TOPK if topk is None else topk
    raster = torch.tensor((_rad_raster(np.nan_to_num(np.asarray(f["radar_bev"], float)), f["fa"], f["la"], R) - mu) / sd).float()[None]
    b, s = decode(model, model(raster), score_thr=thr, topk=topk, nms_thr=0.2)
    return [(bb.tolist(), float(ss)) for bb, ss in zip(b, s)]

def main(dataset="data_l2", detectors=None, camera=None, out_pkl=None, backend="mono"):
    # backend: 'mono' (DEFAULT) = the TRAINED camera detector (camera_detector.py: crop classifier +
    #                           monocular range regression, no depth) -- this is what results_l2.json /
    #                           results_rl.json were built on. Keep it the default so a bare run reproduces
    #                           the reportable numbers and never silently clobbers proposals_l2.pkl with a
    #                           weaker zero-shot baseline.
    #          'detr'/'yolo'  = zero-shot 2D detector + geometric D435 depth-lift (nothing trained); baselines only.
    import data
    D = data.variant(dataset)                              # data_l2 (default) or data_verified
    tag = "" if dataset == "data_l2" else "_" + dataset.replace("data_", "")
    out_pkl = os.path.join(HERE, "eval_artifacts", "proposals", os.path.basename(out_pkl or f"proposals{tag}.pkl"))
    assert backend in ("mono", "detr", "yolo"), (
        f"backend={backend!r} not recognised -- use mono|detr|yolo "
        "(mono = the trained production detector; detr/yolo = zero-shot baselines)")
    frames = D.load_frames(); lidar, radar = load_detectors(detectors)
    train_pids = D.load_split()                            # split of whichever dataset
    rbev = None                                            # LF_RADAR_BEV=<ckpt> -> radar proposals from the 2D-BEV model
    rbev_ck = os.environ.get("LF_RADAR_BEV")               #   (scored through the SAME decode + evaluate.py matching)
    if rbev_ck:
        rck = torch.load(rbev_ck, map_location="cpu")
        rbev = RadarBEVNet(in_ch=1); rbev.load_state_dict(rck["model"]); rbev.eval()
        rbev_mu, rbev_sd, rbev_R = rck["mu"], rck["sd"], getattr(D, "RADAR_R", None)
        print(f"[precompute] RADAR backend = BEV ({os.path.basename(rbev_ck)}); warp={'yes' if rbev_R is not None else 'identity'}", flush=True)
    camdet = None
    if backend == "mono":
        import camera_detector as CD
        camdet = CD.load_nets(camera)
    cam_emit = None
    if backend == "mono":
        import camera_detector as CD
        cam_emit = CD.EVAL_EMIT_THR
    print(f"[precompute] decode (AP = area under full PR curve): voxel thr={EVAL_VOXEL_THR} topk={EVAL_VOXEL_TOPK}"
          f"{f' cam_emit={cam_emit}' if cam_emit is not None else ''} "
          f"-- set LF_VOXEL_THR=0.3 LF_VOXEL_TOPK=20 LF_CAM_EMIT=0.5 to reproduce the old operating point", flush=True)
    out = []
    for i, f in enumerate(frames):
        if camdet is not None:
            import camera_detector as CD
            cam_props = [(d["bev_box"], d["score"]) for d in CD.propose(f, camdet)]
        else:
            cam_props = [(d["bev_box"], d["score"]) for d in CD.propose_backend(f, backend)]
        radar_props = (radarbev_props(rbev, rbev_mu, rbev_sd, f, rbev_R) if rbev is not None
                       else voxel_props(radar, f["radar_pts"]))
        props = {"cam": cam_props,
                 "lidar": voxel_props(lidar, f["lidar_pts"]),
                 "radar": radar_props}
        lid_ev, rad_ev = evidence_grids(f)
        out.append(dict(fid=f["fid"], cls=f["cls"], pid=f["pid"], seq=f["seq"],
                        props=props, ev=dict(lid=lid_ev, rad=rad_ev),
                        union_gt=[dict(box=u["box"].tolist(), provs=list(u["provs"]), label=u["label"])
                                  for u in f["union_gt"]]))
        if i % 20 == 0:
            print(f"{i+1}/{len(frames)} {f['fid']}: cam {len(props['cam'])} lid {len(props['lidar'])} rad {len(props['radar'])}", flush=True)
    # the pkl carries its OWN split (train_pids) + dataset name + the DECODE it was built at so evaluate.py / a
    # future reader can tell whether the AP is the full-curve area or an operating-point truncation
    decode = dict(voxel_thr=EVAL_VOXEL_THR, voxel_topk=EVAL_VOXEL_TOPK, cam_emit=cam_emit)
    pickle.dump(dict(frames=out, train_pids=sorted(train_pids), backend=backend, dataset=dataset, decode=decode),
                open(out_pkl, "wb"))
    tot = {m: sum(len(fr["props"][m]) for fr in out) for m in ["cam", "lidar", "radar"]}
    print(f"saved {os.path.basename(out_pkl)} ({len(out)} frames). total proposals: {tot}")

def _opt(name, default=None):
    """pop `--name value` from sys.argv (so it coexists with the positional backend token)."""
    if name in sys.argv:
        i = sys.argv.index(name); val = sys.argv[i + 1]; del sys.argv[i:i + 2]; return val
    return default

if __name__ == "__main__":
    import sys
    ds = _opt("--dataset", "data_l2")                      # data_l2 (default) | data_verified
    dets = _opt("--detectors"); cam = _opt("--camera"); out = _opt("--out")
    bk = _opt("--backend", os.environ.get("LF_CAM_BACKEND", "mono"))   # back-compat: env still honoured as fallback
    main(dataset=ds, detectors=dets, camera=cam, out_pkl=out, backend=bk)
