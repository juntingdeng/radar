"""Full-gsplat (CUDA) pipeline, three subcommands merged from gs_export.py / gs_train.py / gs_npz_video.py.

  python gs.py export ...   # LOCAL (no CUDA): posed-image + lidar-init bundle for the cluster
  python gs.py train  ...   # COMPUTE NODE (CUDA): train gsplat, render depth, optional sweep video
  python gs.py video  ...   # LOCAL: preview video from a rendered_depth npz

NOTE: `gsplat` (CUDA) is imported LAZILY inside cmd_train() so that importing this module -- or running the
export/video subcommands -- does NOT require gsplat.

----------------------------------------------------------------------------------------------------------------
export: Export a multiview-pack window to a self-contained CUDA-gsplat bundle (posed images + LIDAR-init point
cloud), so a full gsplat can be trained on the cluster with NO COLMAP (lidar gives metric geometry + scale, pack
odometry gives poses). Convention-safe: we emit explicit OpenCV world->camera viewmats + K (gsplat ingests these
directly), controlling both ends so there is no OpenGL/OpenCV ambiguity.

Mirrors scene_recon.gsmove conventions exactly:
  T = inv(camera_to_lidar)           # lidar(=ego) -> camera
  Tk = ego->world SE(2)              # from pack odometry.npz (x,y,yaw)
  world->camera_k  viewmat = T @ inv(Tk)
  world point from sensor k:  Pw = P @ Tk[:3,:3].T + Tk[:3,3]

Bundle (scp to cluster):
  images/p{pid}.jpg                  # all packed frames (train views)
  cams.npz: K(3,3) W H
            train_pids, train_view (N,4,4 world2cam OpenCV)
            eval_pids,  eval_view  (M,4,4)   # the verified-GT frames -> render depth here for the detection retest
            init_xyz (P,3 world)  init_rgb (P,3 in 0..1)
            init_range (P,)  init_height (P,)   # lidar-frame ground-range + height, rendered as feature channels
  meta.json

Run (LOCAL, no CUDA):  python gs.py export --pack ~/CMU/Research/mobile_data_local/multiview_v1/0508/win_6545-6890 \
                                            --dataset data_verified --out ~/CMU/Research/mobile_data_local/gs_bundles/win_6545-6890

----------------------------------------------------------------------------------------------------------------
train: FULL CUDA gsplat trainer for the lidar-init bundle from `gs.py export`. Runs ON A COMPUTE NODE (CUDA) via
srun/sbatch -- never the login node. No COLMAP: Gaussians are initialised on the lidar points (metric geometry +
scale) and positions/scales/rotations/opacities/colours are all optimised against the posed pack images.

FLOATER SUPPRESSION (the v1 render had spurious semi-opaque Gaussians in free space that poisoned the expected
depth at near objects -> see eval_artifacts/gs_depth_examples.png): opacity L1 + scale regularisation push unused /
oversized Gaussians down, and periodic PRUNING removes low-opacity or over-large ones.
Refinement preserves Adam moments for survivors and gives new children zero moments.

After training it renders, at each verified-GT eval pose, the EXPECTED GROUND-PLANE RANGE and HEIGHT as feature
channels (same quantity scene_recon.gs_depth_maps composited), feeding twin_detect.py --extdepth.

Out:  <bundle>/rendered_depth.npz : eval_pids, range (M,H,W), height (M,H,W), cov (M,H,W), W, H
      <bundle>/refined_poses.npz (world-to-camera matrices and local pose corrections)
      <bundle>/gs_ckpt.pt, <bundle>/train_psnr.txt
      <bundle>/sweep_PID0-PID1.mp4  (only with --video: real | gsplat RGB | gsplat depth, over train poses PID0..PID1)
Run (on compute node):  python gs.py train --bundle <dir> --iters 30000 [--video 8825 9175]

----------------------------------------------------------------------------------------------------------------
video: Preview video straight from a full-gsplat rendered_depth npz (`gs.py train` output): per eval pose render
  real camera | gsplat EXPECTED depth (the dense alpha-weighted `range` channel) | D435 depth (aligned to colour).
The npz is DEPTH-ONLY (no RGB) and its z-buffer channel is too sparse to show (cov ~0.4%), so this uses `range`.
Depth in the colour-camera frame already (gs_train renders at the eval_view color poses), so no warp for gsplat;
the D435 depth is resampled into the colour frame by the coaxial affine (depth cancels).
Run: python gs.py video --npz eval_artifacts/rendered_depth_6545_zbuffer.npz --fps 8
"""
import os, sys, csv, json, argparse, shutil, math, hashlib
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
# data / camera_detector / fusion imported lazily inside export/video only -- so `gs.py train` stays
# self-contained (torch + gsplat) and ships to the cluster as one file alongside gs_run.sh.


# ============================================================ export =============================================

def keyi(pts, vx):
    q = np.round(pts / vx).astype(np.int64) + 4000
    return q[:, 0] * 64_000_000 + q[:, 1] * 8000 + q[:, 2]


def cmd_export():
    import data, camera_detector as CD
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=None, help="MOTION mode: multiview_v1 window dir (manifest.csv + color/ + odometry.npz)")
    ap.add_argument("--windows", nargs="+", default=None, help="STATIC mode (no --pack): pid ranges a-b, identity poses")
    ap.add_argument("--dataset", default="data_verified", help="for SEQ/calib/_lidar_points/_raw_gt (GT eval frames)")
    ap.add_argument("--out", required=True, help="output bundle dir (local; scp this to the cluster)")
    ap.add_argument("--near_vx", type=float, default=0.08)
    ap.add_argument("--far_vx", type=float, default=0.18)
    args = ap.parse_args()
    assert args.pack or args.windows, "give --pack (motion) or --windows (static)"

    ds = data.variant(args.dataset); cb = CD.geo_calib(ds.SEQ)
    ci = cb["color_intrinsics"]; T = np.linalg.inv(np.array(cb["camera_to_lidar"], float))
    fx, fy, cx, cy = ci["fx"], ci["fy"], ci["cx"], ci["cy"]; IH, IW = int(ci["height"]), int(ci["width"])
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    gt = ds._raw_gt()

    if args.pack:                                     # MOTION: pack manifest + odometry, images = color/p{pid}.jpg
        rowsc = {int(r["pid"]): int(r["lidar_idx"]) for r in csv.DictReader(open(os.path.join(args.pack, "manifest.csv")))}
        oz = np.load(os.path.join(args.pack, "odometry.npz"), allow_pickle=True)
        pmap = {int(p): oz["poses"][i] for i, p in enumerate(oz["pids"])}
        def pose4(pid):
            x, y, yaw = pmap[pid]; c, s = np.cos(yaw), np.sin(yaw)
            Tk = np.eye(4); Tk[:2, :2] = [[c, -s], [s, c]]; Tk[:2, 3] = (x, y); return Tk
        src_jpg = lambda p: os.path.join(args.pack, "color", f"p{p:06d}.jpg")
        cand = [p for p in range(min(rowsc), max(rowsc) + 1) if p in rowsc and p in pmap]
    else:                                             # STATIC: camera_sync_pairs + identity poses, images = CAMJPG
        syn = {int(r["pair_idx"]): r for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
        rowsc = {p: int(r["lidar_idx"]) for p, r in syn.items()}
        cidx = {p: int(r["camera_color_idx"]) for p, r in syn.items()}
        wins = [tuple(int(x) for x in w.split("-")) for w in args.windows]
        def pose4(pid): return np.eye(4)              # image-verified static window -> identity poses
        src_jpg = lambda p: f"{ds.CAMJPG}/{cidx[p]:06d}.jpg"
        cand = [p for p in sorted(rowsc) if any(a <= p <= b for a, b in wins)]

    def viewmat(pid): return (T @ np.linalg.inv(pose4(pid))).astype(np.float64)   # world->cam OpenCV +z fwd
    pids = [p for p in cand if os.path.exists(src_jpg(p))]
    eval_pids = [p for p in pids if p in gt]
    print(f"[gs-export] mode={'MOTION' if args.pack else 'STATIC'}  {len(pids)} posed train frames, "
          f"{len(eval_pids)} GT eval frames (depth rendered here)", flush=True)
    assert eval_pids, "no verified-GT frames in this window -> no detection-AP retest possible"

    # ---- world-frame LIDAR INIT cloud: two-tier persistence (gsmove), colour-probed from keyframes ----
    z0 = float(np.percentile(np.concatenate([ds._lidar_points(p, rowsc[p])[:, 2] for p in pids[:5]]), 5))
    def tier(lo, hi, vx_pers, thr, vx_keep):
        allp = []; allk = []; perkeys = []
        for p in pids:
            P = ds._lidar_points(p, rowsc[p])[:, :3].astype(np.float64)
            r = np.hypot(P[:, 0], P[:, 1]); P = P[(r > max(1.2, lo)) & (r < hi)]
            Pw = P @ pose4(p)[:3, :3].T + pose4(p)[:3, 3]
            kk = keyi(Pw, vx_pers); allp.append(Pw); allk.append(kk); perkeys.append(np.unique(kk))
        uk, cnt = np.unique(np.concatenate(perkeys), return_counts=True); persistent = uk[cnt >= thr]
        pool = np.concatenate(allp); poolk = np.concatenate(allk); m = np.isin(poolk, persistent)
        _, idx = np.unique(keyi(pool[m], vx_keep), return_index=True); return pool[m][idx]
    Pnear = tier(1.2, 18, args.near_vx, 3, args.near_vx); Pfar = tier(18, 60, 0.60, 2, args.far_vx)
    Pw = np.vstack([Pnear, Pfar])
    rng_g = np.hypot(Pw[:, 0], Pw[:, 1]).astype(np.float32); hgt_g = Pw[:, 2].astype(np.float32)
    print(f"[gs-export] lidar init: {len(Pw)} world pts (near {len(Pnear)} + far {len(Pfar)}), z0 {z0:.2f}", flush=True)

    # colour each init point: project into keyframes, keep the nearest-z (most front-most) in-FOV sample
    import cv2
    kf = pids[::max(1, len(pids) // 12)][:12] + [eval_pids[len(eval_pids) // 2]]
    col = np.full((len(Pw), 3), 0.5, np.float32); bestz = np.full(len(Pw), 1e9, np.float32)
    for p in kf:
        img = cv2.imread(src_jpg(p))
        if img is None: continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        g = 220.0 / max(np.percentile(rgb * 255, 99), 1.0); rgb = np.clip(rgb * g, 0, 1)
        Ps = (Pw - pose4(p)[:3, 3]) @ pose4(p)[:3, :3]; Pc = (T[:3, :3] @ Ps.T).T + T[:3, 3]; z = Pc[:, 2]
        u = fx * Pc[:, 0] / np.maximum(z, 1e-6) + cx; v = fy * Pc[:, 1] / np.maximum(z, 1e-6) + cy
        ok = (z > 0.5) & (u >= 0) & (u < IW) & (v >= 0) & (v < IH) & (z < bestz)
        oi = np.where(ok)[0]
        col[oi] = rgb[v[oi].astype(int), u[oi].astype(int)]; bestz[oi] = z[oi]

    # ---- write bundle ----
    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    for p in pids:
        dst = os.path.join(args.out, "images", f"p{p:06d}.jpg")
        if not os.path.exists(dst): shutil.copy(src_jpg(p), dst)
    np.savez(os.path.join(args.out, "cams.npz"),
             K=K, W=IW, H=IH,
             train_pids=np.array(pids), train_view=np.stack([viewmat(p) for p in pids]),
             eval_pids=np.array(eval_pids), eval_view=np.stack([viewmat(p) for p in eval_pids]),
             init_xyz=Pw.astype(np.float32), init_rgb=col, init_range=rng_g, init_height=hgt_g, z0=z0)
    json.dump(dict(pack=args.pack, dataset=args.dataset, seq=ds.SEQ, n_train=len(pids), n_eval=len(eval_pids),
                   n_init=int(len(Pw)), W=IW, H=IH, fx=fx, fy=fy, cx=cx, cy=cy, z0=z0),
              open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(f"[gs-export] wrote bundle -> {args.out}  (images/ + cams.npz + meta.json)", flush=True)

    # ---- LOCAL VERIFICATION: render the lidar-init RANGE at one eval pose and compare to that frame's raw lidar ----
    import fusion as FP
    p = eval_pids[len(eval_pids) // 2]; vm = viewmat(p)
    Pc = (vm[:3, :3] @ Pw.T).T + vm[:3, 3]; z = Pc[:, 2]; ok = z > 0.3
    u = (fx * Pc[ok, 0] / z[ok] + cx); v = (fy * Pc[ok, 1] / z[ok] + cy)
    inb = (u >= 0) & (u < IW) & (v >= 0) & (v < IH)
    dm = np.full((IH, IW), np.nan)
    ui = u[inb].astype(int); vi = v[inb].astype(int); rr = rng_g[ok][inb]
    order = np.argsort(-rr)                                         # nearest wins (paint far first)
    dm[vi[order], ui[order]] = rr[order]
    # compare to the frame's own raw lidar in-image range
    rows = {int(r["pair_idx"]): int(r["lidar_idx"]) for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
    if p in rows:
        uu, vv, dep, _, _ = FP._project_channels_z(ds, cb, rows[p])
        m = (uu >= 0) & (uu < IW) & (vv >= 0) & (vv < IH)
        gtmap = np.full((IH, IW), np.nan); gi = np.argsort(-dep[m])
        gtmap[np.clip(vv[m][gi].astype(int), 0, IH - 1), np.clip(uu[m][gi].astype(int), 0, IW - 1)] = dep[m][gi]
        both = np.isfinite(dm) & np.isfinite(gtmap)
        err = np.abs(dm[both] - gtmap[both])
        print(f"[gs-export VERIFY] eval pid {p}: init-cloud range vs own raw-lidar range at same px: "
              f"med|Δ| {np.median(err):.2f} m over {both.sum()} px, init-cov {np.isfinite(dm).mean():.0%} "
              f"(small Δ => poses/frames/intrinsics CORRECT)", flush=True)


# ============================================================ train ==============================================

def corrected_view(view, delta):
    """Left-compose a camera-local rotation vector (rad) and translation (m)."""
    w = delta[..., :3]
    x, y, z = w.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*w.shape[:-1], 3, 3)
    # Rodrigues coefficients with finite derivatives at the identity.
    angle = w.norm(dim=-1)[..., None, None] / math.pi
    rotation = (torch.eye(3, device=w.device, dtype=w.dtype) + torch.sinc(angle) * skew
                + 0.5 * torch.sinc(angle / 2).square() * (skew @ skew))
    upper = torch.cat([rotation, delta[..., 3:, None]], -1)
    return torch.cat([upper @ view, view[..., 3:, :]], -2)


def training_indices(bundle, pids, views, duplicate_of=None):
    """Keep the first pose for each JPEG. Preserve repeats at that same pose."""
    first = {}
    keep, excluded = [], []
    for i, pid in enumerate(pids):
        with open(os.path.join(bundle, "images", f"p{int(pid):06d}.jpg"), "rb") as f:
            digest = hashlib.sha256(f.read()).digest()
        ref = first.setdefault(digest, i)
        if ref != i and not np.array_equal(views[i], views[ref]):
            excluded.append(int(pid))
            if duplicate_of is not None:
                duplicate_of[i] = ref
        else:
            keep.append(i)
    if excluded:
        print(f"[gs-train] excluded {len(excluded)} duplicate JPEGs with conflicting poses: {excluded}", flush=True)
    return keep


def knn_scale(xyz, k=3):
    from scipy.spatial import cKDTree
    d, _ = cKDTree(xyz).query(xyz, k=k + 1)
    return np.clip(d[:, 1:].mean(1), 0.02, 1.0).astype(np.float32)


def photo_loss(img, target, mask):
    """Masked L1 and structural dissimilarity, with 11x11 Gaussian windows."""
    x, y = img.permute(2, 0, 1), target.permute(2, 0, 1)
    weights = mask.to(img.dtype)[None, None]
    t = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    g = torch.softmax(-0.5 * (t / 1.5).square(), dim=0)
    kernel = (g[:, None] * g[None, :])[None, None]
    moments = torch.cat([x, y, x*x, y*y, x*y])[:, None]
    conv = torch.nn.functional.conv2d
    local = conv(moments * weights, kernel, padding=5)
    local = local / conv(weights, kernel, padding=5).clamp_min(1e-6)
    mx, my, xx, yy, xy = local[:, 0].chunk(5)
    lum = (2*mx*my + 0.01**2) / (mx.square() + my.square() + 0.01**2)
    var = (xx - mx.square()).clamp_min(0) + (yy - my.square()).clamp_min(0)
    ssim = lum * (2*(xy - mx*my) + 0.03**2) / (var + 0.03**2)
    error = 0.8 * (x-y).abs() + 0.2 * (1 - ssim.clamp(-1, 1)) / 2
    return (error.mean(0) * mask).sum() / mask.sum().clamp_min(1)


@torch.no_grad()
def refine(P, opt, feat, keep, score, threshold, split_size, limit):
    """Replace large high-gradient splats with two children and clone small ones."""
    size = P["log_scales"].amax(1).exp()
    survivors = int(keep.sum())
    if not survivors:
        raise RuntimeError("Pruning would remove every Gaussian. Check min_op and max_scale.")
    budget = max(0, min(limit - survivors, max(1, survivors // 20)))
    selected = torch.where(keep & (score > threshold))[0]
    if selected.numel() > budget:
        selected = selected[score[selected].topk(budget).indices]
    large = size[selected] > split_size
    split, clone = selected[large], selected[~large]
    keep[split] = False
    old = torch.where(keep)[0]
    index = torch.cat([old, clone, split, split])
    n = len(split)
    if len(old) == len(feat) and not len(selected):
        return feat
    groups = {group["name"]: group for group in opt.param_groups}
    for name, param in P.items():
        new = param[index].requires_grad_(param.requires_grad)
        P[name] = new
        if name not in groups:
            continue
        groups[name]["params"][0] = new
        state = opt.state.pop(param, {})
        for key, value in state.items():
            if torch.is_tensor(value) and value.shape == param.shape:
                state[key] = value[index]
                state[key][len(old):].zero_()
        opt.state[new] = state
    if n:
        # Symmetric offsets along the longest local axis, rotated by wxyz quaternions.
        scales = P["log_scales"][-n:].exp()
        axis = torch.nn.functional.one_hot(scales.argmax(1), 3) * scales * 0.6
        q = torch.nn.functional.normalize(P["quats"][-n:], dim=1)
        v = q[:, 1:]
        cross = 2 * torch.cross(v, axis, dim=1)
        offset = axis + q[:, :1] * cross + torch.cross(v, cross, dim=1)
        P["means"][-2*n:-n] += offset
        P["means"][-n:] -= offset
        P["log_scales"][-2*n:] -= math.log(1.6)
    print(f"  pruned={len(feat)-survivors} cloned={len(clone)} split={n} N={len(index)}", flush=True)
    return feat[index]


def cmd_train():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--lambda_op", type=float, default=0.01, help="opacity L1 (floater sparsity)")
    ap.add_argument("--lambda_scale", type=float, default=0.01, help="max-axis scale penalty (shrink big floaters)")
    ap.add_argument("--prune_every", type=int, default=500)
    ap.add_argument("--prune_warmup", type=int, default=1000)
    ap.add_argument("--min_op", type=float, default=0.05, help="prune Gaussians with opacity below this")
    ap.add_argument("--max_scale", type=float, default=2.0, help="prune Gaussians whose max axis (m) exceeds this")
    ap.add_argument("--freeze_means", action="store_true",
                    help="keep Gaussian POSITIONS fixed at the lidar init (use for STATIC/no-parallax windows: "
                         "depth-along-ray is unobservable from one viewpoint, so means would drift)")
    ap.add_argument("--zbuf_opacity", type=float, default=0.1,
                    help="hard z-buffer render: keep Gaussians with opacity above this, nearest-wins per pixel")
    ap.add_argument("--video", type=int, nargs=2, default=None, metavar=("PID0", "PID1"),
                    help="after training, render an RGB+depth sweep over train poses [PID0,PID1] -> <bundle>/sweep_PID0-PID1.mp4")
    ap.add_argument("--fps", type=int, default=10, help="--video frame rate")
    ap.add_argument("--dv", type=float, default=40.0, help="--video depth colour range (m)")
    ap.add_argument("--densify_grad", type=float, default=2e-4, help="mean projected gradient threshold")
    ap.add_argument("--split_size", type=float, default=0.10, help="split above this size in metres, clone below")
    ap.add_argument("--max_gaussians", type=int, default=3000000, help="growth ceiling, 0 disables growth")
    ap.add_argument("--no_pose_refine", action="store_true", help="use original odometry throughout")
    ap.add_argument("--pose_lr", type=float, default=0.04, help="initial Adam LR for normalized pose corrections")
    ap.add_argument("--pose_reg", type=float, default=0.001, help="quadratic prior on normalized corrections")
    args = ap.parse_args()
    if args.pose_lr <= 0 or args.pose_reg < 0:
        ap.error("pose_lr must be positive and pose_reg nonnegative")
    if args.prune_every <= 0 or args.iters <= 0:
        ap.error("prune_every and iters must be positive")
    from gsplat import rasterization
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert dev == "cuda", "gs_train must run on a CUDA compute node (not the login node / Mac)"

    z = np.load(os.path.join(args.bundle, "cams.npz"))
    K = torch.tensor(z["K"], dtype=torch.float32, device=dev); W, H = int(z["W"]), int(z["H"])
    tr_pids = list(z["train_pids"]); tr_view = torch.tensor(z["train_view"], dtype=torch.float32, device=dev)
    # Filter only the optimizer's sampling pool. Keep all poses for evaluation and video.
    duplicate_of = {}
    train_idx = training_indices(args.bundle, tr_pids, z["train_view"], duplicate_of)
    # Independent Adam clocks avoid updates from stale momentum on unsampled frames.
    # One normalized unit is one degree or five centimetres.
    pose_scale = tr_view.new_tensor([math.pi / 180] * 3 + [0.05] * 3)
    poses = {}
    pose_opts = {}
    if not args.no_pose_refine and not args.freeze_means:
        for i in train_idx[1:]:
            poses[i] = torch.nn.Parameter(tr_view.new_zeros(6))
            pose_opts[i] = torch.optim.Adam([poses[i]], lr=args.pose_lr)
    print(f"[gs-train] refining {len(poses)} camera poses, anchor PID {tr_pids[train_idx[0]]}", flush=True)
    ev_pids = z["eval_pids"]; ev_view = torch.tensor(z["eval_view"], dtype=torch.float32, device=dev)
    import cv2
    imgs = {}
    for p in tr_pids:
        im = cv2.imread(os.path.join(args.bundle, "images", f"p{int(p):06d}.jpg"))
        g = 220.0 / max(np.percentile(im, 99), 1.0)
        imgs[int(p)] = torch.tensor(np.clip(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) * g, 0, 255) / 255.0,
                                    dtype=torch.float32, device=dev)
    print(f"[gs-train] {len(train_idx)}/{len(tr_pids)} train views, {len(ev_pids)} eval views, {W}x{H}, dev={dev}", flush=True)

    xyz = z["init_xyz"].astype(np.float32); N = len(xyz)
    scene_scale = float(np.percentile(np.linalg.norm(xyz - xyz.mean(0), axis=1), 90))
    # parameters live in a dict so pruning can mask all of them + the per-Gaussian range/height feature together
    P = dict(
        means=torch.tensor(xyz, device=dev),
        log_scales=torch.tensor(np.log(knn_scale(xyz))[:, None].repeat(3, 1), device=dev),
        quats=torch.tensor(np.c_[np.ones(N), np.zeros((N, 3))], dtype=torch.float32, device=dev),
        raw_op=torch.logit(torch.full((N,), 0.1, device=dev)),
        raw_rgb=torch.logit(torch.tensor(z["init_rgb"], dtype=torch.float32, device=dev).clamp(1e-3, 1 - 1e-3)))
    feat = torch.tensor(np.stack([z["init_range"], z["init_height"]], 1), dtype=torch.float32, device=dev)  # NOT optimised
    frozen = {"means"} if args.freeze_means else set()
    for k, v in P.items(): v.requires_grad_(k not in frozen)
    LR = dict(means=1.6e-4 * scene_scale, log_scales=5e-3, quats=1e-3, raw_op=5e-2, raw_rgb=2.5e-3)
    groups = {k: {"name": k, "params": [P[k]], "lr": LR[k]} for k in P if k not in frozen}
    opt = torch.optim.Adam(list(groups.values()))
    grow_until = args.iters // 2 if not frozen and args.max_gaussians > 0 else 0
    grad_sum = torch.zeros_like(P["raw_op"])
    seen = torch.zeros_like(grad_sum)
    pixel_scale = K.new_tensor([W / 2, H / 2])
    print(f"[gs-train] {N} lidar-init gaussians, scene_scale {scene_scale:.1f} m", flush=True)

    def render(view, colors, track=False):
        out, alpha, info = rasterization(P["means"], torch.nn.functional.normalize(P["quats"], dim=-1),
                                      torch.exp(P["log_scales"]), torch.sigmoid(P["raw_op"]), colors,
                                      view[None], K[None], W, H, near_plane=0.1, far_plane=200.0,
                                      render_mode="RGB", packed=True)
        if track:
            info["means2d"].retain_grad()
            return out[0], alpha[0], info
        return out[0], alpha[0]

    rng = np.random.default_rng(0)
    for it in range(args.iters):
        idx = train_idx[rng.integers(len(train_idx))]
        p = int(tr_pids[idx]); vm = tr_view[idx]
        pose = poses.get(idx)
        if pose is not None:
            pose_opt = pose_opts[idx]
            pose_opt.zero_grad(set_to_none=True)
            pose_opt.param_groups[0]["lr"] = args.pose_lr * 0.1 ** (it / max(1, args.iters - 1))
            vm = corrected_view(vm, pose * pose_scale)
        if "means" in groups:
            groups["means"]["lr"] = LR["means"] * 0.01 ** (it / max(1, args.iters - 1))
        growing = it < grow_until
        result = render(vm, torch.sigmoid(P["raw_rgb"]), track=growing)
        img, alpha = result[:2]
        loss = (photo_loss(img, imgs[p], alpha[..., 0] > 0.02)
                + args.lambda_op * torch.sigmoid(P["raw_op"]).mean()
                + args.lambda_scale * torch.exp(P["log_scales"]).amax(1).mean())
        opt.zero_grad(set_to_none=True)
        if pose is not None:
            loss = loss + args.pose_reg * pose.square().sum()
            vm.retain_grad()
        loss.backward()
        if pose is not None:
            if vm.grad is None:
                raise RuntimeError("Renderer returned no camera gradient. Check gsplat view matrix support.")
            pose_opt.step()
        if growing:
            # Packed projections contain only visible splats, in gaussian_ids order.
            info = result[2]
            ids = info["gaussian_ids"].long()
            grad = (info["means2d"].grad * pixel_scale).norm(dim=-1)
            grad_sum.index_add_(0, ids, grad)
            seen.index_add_(0, ids, torch.ones_like(grad))
            del info
        opt.step()
        if it % 500 == 0:
            print(f"  it{it} photo+reg {float(loss):.4f}  N={len(feat)}", flush=True)
        del result, img, alpha, loss
        if args.prune_warmup <= it < int(0.85 * args.iters) and it % args.prune_every == 0:
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                keep = (P["raw_op"].sigmoid() > args.min_op) & (P["log_scales"].amax(1).exp() < args.max_scale)
                feat = refine(P, opt, feat, keep, grad_sum / seen.clamp_min(1),
                              args.densify_grad, args.split_size, args.max_gaussians if growing else 0)
                grad_sum = torch.zeros_like(P["raw_op"])
                seen = torch.zeros_like(grad_sum)

    # Apply the same corrections to matching evaluation PIDs and the sweep.
    # A repeated JPEG uses its first occurrence's refined camera for playback.
    with torch.no_grad():
        delta = tr_view.new_zeros((len(tr_pids), 6))
        if poses:
            delta[list(poses)] = torch.stack(list(poses.values())) * pose_scale
            if not torch.isfinite(delta).all():
                raise RuntimeError("Nonfinite camera pose correction")
            tr_view = corrected_view(tr_view, delta)
            for i, ref in duplicate_of.items():
                tr_view[i] = tr_view[ref]
            by_pid = {int(pid): i for i, pid in enumerate(tr_pids)}
            for j, pid in enumerate(ev_pids):
                if int(pid) in by_pid:
                    ev_view[j] = tr_view[by_pid[int(pid)]]
            rot = delta[:, :3].norm(dim=1).rad2deg()
            trans = delta[:, 3:].norm(dim=1) * 100
            print(f"[gs-train] max learned correction {rot.max():.3f} deg, {trans.max():.2f} cm", flush=True)
        np.savez(os.path.join(args.bundle, "refined_poses.npz"),
                 train_pids=tr_pids, train_view=tr_view.cpu().numpy(), eval_pids=ev_pids,
                 eval_view=ev_view.cpu().numpy(), train_idx=train_idx, delta=delta.cpu().numpy(),
                 source_idx=[duplicate_of.get(i, i) if poses else i for i in range(len(tr_pids))])

    # ---- (1) EXPECTED range+height (gsplat alpha-weighted mean) + (2) HARD Z-BUFFER (nearest opaque Gaussian) ----
    # The expected depth lets a swarm of far Gaussians win the alpha-weight over a near surface (the 14936 hillside
    # swamped the cars). The z-buffer takes, per pixel, the ground-plane range of the NEAREST Gaussian whose opacity
    # exceeds --zbuf_opacity -> immune to that swamping as long as the near surface kept any opacity.
    rmap = np.zeros((len(ev_pids), H, W), np.float32); hmap = np.zeros_like(rmap); cmap = np.zeros_like(rmap)
    rz = np.full_like(rmap, np.nan); hz = np.full_like(rmap, np.nan); cz = np.zeros_like(rmap)
    fx_, fy_, cx_, cy_ = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]); psnrs = []
    with torch.no_grad():
        means_np = P["means"].cpu().numpy(); feat_np = feat.cpu().numpy()
        keepop = (torch.sigmoid(P["raw_op"]) > args.zbuf_opacity).cpu().numpy()
        for i, p in enumerate(ev_pids):
            feats, alpha = render(ev_view[i], feat)
            a = alpha[..., 0].clamp_min(1e-6)
            rmap[i] = (feats[..., 0] / a).cpu().numpy(); hmap[i] = (feats[..., 1] / a).cpu().numpy()
            cmap[i] = (alpha[..., 0] > 0.05).cpu().numpy()
            # hard z-buffer: project opaque Gaussian centres, nearest (min cam-z) wins per pixel (numpy painter)
            vm = ev_view[i].cpu().numpy(); cam = means_np @ vm[:3, :3].T + vm[:3, 3]; zc = cam[:, 2]
            ok = keepop & (zc > 0.1)
            u = fx_ * cam[:, 0] / np.maximum(zc, 1e-6) + cx_; v = fy_ * cam[:, 1] / np.maximum(zc, 1e-6) + cy_
            ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
            uu = u[ok].astype(int); vv = v[ok].astype(int); order = np.argsort(-zc[ok])  # far first -> near overwrites
            pix = vv[order] * W + uu[order]
            rb = np.full(H * W, np.nan); hb = np.full(H * W, np.nan)
            rb[pix] = feat_np[ok, 0][order]; hb[pix] = feat_np[ok, 1][order]
            rz[i] = rb.reshape(H, W); hz[i] = hb.reshape(H, W); cz[i] = np.isfinite(rb).reshape(H, W)
            if int(p) in imgs:
                rgb, _ = render(ev_view[i], torch.sigmoid(P["raw_rgb"])); mm = alpha[..., 0] > 0.05
                mse = ((rgb - imgs[int(p)])[mm] ** 2).mean().item(); psnrs.append(10 * math.log10(1 / max(mse, 1e-9)))
    np.savez(os.path.join(args.bundle, "rendered_depth.npz"), eval_pids=ev_pids, range=rmap, height=hmap, cov=cmap,
             range_z=np.nan_to_num(rz), height_z=np.nan_to_num(hz), cov_z=cz, W=W, H=H)
    print(f"[gs-train] z-buffer cov {cz.mean():.0%} (opacity>{args.zbuf_opacity})", flush=True)
    torch.save({k: P[k].detach().cpu() for k in P}, os.path.join(args.bundle, "gs_ckpt.pt"))
    open(os.path.join(args.bundle, "train_psnr.txt"), "w").write(
        f"eval held-in PSNR {np.mean(psnrs):.2f} dB (cov {cmap.mean():.0%}), {P['means'].shape[0]} splats "
        f"(init {N}), {args.iters} it, lambda_op {args.lambda_op} lambda_scale {args.lambda_scale}\n")
    print(f"[gs-train] DONE: eval PSNR {np.mean(psnrs):.2f} dB, {P['means'].shape[0]} splats (init {N}), "
          f"wrote rendered_depth.npz + gs_ckpt.pt", flush=True)

    # ---- optional RGB+depth sweep video over train poses [PID0,PID1], straight from the trained Gaussians ----
    if args.video:
        import imageio
        from matplotlib import cm
        v0, v1 = args.video; tvi = {int(p): i for i, p in enumerate(tr_pids)}
        pids = [p for p in range(v0, v1 + 1) if p in tvi]
        assert pids, f"--video {v0}-{v1}: no train poses in range (train_pids {min(tr_pids)}-{max(tr_pids)})"
        print(f"[gs-train] sweep video: {len(pids)} poses {pids[0]}-{pids[-1]} ...", flush=True)

        def colorize(dm, mask):
            rgb = (cm.jet(np.clip(dm / args.dv, 0, 1))[..., :3] * 255).astype(np.uint8); rgb[~mask] = 25; return rgb

        vid = []
        with torch.no_grad():
            for k, p in enumerate(pids):
                view = tr_view[tvi[p]]
                rgb, _ = render(view, torch.sigmoid(P["raw_rgb"]))
                feats, alpha = render(view, feat); a = alpha[..., 0].clamp_min(1e-6)
                dep = (feats[..., 0] / a).cpu().numpy(); cov = (alpha[..., 0] > 0.05).cpu().numpy()
                real_np = (imgs[p].cpu().numpy() * 255).astype(np.uint8) if p in imgs else np.zeros((H, W, 3), np.uint8)
                rgb_np = (rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                dep_np = colorize(np.clip(dep, 0, args.dv), cov)
                panel = np.concatenate([real_np, rgb_np, dep_np], 1)             # RGB: real | gsplat RGB | gsplat depth
                import cv2 as _cv2
                _cv2.putText(panel, "real camera", (10, 28), _cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
                _cv2.putText(panel, "gsplat RGB render", (W + 10, 28), _cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40, 230, 40), 2)
                _cv2.putText(panel, f"gsplat depth 0-{int(args.dv)}m", (2 * W + 10, 28), _cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 235, 0), 2)
                _cv2.putText(panel, f"frame {p}   full CUDA gsplat  {os.path.basename(os.path.normpath(args.bundle))}",
                             (10, H - 16), _cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                vid.append(panel)
                if k % 25 == 0: print(f"  rendered {k}/{len(pids)}", flush=True)
        outv = os.path.join(args.bundle, f"sweep_{v0}-{v1}.mp4")
        imageio.mimwrite(outv, vid + vid[::-1], fps=args.fps, codec="libx264", macro_block_size=16)   # fwd+back loop
        print(f"[gs-train] saved sweep video {outv} ({len(pids)}x2 @ {args.fps}fps)", flush=True)


# ============================================================ video ==============================================

def cmd_video():
    import cv2, imageio, camera_detector as CD
    from matplotlib import cm
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=os.path.join(HERE, "eval_artifacts", "rendered_depth_6545_zbuffer.npz"))
    ap.add_argument("--pack", default=os.path.expanduser("~/CMU/Research/mobile_data_local/multiview_v1/0508/win_6545-6890"))
    ap.add_argument("--seq", default="2026.05.08"); ap.add_argument("--fps", type=int, default=8); ap.add_argument("--dv", type=float, default=30.0)
    a = ap.parse_args()

    z = np.load(a.npz); ep = [int(p) for p in z["eval_pids"]]; RNG = z["range"]; COV = z["cov"]
    cb = CD.geo_calib(a.seq); ci = cb["color_intrinsics"]; di = cb["intrinsics"]; dsc = float(cb.get("depth_scale", 0.001))
    fx, fy, cx, cy = ci["fx"], ci["fy"], ci["cx"], ci["cy"]; IW, IH = 640, 480
    fxd, fyd, cxd, cyd = di["fx"], di["fy"], di["cx"], di["cy"]
    UC, VC = np.meshgrid(np.arange(IW), np.arange(IH))
    mapx = ((UC - cx) * fxd / fx + cxd).astype(np.float32); mapy = ((VC - cy) * fyd / fy + cyd).astype(np.float32)

    def colorize(dm, mask):
        rgb = (cm.jet(np.clip(dm / a.dv, 0, 1))[..., :3] * 255).astype(np.uint8); rgb[~mask] = 25; return rgb

    win = os.path.basename(os.path.normpath(a.pack))
    vid = []
    for i, p in enumerate(ep):
        col = cv2.cvtColor(cv2.imread(os.path.join(a.pack, "color", f"p{p:06d}.jpg")), cv2.COLOR_BGR2RGB)
        gsd = colorize(np.clip(RNG[i], 0, a.dv), COV[i] > 0.5)
        draw = cv2.imread(os.path.join(a.pack, "depth", f"p{p:06d}.png"), cv2.IMREAD_UNCHANGED)
        dmm = cv2.remap(draw, mapx, mapy, cv2.INTER_NEAREST, borderValue=0).astype(np.float32) * dsc
        d435 = colorize(dmm, dmm > 0.1)
        panel = np.concatenate([col, gsd, d435], 1)
        cv2.putText(panel, "real camera", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(panel, "gsplat depth (expected)", (IW + 10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40, 230, 40), 2)
        cv2.putText(panel, "D435 depth (from cam)", (2 * IW + 10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 235, 0), 2)
        cv2.putText(panel, f"frame {p}   depth 0-{int(a.dv)} m (jet)   full CUDA gsplat, {win}",
                    (10, IH - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
        vid.append(panel)
        if i % 10 == 0: print(f"  built {i}/{len(ep)}", flush=True)

    out = os.path.join(HERE, "eval_artifacts", f"gsplat_npz_{ep[0]}-{ep[-1]}_depthvideo.mp4")
    imageio.mimwrite(out, vid + vid[::-1], fps=a.fps, codec="libx264", macro_block_size=16)
    print(f"saved {out} ({len(ep)}x2 frames @ {a.fps}fps)", flush=True)


if __name__ == "__main__":
    import sys
    _cmd = sys.argv.pop(1)
    {"export": cmd_export, "train": cmd_train, "video": cmd_video}[_cmd]()
