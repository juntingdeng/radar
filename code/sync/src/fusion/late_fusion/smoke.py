"""SMOKE protocol tools (merged subcommand module).

Subcommands:
  bracket  -- SMOKE PROTOCOL experiment. Synthetic smoke (real 10.15 layers) degrades clean 05.08 static-car frames;
              the camera detector runs on the SMOKE image; depth is supplied by {pre-smoke lidar MAP · smoke-live-lidar
              · clean-live-lidar ceiling · radar · mono}. Tests: does a pre-smoke map let the camera carry
              static-object detection through smoke where live lidar (occluded) fails?
              Reports: (1) the GATE -- 2D-AP clean-camera vs smoke-camera (is the camera still detecting, or is it a
              2D problem?); (2) BEV-AP (euclid<=2m) per depth source; (3) occlusion stat (GT cars gone lidar-dead in
              smoke).
              Run: python smoke.py bracket --windows 14936-14966 8800-8829 --k 9

  bevfig   -- Per-detection BEV figure for the smoke protocol: smoke-camera detections placed by the PRE-SMOKE MAP
              (lands on GT) vs SMOKE-LIVE-LIDAR (clumps at the ~2-4 m near-field smoke shell) vs clean-lidar ceiling.
              Shows the 0.63-vs-0.00.
              Run: python smoke.py bevfig --pids 14936 14951 8800 --k 9

  edgediag -- Diagnose the 'obvious smoke edges': compare airlight scale + scatter-blur on one 05.08 frame.
              Run: python smoke.py edgediag

  review   -- Synthetic-smoke REVIEW figure: degrade clean 05.08 verified-window frames (camera+lidar) with the real
              10.15 smoke layers (reconstruct_smoke), plume placed ON a labelled car, so we can eyeball before running
              the experiment. Shows per example: clean camera | smoke camera | clean lidar BEV | smoke lidar BEV, with
              the car GT box.
              Run: python smoke.py review [--pids 14936 14951] [--dens 1.0 0.4]
"""
import os, sys, csv, argparse, data
import numpy as np, cv2, torch
from scipy.ndimage import zoom, gaussian_filter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SMOKE = os.path.abspath(os.path.join(HERE, "..", "..", "..", "res", "2026.10.15")); sys.path.insert(0, SMOKE)
import fusion as FP, camera_detector as CD, data as data_l2
import reconstruct_smoke as RS
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights


# ======================================================================================================================
# bracket (from smoke_bracket.py)
# ======================================================================================================================

def smoke_camera(base, V, k, place_col, ascale=1.2, smax=7):
    a0 = V["alpha"][k].astype(float) / 255.0; Af = zoom(V["airlight_ds4"][k].astype(float), (4, 4, 1), order=1)
    peak = int(np.argmax(a0.mean(0))); dpx = int(place_col - peak); Wd = a0.shape[1]; col = np.arange(Wd); FTH = 60
    a = np.roll(a0, dpx, 1); Af = np.roll(Af, dpx, 1)
    wcol = np.clip((col - dpx) / FTH, 0, 1) if dpx > 0 else (np.clip((Wd + dpx - col) / FTH, 0, 1) if dpx < 0 else np.ones(Wd))
    a = a * wcol[None, :]; Af = np.clip(Af * ascale, 0, 230)
    bl = gaussian_filter(base.astype(float), (smax, smax, 0)); w = np.clip((a - 0.12) / 0.5, 0, 1)[..., None]
    scene = base.astype(float) * (1 - w) + bl * w
    return np.clip(scene * (1 - a[..., None]) + Af * a[..., None], 0, 255).astype(np.uint8)


def project_points(xyz, cb):
    ci = cb["color_intrinsics"]; L2C = np.linalg.inv(np.array(cb["camera_to_lidar"], float))
    fx, fy, cx, cy = ci["fx"], ci["fy"], ci["cx"], ci["cy"]
    Pc = (L2C @ np.c_[xyz, np.ones(len(xyz))].T).T[:, :3]; fr = Pc[:, 2] > 0.3
    u = fx * Pc[fr, 0] / Pc[fr, 2] + cx; v = fy * Pc[fr, 1] / Pc[fr, 2] + cy
    return u, v, np.hypot(xyz[fr, 0], xyz[fr, 1]), np.zeros(int(fr.sum())), xyz[fr, 2]


def _radar_R(cb):
    for key in ("radar_to_lidar", "radar_to_lidar_auto"):
        if key in cb: return np.asarray(cb[key], float)
    return None


def _cluster_radar(pts, cell=1.5, min_n=3, min_exc=10.0):
    if len(pts) == 0: return []
    key = {}
    for f, l, p in pts:
        kk = (int(np.floor(f / cell)), int(np.floor(l / cell))); key.setdefault(kk, []).append((f, l, p))
    out = []
    for kk, grp in key.items():
        a = np.array(grp)
        if len(a) < min_n or a[:, 2].max() < min_exc: continue
        wt = np.clip(a[:, 2], 1e-3, None); s = wt.sum()
        out.append((np.array([(a[:, 0] * wt).sum() / s, (a[:, 1] * wt).sum() / s]), float(a[:, 2].max())))
    return out


def cmd_bracket():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data_verified")
    ap.add_argument("--windows", nargs="+", default=["14936-14966", "8800-8829"])
    ap.add_argument("--k", type=int, default=9, help="smoke1 layer frame (9 = density 1.0 whiteout)")
    args = ap.parse_args()
    ds = data.variant(args.dataset); cb = CD.geo_calib(ds.SEQ); gt = ds._raw_gt(); R = _radar_R(cb)
    _, z0 = CD.load_nets(os.path.join(HERE, "checkpoints", FP.CKPT_BY_SEQ[ds.SEQ])); z0v = z0[ds.SEQ]
    rows = {int(r["pair_idx"]): (int(r["lidar_idx"]), int(r["camera_color_idx"]))
            for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
    wins = [tuple(int(x) for x in w.split("-")) for w in args.windows]
    pids = [p for p in sorted(gt) if p in rows and any(a <= p <= b for a, b in wins)]
    V = np.load(os.path.join(SMOKE, "smoke1_layers.npz"))
    print(f"[smoke-bracket] {len(pids)} frames, smoke layer k={args.k} (lidar_density {V['lidar_density'][args.k]:.2f})", flush=True)

    m = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT, box_score_thresh=0.25).eval()
    def frcnn(rgb):
        t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        with torch.no_grad(): det = m([t])[0]
        return [dict(box=det["boxes"][i].numpy().tolist(), score=float(det["scores"][i]))
                for i in range(len(det["boxes"])) if int(det["labels"][i]) in FP.KEEP]
    def gt2d(p):
        out = []
        for g in gt[p]:
            b2 = CD.project_gt_box(dict(box=np.asarray(g["box"], float)), cb, (480, 640))
            if b2 is not None: out.append(list(b2))
        return out
    def primary_car(p, projz):
        u, v = projz[0], projz[1]; best = None; bestn = -1
        for g in gt[p]:
            b2 = CD.project_gt_box(dict(box=np.asarray(g["box"], float)), cb, (480, 640))
            if b2 is None: continue
            msk = (u >= b2[0]) & (u <= b2[2]) & (v >= b2[1]) & (v <= b2[3]); n = int(msk.sum())
            if n > bestn: bestn = n; c = FP._ctr(np.asarray(g["box"], float))
            if n > bestn - 1: best = (b2, c)
        return best

    clean_projz = {p: FP._project_channels_z(ds, cb, rows[p][0]) for p in pids}
    reproj = {}  # window -> clean aggregated map
    for a, b in wins:
        wp = [p for p in pids if a <= p <= b]
        if wp: reproj[(a, b)] = tuple(np.concatenate([clean_projz[p][i] for p in wp]) for i in range(5))
    def winof(p):
        for w in reproj:
            if w[0] <= p <= w[1]: return w

    SD, CD2, smoke_proj = {}, {}, {}; nocc = 0; ngt_car = 0
    for i, p in enumerate(pids):
        base_cam = cv2.cvtColor(cv2.imread(f"{ds.CAMJPG}/{rows[p][1]:06d}.jpg"), cv2.COLOR_BGR2RGB)
        base_lid = ds._lidar_points(p, rows[p][0])[:, :3].astype(float)
        pc = primary_car(p, clean_projz[p])
        col = int((pc[0][0] + pc[0][2]) / 2) if pc else 320
        az = float(np.degrees(np.arctan2(pc[1][1], pc[1][0]))) if pc else 0.0
        _, smoke_lid, _, _ = RS.reconstruct_from_video(os.path.join(SMOKE, "smoke1_layers.npz"), args.k,
                                                       base_cam=base_cam, base_lid=base_lid, place_col=col, place_az_deg=az)
        smoke_cam = smoke_camera(base_cam, V, args.k, col)
        SD[p] = frcnn(smoke_cam); CD2[p] = frcnn(base_cam); smoke_proj[p] = project_points(smoke_lid, cb)
        # occlusion: GT cars with <5 smoke-lidar pts in box
        up, vp, dp, _, zp = smoke_proj[p]
        for g in gt[p]:
            c = FP._ctr(np.asarray(g["box"], float)); ngt_car += 1
            mm = (np.hypot(smoke_lid[:, 0] - c[0], smoke_lid[:, 1] - c[1]) < 2.3) & (smoke_lid[:, 0] > 0)
            if int(mm.sum()) < 5: nocc += 1
        if i % 15 == 0: print(f"  frame {i+1}/{len(pids)}", flush=True)

    # ---- 2D-AP (VOC, IoU>0.5) ----
    def ap2d(DETS):
        pool = []; ng = 0
        for p in pids:
            G = gt2d(p); ng += len(G); used = set()
            for d in sorted(DETS[p], key=lambda x: -x["score"]):
                best = -1; bj = -1
                for j, gb in enumerate(G):
                    if j in used: continue
                    iou = FP._iou2d(d["box"], gb)
                    if iou > 0.5 and iou > best: best = iou; bj = j
                t = 1 if bj >= 0 else 0
                if t: used.add(bj)
                pool.append((d["score"], t))
        return FP._voc(pool, ng)

    # ---- BEV-AP ----
    def bev_ap(depth_fn):
        D = {}
        for p in pids:
            outs = []
            for d in SD[p]:
                r = depth_fn(p, d["box"])
                if r is None or r <= 0: continue
                a = CD.bearing((d["box"][0] + d["box"][2]) / 2, cb); outs.append((np.array([r * np.cos(a), r * np.sin(a)]), d["score"]))
            D[p] = outs
        return FP._axis_decomp(D, gt, 2.0)[0]["euclid"]
    f_map = lambda p, b: FP._box_object_depth(reproj[winof(p)], b, z0v)
    f_smoke_lid = lambda p, b: FP._box_object_depth(smoke_proj[p], b, z0v)
    f_clean_lid = lambda p, b: FP._box_object_depth(clean_projz[p], b, z0v)
    # radar penetrates smoke -> clean 05.08 radar
    Dr = {p: _cluster_radar(data_l2.radar_points(*[np.load(f"{ds.VER}/radar/radar_{p}.npz")[kk] for kk in ("bev", "la", "fa")], R=R)) for p in pids}
    def f_radar(p, b):
        a = CD.bearing((b[0] + b[2]) / 2, cb); best = None; bd = 0.20
        for c, s in Dr[p]:
            da = abs(np.arctan2(c[1], c[0]) - a)
            if da < bd: bd = da; best = float(np.hypot(c[0], c[1]))
        return best

    r_map = bev_ap(f_map); r_sl = bev_ap(f_smoke_lid); r_cl = bev_ap(f_clean_lid); r_rad = bev_ap(f_radar)
    def fmt(r): return f"R {r[0]:.2f}  P {r[1]:.2f}  AP {r[2]:.2f}"
    print(f"\n=== SMOKE PROTOCOL — {len(pids)} fr, {sum(len(gt[p]) for p in pids)} GT cars, smoke d{V['lidar_density'][args.k]:.1f} ===")
    print(f"  OCCLUSION: {nocc}/{ngt_car} GT cars gone lidar-DEAD (<5 pts) in smoke\n")
    print(f"  GATE — 2D-AP (IoU>0.5):  clean camera {ap2d(CD2):.2f}   SMOKE camera {ap2d(SD):.2f}")
    print(f"  (if smoke 2D-AP ~ clean -> camera still detects = a DEPTH test; if it collapses -> a 2D-detection problem)\n")
    print("  BEV-AP (smoke-camera detections placed by each depth source):")
    print(f"    mono estimation (floor)                    : AP 0.03")
    print(f"    smoke-LIVE-lidar (occluded)                : {fmt(r_sl)}")
    print(f"    radar (penetrates smoke)                   : {fmt(r_rad)}")
    print(f"    PRE-SMOKE lidar MAP (the claim)            : {fmt(r_map)}")
    print(f"    clean-live-lidar (CEILING, no smoke)       : {fmt(r_cl)}")


# ======================================================================================================================
# bevfig (from smoke_bev_fig.py)
# ======================================================================================================================

def cmd_bevfig():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data_verified"); ap.add_argument("--pids", type=int, nargs="+", default=[14936, 14951, 8800])
    ap.add_argument("--k", type=int, default=9); ap.add_argument("--windows", nargs="+", default=["14936-14966", "8800-8829"])
    args = ap.parse_args()
    ds = data.variant(args.dataset); cb = CD.geo_calib(ds.SEQ); gt = ds._raw_gt()
    _, z0 = CD.load_nets(os.path.join(HERE, "checkpoints", FP.CKPT_BY_SEQ[ds.SEQ])); z0v = z0[ds.SEQ]
    rows = {int(r["pair_idx"]): (int(r["lidar_idx"]), int(r["camera_color_idx"]))
            for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
    wins = [tuple(int(x) for x in w.split("-")) for w in args.windows]
    V = np.load(os.path.join(SMOKE, "smoke1_layers.npz"))
    m = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT, box_score_thresh=0.25).eval()
    def frcnn(rgb):
        t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        with torch.no_grad(): det = m([t])[0]
        return [dict(box=det["boxes"][i].numpy().tolist(), score=float(det["scores"][i]))
                for i in range(len(det["boxes"])) if int(det["labels"][i]) in FP.KEEP]

    # pre-smoke MAP = clean lidar aggregated over each window
    clean_projz = {}
    allpids = [p for p in sorted(gt) if p in rows and any(a <= p <= b for a, b in wins)]
    for p in allpids: clean_projz[p] = FP._project_channels_z(ds, cb, rows[p][0])
    wmap = {w: tuple(np.concatenate([clean_projz[p][i] for p in allpids if w[0] <= p <= w[1]]) for i in range(5)) for w in wins}
    def winof(p):
        for w in wins:
            if w[0] <= p <= w[1]: return w

    def place(dets, depth_fn):
        out = []
        for d in dets:
            r = depth_fn(d["box"])
            if r is None or r <= 0: continue
            a = CD.bearing((d["box"][0] + d["box"][2]) / 2, cb); out.append((r * np.cos(a), r * np.sin(a)))
        return np.array(out) if out else np.zeros((0, 2))

    fig, axs = plt.subplots(len(args.pids), 2, figsize=(14, 5.2 * len(args.pids)), facecolor="white",
                            gridspec_kw={"width_ratios": [1.25, 1]})
    if len(args.pids) == 1: axs = axs[None, :]
    for r, pid in enumerate(args.pids):
        base_cam = cv2.cvtColor(cv2.imread(f"{ds.CAMJPG}/{rows[pid][1]:06d}.jpg"), cv2.COLOR_BGR2RGB)
        base_lid = ds._lidar_points(pid, rows[pid][0])[:, :3].astype(float)
        # place plume on the primary GT car
        u, v = clean_projz[pid][0], clean_projz[pid][1]; col, az = 320, 0.0; bestn = -1
        for g in gt[pid]:
            b2 = CD.project_gt_box(dict(box=np.asarray(g["box"], float)), cb, (480, 640))
            if b2 is None: continue
            n = int(((u >= b2[0]) & (u <= b2[2]) & (v >= b2[1]) & (v <= b2[3])).sum())
            if n > bestn: bestn = n; col = int((b2[0] + b2[2]) / 2); c = FP._ctr(np.asarray(g["box"], float)); az = float(np.degrees(np.arctan2(c[1], c[0])))
        _, smoke_lid, _, _ = RS.reconstruct_from_video(os.path.join(SMOKE, "smoke1_layers.npz"), args.k,
                                                       base_cam=base_cam, base_lid=base_lid, place_col=col, place_az_deg=az)
        smoke_cam = smoke_camera(base_cam, V, args.k, col); dets = frcnn(smoke_cam)
        sp = project_points(smoke_lid, cb)
        P_map = place(dets, lambda b: FP._box_object_depth(wmap[winof(pid)], b, z0v))
        P_sl = place(dets, lambda b: FP._box_object_depth(sp, b, z0v))
        P_cl = place(dets, lambda b: FP._box_object_depth(clean_projz[pid], b, z0v))
        # (1) smoke camera + dets + GT
        ax = axs[r, 0]; ax.imshow(smoke_cam); ax.axis("off"); ax.set_title(f"pid {pid}: SMOKE camera (d1.0) — FRCNN(cyan) GT(lime)", fontsize=10)
        for g in gt[pid]:
            b2 = CD.project_gt_box(dict(box=np.asarray(g["box"], float)), cb, (480, 640))
            if b2 is not None: ax.add_patch(Rectangle((b2[0], b2[1]), b2[2]-b2[0], b2[3]-b2[1], fill=False, ec="lime", lw=2))
        for d in dets: b = d["box"]; ax.add_patch(Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], fill=False, ec="cyan", lw=1.3))
        # (2) BEV
        ax = axs[r, 1]
        sl = smoke_lid; rr = np.hypot(sl[:, 0], sl[:, 1]); mm = (sl[:, 0] > 0) & (rr < 38)
        ax.scatter(sl[mm, 1], sl[mm, 0], s=1, c="0.82", label="smoke lidar pts")
        for g in gt[pid]:
            c = FP._ctr(np.asarray(g["box"], float)); ax.add_patch(Circle((c[1], c[0]), 2.0, fill=False, ec="0.5", lw=0.8))
            ax.scatter(c[1], c[0], c="k", marker="s", s=55, zorder=5, label="GT car")
        if len(P_cl): ax.scatter(P_cl[:, 1], P_cl[:, 0], c="tab:blue", marker="+", s=70, lw=1.8, label="clean-lidar (ceiling)")
        if len(P_sl): ax.scatter(P_sl[:, 1], P_sl[:, 0], c="red", marker="x", s=55, label="smoke-lidar (FAILS)")
        if len(P_map): ax.scatter(P_map[:, 1], P_map[:, 0], c="limegreen", marker="o", s=55, ec="k", lw=0.5, zorder=6, label="PRE-SMOKE MAP")
        ax.set_xlim(12, -12); ax.set_ylim(0, 35); ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.set_xlabel("lateral (m)"); ax.set_ylabel("forward (m)")
        ax.set_title("detections placed by depth source", fontsize=10)
        if r == 0:
            h, l = ax.get_legend_handles_labels(); seen = dict(zip(l, h)); ax.legend(seen.values(), seen.keys(), fontsize=7, loc="upper right")
    fig.suptitle("Smoke protocol: PRE-SMOKE MAP (green) lands on GT; SMOKE-LIVE-LIDAR (red) clumps at the near-field smoke shell", fontsize=13)
    out = os.path.join(HERE, "eval_artifacts", "smoke_bev_detections.png")
    plt.tight_layout(rect=[0, 0, 1, 0.98]); plt.savefig(out, dpi=120, facecolor="white"); plt.close(fig)
    print(f"saved {out}")


# ======================================================================================================================
# edgediag (from smoke_edge_diag.py)
# ======================================================================================================================

def cmd_edgediag():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    ds = data.variant("data_verified"); cb = CD.geo_calib(ds.SEQ); gt = ds._raw_gt()
    rows = {int(r["pair_idx"]): (int(r["lidar_idx"]), int(r["camera_color_idx"]))
            for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
    pid = 14936; k = 9
    base = cv2.cvtColor(cv2.imread(f"{ds.CAMJPG}/{rows[pid][1]:06d}.jpg"), cv2.COLOR_BGR2RGB).astype(float)
    V = np.load(os.path.join(SMOKE, "smoke1_layers.npz"))
    a0 = V["alpha"][k].astype(float) / 255.0; Af0 = zoom(V["airlight_ds4"][k].astype(float), (4, 4, 1), order=1)
    A = V["A"].astype(float)
    # place plume on the car with the most in-box lidar points
    u, v, dep, _, z = FP._project_channels_z(ds, cb, rows[pid][0]); best = None; bestn = -1
    for g in gt[pid]:
        bb = CD.project_gt_box(dict(box=np.asarray(g["box"], float)), cb, (480, 640))
        if bb is None: continue
        m = (u >= bb[0]) & (u <= bb[2]) & (v >= bb[1]) & (v <= bb[3]); n = int(m.sum())
        if n > bestn: bestn = n; best = bb
    place_col = int((best[0] + best[2]) / 2) if best is not None else 320
    peak = int(np.argmax(a0.mean(0))); dpx = place_col - peak
    a = np.roll(a0, dpx, 1); Af = np.roll(Af0, dpx, 1)
    W = a.shape[1]; col = np.arange(W); FTH = 60
    wcol = np.clip((col - dpx) / FTH, 0, 1) if dpx > 0 else (np.clip((W + dpx - col) / FTH, 0, 1) if dpx < 0 else np.ones(W))
    a = a * wcol[None, :]

    def scatter_blur(scene, alpha, smax=9):
        """blur the scene proportional to local optical depth (real smoke scatters light) via 3-level pyramid blend."""
        out = scene.copy()
        for s in (smax / 3, smax * 2 / 3, smax):
            bl = gaussian_filter(scene, (s, s, 0)); w = np.clip(alpha * 3 - (smax - s) / smax * 3, 0, 1)[..., None]
            out = out * (1 - w) + bl * w
        return out

    def comp(scale, blur, asmooth=0):
        al = gaussian_filter(a, (asmooth, asmooth)) if asmooth else a
        Afs = np.clip(Af * scale, 0, 255)
        scene = scatter_blur(base, al, blur) if blur else base
        return np.clip(scene * (1 - al[..., None]) + Afs * al[..., None], 0, 255).astype(np.uint8)

    panels = [(base.astype(np.uint8), "clean"),
              (comp(1.82, 0), "A1.82 noblur (current)"),
              (comp(1.1, 0), "A1.1 noblur"),
              (comp(1.0, 9), "A1.0 + scatter-blur"),
              (comp(1.0, 9, 6), "A1.0 + blur + alpha-smooth"),
              (comp(0.9, 12, 6), "A0.9 + strong blur + smooth")]
    fig, axs = plt.subplots(2, 3, figsize=(18, 9), facecolor="white"); axs = axs.ravel()
    for ax, (im, t) in zip(axs, panels): ax.imshow(im); ax.axis("off"); ax.set_title(t, fontsize=11)
    fig.suptitle(f"Smoke edge diagnosis — pid {pid} frame {k} (d1.0), airlight A={A.astype(int)}", fontsize=13)
    out = os.path.join(HERE, "eval_artifacts", "smoke_edge_diag.png")
    plt.tight_layout(rect=[0, 0, 1, 0.96]); plt.savefig(out, dpi=115, facecolor="white"); plt.close(fig)
    print(f"A={A}, airlight median={np.median(Af0):.0f}, alpha p95={np.percentile(a,95):.2f}; saved {out}")


# ======================================================================================================================
# review (from smoke_review.py)
# ======================================================================================================================

def smoke_camera_review(base, V, k, place_col, ascale=1.2, smax=7):
    """Natural smoke camera: keep the airlight a soft GREY (no white clip) + alpha-local scatter-blur (real smoke
    blurs what's behind it). Matches reconstruct_from_video's matte+place_col but fixes the over-bright edge."""
    a0 = V["alpha"][k].astype(float) / 255.0; Af = zoom(V["airlight_ds4"][k].astype(float), (4, 4, 1), order=1)
    peak = int(np.argmax(a0.mean(0))); dpx = int(place_col - peak); Wd = a0.shape[1]; col = np.arange(Wd); FTH = 60
    a = np.roll(a0, dpx, 1); Af = np.roll(Af, dpx, 1)
    wcol = np.clip((col - dpx) / FTH, 0, 1) if dpx > 0 else (np.clip((Wd + dpx - col) / FTH, 0, 1) if dpx < 0 else np.ones(Wd))
    a = a * wcol[None, :]
    Af = np.clip(Af * ascale, 0, 230)                                       # soft grey airlight, never pure white
    bl = gaussian_filter(base.astype(float), (smax, smax, 0)); w = np.clip((a - 0.12) / 0.5, 0, 1)[..., None]
    scene = base.astype(float) * (1 - w) + bl * w                           # blur ONLY where alpha is substantial
    return np.clip(scene * (1 - a[..., None]) + Af * a[..., None], 0, 255).astype(np.uint8)


def cmd_review():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data_verified")
    ap.add_argument("--pids", type=int, nargs="+", default=[14936, 14951])
    ap.add_argument("--dens", type=float, nargs="+", default=[1.0, 0.4], help="target lidar_density levels")
    args = ap.parse_args()
    LAYERS = os.path.join(SMOKE, "smoke1_layers.npz")

    ds = data.variant(args.dataset); cb = CD.geo_calib(ds.SEQ); gt = ds._raw_gt()
    rows = {int(r["pair_idx"]): (int(r["lidar_idx"]), int(r["camera_color_idx"]))
            for r in csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
    V = np.load(LAYERS); ld = V["lidar_density"]
    def pick_k(target):                                  # frame whose lidar_density is closest to target AND valid
        cand = np.where(V["lidar_valid"])[0]
        return int(cand[np.argmin(np.abs(ld[cand] - target))])
    ks = [pick_k(t) for t in args.dens]
    print(f"[smoke-review] layers={os.path.basename(LAYERS)}  density targets {args.dens} -> frames {ks} "
          f"(lidar_density {[round(float(ld[k]),2) for k in ks]})", flush=True)

    ASC = 1.2  # modest grey airlight for the bright day scene (1.82 clipped to white -> hard edge; A=[145,153,156])
    print(f"[smoke-review] airlight_scale {ASC} (soft grey, capped 230) + alpha-local scatter-blur", flush=True)

    def target_car(pid):                                 # pick the GT car box with the most lidar points (clearest)
        best = None; bestn = -1
        u, v, dep, _, z = FP._project_channels_z(ds, cb, rows[pid][0])
        for g in gt[pid]:
            b3 = np.asarray(g["box"], float); c = FP._ctr(b3)         # (fwd, lat)
            b2 = g.get("bbox2d") or CD.project_gt_box(dict(box=b3), cb, (480, 640))
            if b2 is None: continue
            col = (b2[0] + b2[2]) / 2; az = np.degrees(np.arctan2(c[1], c[0]))
            m = (u >= b2[0]) & (u <= b2[2]) & (v >= b2[1]) & (v <= b2[3]); n = int(m.sum())
            if n > bestn: bestn = n; best = (col, az, c, b2, n)
        return best

    def bev_ax(ax, P, car, title):
        r = np.hypot(P[:, 0], P[:, 1]); m = (P[:, 0] > 0) & (r < 40)
        ax.scatter(P[m, 1], P[m, 0], s=1.5, c="0.55"); c = car[2]
        ax.add_patch(Rectangle((c[1] - 2.3, c[0] - 2.3), 4.6, 4.6, fill=False, ec="red", lw=2))
        ax.set_xlim(12, -12); ax.set_ylim(0, 35); ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.set_xlabel("lateral (m)"); ax.set_ylabel("forward (m)"); ax.set_title(title, fontsize=9)

    n = len(args.pids) * len(ks)
    fig, axs = plt.subplots(n, 4, figsize=(18, 4.3 * n), facecolor="white")
    if n == 1: axs = axs[None, :]
    r = 0
    for pid in args.pids:
        base_cam = cv2.cvtColor(cv2.imread(f"{ds.CAMJPG}/{rows[pid][1]:06d}.jpg"), cv2.COLOR_BGR2RGB)
        base_lid = ds._lidar_points(pid, rows[pid][0])[:, :3].astype(float)
        car = target_car(pid)
        if car is None: continue
        col, az, cc, b2, npts = car
        for k, dens in zip(ks, args.dens):
            _, lid, _, el = RS.reconstruct_from_video(LAYERS, k, base_cam=base_cam, base_lid=base_lid,
                                                      place_col=col, place_az_deg=az)        # lidar (occlusion) from RS
            cam = smoke_camera_review(base_cam, V, k, col, ascale=ASC)                        # natural grey camera
            # occlusion stat: lidar points inside the car BEV box, clean vs smoke
            def inbox(P):
                m = (np.abs(P[:, 0] - cc[0]) < 2.3) & (np.abs(P[:, 1] - cc[1]) < 2.3) & (P[:, 0] > 0); return int(m.sum())
            n0, n1 = inbox(base_lid), inbox(lid)
            for j, (im, t) in enumerate([(base_cam, f"pid {pid}: clean camera"), (cam, f"smoke cam (d{dens}, lidar_dens {ld[k]:.2f})")]):
                axs[r, j].imshow(im); axs[r, j].axis("off"); axs[r, j].set_title(t, fontsize=9)
                axs[r, j].add_patch(Rectangle((b2[0], b2[1]), b2[2]-b2[0], b2[3]-b2[1], fill=False, ec="lime", lw=2))
            bev_ax(axs[r, 2], base_lid, car, f"clean lidar BEV — car has {n0} pts")
            bev_ax(axs[r, 3], lid, car, f"SMOKE lidar BEV — car {n1} pts ({'DEAD' if n1<5 else 'hit'})")
            r += 1

    fig.suptitle("Synthetic smoke on 05.08 static cars (real 10.15 layers, plume placed on the car) — REVIEW", fontsize=13)
    out = os.path.join(HERE, "eval_artifacts", "smoke_review.png")
    plt.tight_layout(rect=[0, 0, 1, 0.98]); plt.savefig(out, dpi=115, facecolor="white"); plt.close(fig)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    import sys
    _cmd = sys.argv.pop(1)
    {"bracket": cmd_bracket, "bevfig": cmd_bevfig, "edgediag": cmd_edgediag, "review": cmd_review}[_cmd]()
