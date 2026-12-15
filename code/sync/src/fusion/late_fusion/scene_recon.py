"""Scene reconstruction #2 — the radar TEMPORAL-MEDIAN STATIC MAP, kept instead of thrown away.

tempcfar computes the per-cell temporal median of the radar BEV to SUBTRACT it (static clutter kills detection
precision). This module keeps that median as the product: with a quasi-static ego (frame-to-frame phase shift
0.0), the per-cell temporal median over a window IS a radar reconstruction of the static scene — walls, poles,
parked cars — i.e. detection's false positives are reconstruction's true positives. Movers average out of the
median and live in the foreground (frame − median), which is exactly what the detection/tracking stack consumes.

Decomposition:   scene(t) = STATIC MAP (radar temporal median)  +  movers (foreground)  [+ camera semantics later]

Validation: the lidar static map (per-cell above-ground occupancy, median over the same window) is the geometry
reference. Metrics: precision/recall of the radar static cells vs lidar structure (±1 cell tolerance), by range.

CLI:  python scene_recon.py static [--pid0 16915 --pid1 17000] [--dataset data_verified_night] [--topq 90]
Out:  eval_artifacts/scene_static_fig.png
"""
import os, sys, argparse, data
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fusion as FP
from voxel_detector import GRID, CELL
FMIN, FMAX, LMIN, LMAX = GRID
H = int(round((FMAX - FMIN) / CELL)); W = int(round((LMAX - LMIN) / CELL))

def lidar_occ(pts, z0, zmargin=0.3):
    """per-cell count of ABOVE-GROUND lidar points -> (H,W). Structure cells, ground removed."""
    g = np.zeros((H, W), np.float32); p = np.asarray(pts, float)
    m = (p[:, 0] >= FMIN) & (p[:, 0] < FMAX) & (p[:, 1] >= LMIN) & (p[:, 1] < LMAX) & (p[:, 2] > z0 + zmargin)
    gx = ((p[m, 0] - FMIN) / CELL).astype(int); gy = ((p[m, 1] - LMIN) / CELL).astype(int)
    np.add.at(g, (gx, gy), 1.0); return g

def dilate(b):
    d = b.copy()
    d[1:] |= b[:-1]; d[:-1] |= b[1:]; d[:, 1:] |= b[:, :-1]; d[:, :-1] |= b[:, 1:]
    d[1:, 1:] |= b[:-1, :-1]; d[1:, :-1] |= b[:-1, 1:]; d[:-1, 1:] |= b[1:, :-1]; d[:-1, :-1] |= b[1:, 1:]
    return d

def paint(a):
    """CAMERA PAINTING: texture the radar static map with camera RGB. For every static cell, project a vertical
    strip (ground..+2.5 m at the cell's BEV position) into the colour image via inv(camera_to_lidar); the strip's
    median colour paints the cell. Radar places the structure, camera says what it looks like — the camera is
    never asked for depth (RGB-only principle); out-of-FOV cells stay radar-navy."""
    import camera_detector as CD
    ds = data.variant(a.dataset)
    R = np.asarray(getattr(ds, "RADAR_R", np.eye(4)), float); cb = CD.geo_calib(ds.SEQ)
    ci = cb["color_intrinsics"]; T = np.linalg.inv(np.array(cb["camera_to_lidar"], float))
    fx, fy, cx, cy = ci["fx"], ci["fy"], ci["cx"], ci["cy"]; IH, IW = int(ci["height"]), int(ci["width"])
    print(f"[paint] loading frames {a.pid0}-{a.pid1} ({a.dataset}) ...", flush=True)
    frames = [f for f in ds.load_frames() if a.pid0 <= f["pid"] <= a.pid1]
    z0 = float(np.percentile(np.concatenate([f["lidar_pts"][:, 2] for f in frames[:10]]), 5))
    rs = np.stack([FP.radar_raster(f["radar_bev"], f["fa"], f["la"], R) for f in frames])
    static_r = np.median(np.log1p(np.maximum(rs, 0)), 0)
    nz = static_r[static_r > 0]
    cells = static_r >= np.percentile(nz, a.topq)                                 # structure cells to paint
    softc = (static_r >= np.percentile(nz, 70)) & ~cells                           # mid-power cells (dim paint)
    mid = frames[len(frames) // 2]; img = mid["cam"].astype(np.float32)
    gain = 220.0 / max(np.percentile(img, 99), 1.0)                                # night exposure lift
    img_l = np.clip(img * gain, 0, 255)
    ZS = z0 + np.linspace(0.3, 2.5, 6)
    canvas = np.full((H, W, 3), 245, np.uint8)                                     # light background
    stats = dict(painted=0, oofov=0)
    for gx, gy in zip(*np.where(cells | softc)):
        fwd = FMIN + (gx + .5) * CELL; lat = LMIN + (gy + .5) * CELL
        cols = []
        for z in ZS:
            p = T @ np.array([fwd, lat, z, 1.0])
            if p[2] <= 0.3: continue
            u = fx * p[0] / p[2] + cx; v = fy * p[1] / p[2] + cy
            if 0 <= u < IW and 0 <= v < IH: cols.append(img_l[int(v), int(u)])
        if cols:
            c = np.median(np.stack(cols), 0)
            if softc[gx, gy]: c = 0.45 * c + 0.55 * 245                            # dim the mid-power paint
            canvas[gx, gy] = c.astype(np.uint8); stats["painted"] += 1
        else:
            canvas[gx, gy] = (40, 40, 110) if cells[gx, gy] else (170, 170, 210)   # out-of-FOV: radar-navy
            stats["oofov"] += 1
    print(f"[paint] cells {int(cells.sum())} strong + {int(softc.sum())} soft; painted {stats['painted']}, out-of-FOV {stats['oofov']}")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.2))
    axs[0].imshow(np.clip(mid["cam"] * gain / 255.0, 0, 1)); axs[0].set_title(f"(a) camera (pid {mid['pid']}, exposure-lifted)"); axs[0].axis("off")
    nzc = np.clip(static_r, np.percentile(nz, 55), np.percentile(nz, 99.7))
    axs[1].imshow(nzc, origin="lower", extent=[LMIN, LMAX, FMIN, FMAX], cmap="viridis", aspect="equal")
    axs[1].set_title("(b) radar static map (median power)"); axs[1].set_xlabel("lateral (m)"); axs[1].set_ylabel("forward (m)")
    axs[2].imshow(canvas, origin="lower", extent=[LMIN, LMAX, FMIN, FMAX], aspect="equal")
    axs[2].set_title("(c) CAMERA-PAINTED static map — radar places, camera textures\n(navy = structure outside camera FOV)")
    axs[2].set_xlabel("lateral (m)"); axs[2].set_ylabel("forward (m)")
    fig.suptitle(f"Camera painting of the radar static scene map — {a.dataset}, window {a.pid0}-{a.pid1}", fontsize=13)
    out = os.path.join(HERE, "eval_artifacts", f"scene_paint_{ds.SEQ.replace('.', '')}.png")
    plt.tight_layout(rect=[0, 0, 1, 0.94]); plt.savefig(out, dpi=120, facecolor="white"); plt.close(fig)
    print(f"saved {out}", flush=True)

def splat(a):
    """GS-lite scene twin (solution A): BILLBOARD GAUSSIANS on the radar static map, coloured by camera painting,
    rendered with a pure-torch splatter (no CUDA). Geometry comes from radar (quasi-static ego -> photometric
    optimisation cannot recover depth, so none is attempted); camera supplies appearance only. Structure cells get
    a vertical stack of Gaussians (each coloured at ITS height from the image); in-FOV ground cells get flat ground
    Gaussians. Eval: PSNR vs held-out frames (baseline: temporal-mean image) + a novel-view render (the capability
    a flat painted map cannot offer)."""
    import torch, camera_detector as CD
    ds = data.variant(a.dataset)
    R = np.asarray(getattr(ds, "RADAR_R", np.eye(4)), float); cb = CD.geo_calib(ds.SEQ)
    ci = cb["color_intrinsics"]; T = np.linalg.inv(np.array(cb["camera_to_lidar"], float))
    fx, fy, cx, cy = ci["fx"], ci["fy"], ci["cx"], ci["cy"]; IH, IW = int(ci["height"]), int(ci["width"])
    print(f"[splat] loading frames {a.pid0}-{a.pid1} ({a.dataset}) ...", flush=True)
    frames = [f for f in ds.load_frames() if a.pid0 <= f["pid"] <= a.pid1]
    z0 = float(np.percentile(np.concatenate([f["lidar_pts"][:, 2] for f in frames[:10]]), 5))
    rs = np.stack([FP.radar_raster(f["radar_bev"], f["fa"], f["la"], R) for f in frames])
    static_r = np.median(np.log1p(np.maximum(rs, 0)), 0); nz = static_r[static_r > 0]
    cells = static_r >= np.percentile(nz, a.topq); softc = (static_r >= np.percentile(nz, 70)) & ~cells
    mid = frames[len(frames) // 2]; img = mid["cam"].astype(np.float32)
    gain = 220.0 / max(np.percentile(img, 99), 1.0); img_l = np.clip(img * gain, 0, 255)
    def sample(fwd, lat, z):
        p = T @ np.array([fwd, lat, z, 1.0])
        if p[2] <= 0.3: return None
        u = fx * p[0] / p[2] + cx; v = fy * p[1] / p[2] + cy
        return img_l[int(v), int(u)] if (0 <= u < IW and 0 <= v < IH) else None
    G = []                                                                      # (pos3, rgb, opacity, sh, sv)
    ZS = z0 + np.linspace(0.4, 2.4, 4)
    for gx, gy in zip(*np.where(cells | softc)):                                 # structure billboards
        fwd = FMIN + (gx + .5) * CELL; lat = LMIN + (gy + .5) * CELL
        for z in ZS:
            c = sample(fwd, lat, z); c = np.array([120, 120, 140.]) if c is None else c
            G.append(((fwd, lat, z), c / 255.0, 0.85 if cells[gx, gy] else 0.45, 0.30, 0.38))
    occ = cells | softc
    for gx in range(H):                                                          # in-FOV ground carpet
        for gy in range(W):
            if occ[gx, gy]: continue
            fwd = FMIN + (gx + .5) * CELL; lat = LMIN + (gy + .5) * CELL
            if np.hypot(fwd, lat) > 24: continue
            c = sample(fwd, lat, z0 + 0.02)
            if c is not None: G.append(((fwd, lat, z0 + 0.02), c / 255.0, 0.8, 0.33, 0.05))
    print(f"[splat] {len(G)} gaussians ({int((cells|softc).sum())} structure cells x{len(ZS)} + ground)", flush=True)
    pos = torch.tensor(np.array([g[0] for g in G]), dtype=torch.float32)
    col = torch.tensor(np.array([g[1] for g in G]), dtype=torch.float32)
    opa = torch.tensor([g[2] for g in G]); sh = torch.tensor([g[3] for g in G]); sv = torch.tensor([g[4] for g in G])
    Tl2c = torch.tensor(T, dtype=torch.float32); S = 2                            # render at half res
    RH2, RW2 = IH // S, IW // S
    def render(yaw=0.0, dt=(0., 0., 0.)):
        cy_, sy_ = np.cos(-yaw), np.sin(-yaw)
        Rz = torch.tensor([[cy_, -sy_, 0], [sy_, cy_, 0], [0, 0, 1.]], dtype=torch.float32)
        P = (pos - torch.tensor(dt, dtype=torch.float32)) @ Rz.T                   # move the RIG by dt, yaw
        Pc = (Tl2c[:3, :3] @ P.T).T + Tl2c[:3, 3]
        zc = Pc[:, 2]; vis = zc > 0.5
        u = (fx * Pc[:, 0] / zc + cx) / S; v = (fy * Pc[:, 1] / zc + cy) / S
        ru = (fx * sh / zc / S).clamp(0.6, 25); rv = (fy * sv / zc / S).clamp(0.6, 25)
        canvas = torch.full((RH2, RW2, 3), 0.35); alpha = torch.zeros(RH2, RW2)
        order = torch.argsort(-zc)                                               # back -> front
        for i in order:
            if not vis[i]: continue
            ui, vi, rui, rvi = float(u[i]), float(v[i]), float(ru[i]), float(rv[i])
            x0, x1 = int(max(0, ui - 3 * rui)), int(min(RW2 - 1, ui + 3 * rui))
            y0, y1 = int(max(0, vi - 3 * rvi)), int(min(RH2 - 1, vi + 3 * rvi))
            if x1 <= x0 or y1 <= y0: continue
            gy_, gx_ = torch.meshgrid(torch.arange(y0, y1 + 1, dtype=torch.float32),
                                      torch.arange(x0, x1 + 1, dtype=torch.float32), indexing="ij")
            g = torch.exp(-0.5 * (((gx_ - ui) / rui) ** 2 + ((gy_ - vi) / rvi) ** 2)) * float(opa[i])
            reg = canvas[y0:y1 + 1, x0:x1 + 1]
            canvas[y0:y1 + 1, x0:x1 + 1] = reg * (1 - g[..., None]) + col[i] * g[..., None]
            alpha[y0:y1 + 1, x0:x1 + 1] = alpha[y0:y1 + 1, x0:x1 + 1] * (1 - g) + g
        return canvas.numpy(), alpha.numpy()
    import cv2
    rnd0, alp = render()
    # ---- photometric eval on held-out frames (exclude the painted mid frame) ----
    mean_img = np.mean([np.clip(f["cam"].astype(np.float32) * gain, 0, 255) for f in frames], 0) / 255.0
    mean_s = cv2.resize(mean_img, (RW2, RH2))
    def psnr(aa, bb, m=None):
        d = (aa - bb) ** 2
        if m is not None: d = d[m]
        return float(10 * np.log10(1.0 / max(d.mean(), 1e-9)))
    cov = alp > 0.15; ps_r = []; ps_m = []
    for f in frames[::10]:
        if f["pid"] == mid["pid"]: continue
        tgt = cv2.resize(np.clip(f["cam"].astype(np.float32) * gain, 0, 255) / 255.0, (RW2, RH2))
        ps_r.append((psnr(rnd0, tgt), psnr(rnd0, tgt, cov))); ps_m.append((psnr(mean_s, tgt), psnr(mean_s, tgt, cov)))
    pr = np.mean(ps_r, 0); pm = np.mean(ps_m, 0)
    print(f"[splat] held-out PSNR  render: full {pr[0]:.1f} dB / covered {pr[1]:.1f} dB   "
          f"temporal-mean baseline: {pm[0]:.1f} / {pm[1]:.1f} dB   (coverage {cov.mean():.0%})", flush=True)
    rnd_nv, _ = render(yaw=np.radians(12), dt=(0.0, 1.2, 0.0))                    # novel view: +1.2 m lateral, 12 deg yaw
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(21, 5))
    axs[0].imshow(np.clip(mid["cam"] * gain / 255.0, 0, 1)); axs[0].set_title(f"(a) real camera (pid {mid['pid']})")
    axs[1].imshow(np.clip(rnd0, 0, 1)); axs[1].set_title(f"(b) splat render, SAME pose\nPSNR {pr[0]:.1f} dB (mean-img baseline {pm[0]:.1f})")
    axs[2].imshow(np.clip(rnd_nv, 0, 1)); axs[2].set_title("(c) NOVEL VIEW (+1.2 m lateral, +12°)\n— what the flat painted map cannot do")
    bev = np.full((H, W, 3), 0.96)
    for (p3, c, o, _, _) in G:
        gx = int((p3[0] - FMIN) / CELL); gy = int((p3[1] - LMIN) / CELL)
        if 0 <= gx < H and 0 <= gy < W: bev[gx, gy] = np.minimum(bev[gx, gy], c)
    axs[3].imshow(bev, origin="lower", extent=[LMIN, LMAX, FMIN, FMAX], aspect="equal")
    axs[3].set_title(f"(d) gaussian BEV ({len(G)} splats)"); axs[3].set_xlabel("lateral (m)"); axs[3].set_ylabel("forward (m)")
    for ax in axs[:3]: ax.axis("off")
    fig.suptitle(f"GS-lite scene twin — radar geometry + camera appearance, pure-torch splatter ({a.dataset} {a.pid0}-{a.pid1})", fontsize=13)
    out = os.path.join(HERE, "eval_artifacts", f"scene_splat_{ds.SEQ.replace('.', '')}.png")
    plt.tight_layout(rect=[0, 0, 1, 0.93]); plt.savefig(out, dpi=120, facecolor="white"); plt.close(fig)
    print(f"saved {out}", flush=True)

def gsfit(a):
    """Solution B (lite): LIDAR-FITTED Gaussian twin. Gaussians initialised ON the lidar points (geometry = lidar,
    never optimised — zero-parallax data cannot improve it photometrically); colours+opacities FITTED by gradient
    descent against the camera (differentiable normalised splatting; footprints precomputed once for the fixed
    pose -> the fit is a fast sparse-compositing optimisation, Mac-feasible, no CUDA). This is the offline
    pre-smoke twin of the smoke protocol: at runtime radar movers keep it alive when lidar/camera degrade.
    Full-gsplat (position opt, densification, SH) only pays with ego motion -> cluster path, not this data."""
    import torch, camera_detector as CD
    ds = data.variant(a.dataset); cb = CD.geo_calib(ds.SEQ)
    ci = cb["color_intrinsics"]; T = np.linalg.inv(np.array(cb["camera_to_lidar"], float))
    fx, fy, cx, cy = ci["fx"], ci["fy"], ci["cx"], ci["cy"]; IH, IW = int(ci["height"]), int(ci["width"])
    print(f"[gsfit] loading frames {a.pid0}-{a.pid1} ({a.dataset}) ...", flush=True)
    frames = [f for f in ds.load_frames() if a.pid0 <= f["pid"] <= a.pid1]
    mid = frames[len(frames) // 2]
    gain = 220.0 / max(np.percentile(mid["cam"].astype(np.float32), 99), 1.0)
    # ---- lidar-initialised gaussians: MULTI-FRAME STATIC AGGREGATION (lidar analog of the radar median) ----
    # Sample a.agg frames across the window; a voxel is STATIC iff occupied in >= ceil(agg/2) of them — movers and
    # dropped-return speckle fail persistence, occlusion shadows from any single vantage get filled by the others.
    VX = 0.12
    def keys_of(pts):
        q = np.round(pts / VX).astype(np.int64) + 2000
        return q[:, 0] * 16_000_000 + q[:, 1] * 4000 + q[:, 2]
    sel = frames[::max(1, len(frames) // max(a.agg, 1))][:max(a.agg, 1)]
    allpts = []; allkeys = []; frame_keysets = []
    for f in sel:
        pts = f["lidar_pts"][:, :3].astype(np.float64)
        rng = np.hypot(pts[:, 0], pts[:, 1]); pts = pts[(rng > 1.2) & (rng < 45)]
        k = keys_of(pts); allpts.append(pts); allkeys.append(k); frame_keysets.append(np.unique(k))
    if len(sel) > 1:
        uk, cnt = np.unique(np.concatenate(frame_keysets), return_counts=True)
        persistent = uk[cnt >= max(2, (len(sel) + 1) // 2)]                        # static voxels only
        pool = np.concatenate(allpts); poolk = np.concatenate(allkeys)
        m = np.isin(poolk, persistent); pool = pool[m]; poolk = poolk[m]
        _, idx = np.unique(poolk, return_index=True); P = pool[idx]
        print(f"[gsfit] aggregation: {len(sel)} frames -> {len(persistent)} static voxels "
              f"({len(P)} pts; movers/speckle dropped by persistence)", flush=True)
    else:
        P = allpts[0]; _, idx = np.unique(allkeys[0], return_index=True); P = P[idx]
    Pc = (T @ np.c_[P, np.ones(len(P))].T).T[:, :3]; front = Pc[:, 2] > 0.3
    u = fx * Pc[:, 0] / np.maximum(Pc[:, 2], 1e-6) + cx; v = fy * Pc[:, 1] / np.maximum(Pc[:, 2], 1e-6) + cy
    infov = front & (u >= 0) & (u < IW) & (v >= 0) & (v < IH)
    P = P[infov]; u = u[infov]; v = v[infov]
    img_l = np.clip(mid["cam"].astype(np.float32) * gain, 0, 255) / 255.0
    col0 = img_l[v.astype(int), u.astype(int)]
    rr = np.hypot(P[:, 0], P[:, 1]); scale = 0.09 + 0.004 * rr                     # bigger splats far (sampling density)
    print(f"[gsfit] {len(P)} lidar gaussians (in-FOV, voxel 0.12 m)", flush=True)
    S = 2; RH2, RW2 = IH // S, IW // S
    def footprints(yaw=0.0, dt=(0., 0., 0.)):
        cy_, sy_ = np.cos(-yaw), np.sin(-yaw)
        Rz = np.array([[cy_, -sy_, 0], [sy_, cy_, 0], [0, 0, 1.]])
        Pl = (P - np.asarray(dt)) @ Rz.T
        Pc = (T[:3, :3] @ Pl.T).T + T[:3, 3]; z = Pc[:, 2]
        ok = z > 0.5
        uu = (fx * Pc[:, 0] / np.maximum(z, 1e-6) + cx) / S; vv = (fy * Pc[:, 1] / np.maximum(z, 1e-6) + cy) / S
        rad = np.clip(fx * scale / np.maximum(z, 1e-6) / S, 0.7, 7.0)
        gi = []; pi = []; wv = []
        for i in np.where(ok)[0]:
            r = rad[i]; x0, x1 = int(max(0, uu[i] - 2.2 * r)), int(min(RW2 - 1, uu[i] + 2.2 * r))
            y0, y1 = int(max(0, vv[i] - 2.2 * r)), int(min(RH2 - 1, vv[i] + 2.2 * r))
            if x1 < x0 or y1 < y0: continue
            xs = np.arange(x0, x1 + 1); ys = np.arange(y0, y1 + 1)
            gxx, gyy = np.meshgrid(xs, ys)
            w = np.exp(-0.5 * (((gxx - uu[i]) / r) ** 2 + ((gyy - vv[i]) / r) ** 2)).ravel()
            keep = w > 0.05
            pix = (gyy.ravel() * RW2 + gxx.ravel())[keep]
            gi.append(np.full(keep.sum(), i)); pi.append(pix); wv.append(w[keep] / (z[i] ** 0.5))   # mild near-favour
        return (torch.tensor(np.concatenate(gi)), torch.tensor(np.concatenate(pi)),
                torch.tensor(np.concatenate(wv), dtype=torch.float32))
    gi, pi, wv = footprints()
    tgt_full = np.mean([np.clip(f["cam"].astype(np.float32) * gain, 0, 255) for f in frames], 0) / 255.0
    import cv2
    tgt = torch.tensor(cv2.resize(tgt_full, (RW2, RH2)).reshape(-1, 3), dtype=torch.float32)
    c = torch.tensor(col0, dtype=torch.float32, requires_grad=True)
    ol = torch.zeros(len(P), requires_grad=True)
    opt = torch.optim.Adam([c, ol], lr=0.03)
    npix = RH2 * RW2
    def composite(gi, pi, wv):
        w = wv * torch.sigmoid(ol)[gi]
        num = torch.zeros(npix, 3).index_add_(0, pi, w[:, None] * c.clamp(0, 1)[gi])
        den = torch.zeros(npix).index_add_(0, pi, w)
        return num / (den[:, None] + 1e-4), den
    for it in range(a.iters):
        img, den = composite(gi, pi, wv)
        m = den > 0.05
        loss = ((img - tgt)[m] ** 2).mean()
        loss.backward(); opt.step(); opt.zero_grad()
        if it % 100 == 0: print(f"  it{it} mse {float(loss):.5f}", flush=True)
    with torch.no_grad():
        img0, den0 = composite(gi, pi, wv)
        r0 = img0.reshape(RH2, RW2, 3).numpy(); cov = (den0 > 0.05).reshape(RH2, RW2).numpy()
    ps = []; psm = []
    mean_s = cv2.resize(tgt_full, (RW2, RH2))
    for f in frames[::10]:
        if f["pid"] == mid["pid"]: continue
        t2 = cv2.resize(np.clip(f["cam"].astype(np.float32) * gain, 0, 255) / 255.0, (RW2, RH2))
        d = ((r0 - t2) ** 2)[cov].mean(); ps.append(10 * np.log10(1.0 / max(d, 1e-9)))
        d2 = ((mean_s - t2) ** 2)[cov].mean(); psm.append(10 * np.log10(1.0 / max(d2, 1e-9)))
    print(f"[gsfit] held-out PSNR (covered {cov.mean():.0%}): twin {np.mean(ps):.1f} dB   mean-img bound {np.mean(psm):.1f} dB   (GS-lite A was 14.2)", flush=True)
    with torch.no_grad():
        gi2, pi2, wv2 = footprints(yaw=np.radians(12), dt=(0.0, 1.2, 0.0))
        imgn, _ = composite(gi2, pi2, wv2); rn = imgn.reshape(RH2, RW2, 3).numpy()
        gi3, pi3, wv3 = footprints(yaw=np.radians(-18), dt=(-1.0, -2.0, 0.3))
        imgf, _ = composite(gi3, pi3, wv3); rf = imgf.reshape(RH2, RW2, 3).numpy()
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(21, 5))
    axs[0].imshow(np.clip(mid["cam"] * gain / 255.0, 0, 1)); axs[0].set_title(f"(a) real camera (pid {mid['pid']})")
    axs[1].imshow(np.clip(r0, 0, 1)); axs[1].set_title(f"(b) LIDAR-GS twin, same pose — held-out PSNR {np.mean(ps):.1f} dB\n(A radar-twin: 14.2 · mean-image bound: {np.mean(psm):.1f})")
    axs[2].imshow(np.clip(rn, 0, 1)); axs[2].set_title("(c) novel view (+1.2 m, +12°)")
    axs[3].imshow(np.clip(rf, 0, 1)); axs[3].set_title("(d) novel view (−2 m lat, −1 m fwd, +0.3 m up, −18°)")
    for ax in axs: ax.axis("off")
    fig.suptitle(f"Solution B (lite): lidar-initialised Gaussian twin, camera-fitted appearance — {len(P)} splats, {a.dataset} {a.pid0}-{a.pid1}", fontsize=13)
    out = os.path.join(HERE, "eval_artifacts", f"scene_gsfit_{ds.SEQ.replace('.', '')}.png")
    plt.tight_layout(rect=[0, 0, 1, 0.92]); plt.savefig(out, dpi=120, facecolor="white"); plt.close(fig)
    print(f"saved {out}", flush=True)

def gsmove(a):
    """MOVING-window Gaussian twin: chained planar lidar odometry (canonical window.icp, 2D point-to-line)
    -> per-frame poses -> WORLD-frame static aggregation (persistence now fills vantage-locked shadows, because
    the vantage finally changes) -> colours+opacities fitted against MULTIPLE posed key frames -> evaluated at
    HELD-OUT poses. The metric story flips vs static windows: ego motion misaligns the temporal-mean image, but a
    correct 3D twin re-projects — the first setting where the twin can BEAT the mean-image baseline."""
    import torch, cv2, camera_detector as CD
    from window import icp as icp2d
    ds = data.variant(a.dataset); cb = CD.geo_calib(ds.SEQ)
    ci = cb["color_intrinsics"]; T = np.linalg.inv(np.array(cb["camera_to_lidar"], float))
    fx, fy, cx, cy = ci["fx"], ci["fy"], ci["cx"], ci["cy"]; IH, IW = int(ci["height"]), int(ci["width"])
    print(f"[gsmove] loading frames {a.pid0}-{a.pid1} ({a.dataset}) ...", flush=True)
    # minimal cam+lidar loader: works for ANY pid range (gsmove needs no GT/radar -> not limited to verified windows)
    import csv as _csv
    if a.pack:                                                                 # multiview pack: its own manifest + jpgs
        rowsc = {int(r["pid"]): (None, int(r["lidar_idx"]))
                 for r in _csv.DictReader(open(os.path.join(a.pack, "manifest.csv")))}
        jpg_of = lambda p, ci_: os.path.join(a.pack, "color", f"p{p:06d}.jpg")
    else:
        rowsc = {int(r["pair_idx"]): (int(r["camera_color_idx"]), int(r["lidar_idx"]))
                 for r in _csv.DictReader(open(os.path.join(ds.RES, "camera_sync_pairs.csv")))}
        jpg_of = lambda p, ci_: f"{ds.CAMJPG}/{ci_:06d}.jpg"
    if a.geom == "radar":                                                      # radar geometry needs radar_bev -> full dataset loader
        frames = [f for f in ds.load_frames() if a.pid0 <= f["pid"] <= a.pid1]
    else:
        frames = []
        for p in range(a.pid0, a.pid1 + 1):
            if p not in rowsc: continue
            ci_, li_ = rowsc[p]
            im_ = cv2.imread(jpg_of(p, ci_))
            if im_ is None: continue
            frames.append(dict(pid=p, cam=cv2.cvtColor(im_, cv2.COLOR_BGR2RGB), lidar_pts=ds._lidar_points(p, li_)))
    n = len(frames); z0 = float(np.percentile(np.concatenate([f["lidar_pts"][:, 2] for f in frames[:5]]), 5))
    # ---- chained planar odometry (sensor_k -> world=frame0) ----
    def bevpts(f):
        P = f["lidar_pts"][:, :3]; r = np.hypot(P[:, 0], P[:, 1])
        Q = P[(r > 1.5) & (r < 40) & (P[:, 2] > z0 + 0.4)][:, :2]
        return Q[::max(1, len(Q) // 4000)]
    if a.noodom:                                                               # known-static window (image-verified): identity poses
        poses = [np.eye(4) for _ in range(n)]; disp = 0.0
        print(f"[gsmove] NOODOM: identity poses (static window) over {n} frames", flush=True)
    elif a.pack and os.path.exists(os.path.join(a.pack, "odometry.npz")):        # CANONICAL window.py odometry from the pack
        oz = np.load(os.path.join(a.pack, "odometry.npz"), allow_pickle=True)
        pmap = {int(p): oz["poses"][i] for i, p in enumerate(oz["pids"])}
        poses = []
        for f in frames:
            x, y, yaw = pmap[f["pid"]]
            Tk = np.eye(4); cy_, sy_ = np.cos(yaw), np.sin(yaw)
            Tk[:2, :2] = [[cy_, -sy_], [sy_, cy_]]; Tk[:2, 3] = (x, y); poses.append(Tk)
        yawtot = np.degrees(pmap[frames[-1]["pid"]][2] - pmap[frames[0]["pid"]][2])
        disp = float(np.hypot(*(poses[-1][:2, 3] - poses[0][:2, 3])))
        print(f"[gsmove] PACK odometry: net displacement {disp:.2f} m, yaw change {yawtot:+.1f} deg over {n} frames", flush=True)
    else:
        bevs = [bevpts(f) for f in frames]                                     # ALL kept alive: window._normals caches by id(B)
        poses = [np.eye(4)]; Rw = np.eye(2); tw = np.zeros(2); dR = np.eye(2); dt = np.zeros(2)
        for k in range(1, n):
            r = icp2d(bevs[k], bevs[k - 1], Rini=dR, tini=dt)
            if r is not None: dR, dt = r["R"], r["t"]
            Rw, tw = Rw @ dR, Rw @ dt + tw
            Tk = np.eye(4); Tk[:2, :2] = Rw; Tk[:2, 3] = tw; poses.append(Tk)
        disp = float(np.hypot(*poses[-1][:2, 3]))
        print(f"[gsmove] odometry: total ego displacement {disp:.2f} m over {n} frames", flush=True)
    # ---- world-frame static aggregation: TWO-TIER persistence (fine/strict near, coarse/relaxed far).
    # At range the beam spacing exceeds fine voxels, so the SAME far surface lands in different voxels every
    # frame and fails persistence -> far background vanished. Coarse far voxels restore it; movers still fail.
    def keyi(pts, vx):
        q = np.round(pts / vx).astype(np.int64) + 4000
        return q[:, 0] * 64_000_000 + q[:, 1] * 8000 + q[:, 2]
    _xclude = set()
    if a.deptheval:
        _K = sorted(set([0, n // 4, n // 2, 3 * n // 4, n - 1]))
        _xclude = set([k for k in range(2, n - 1, 3) if k not in _K][:8])      # HOLD scans NEVER enter the twin
        print(f"[gsmove] deptheval: excluding held-out scans {sorted(_xclude)} from aggregation", flush=True)
    def tier(lo, hi, vx_pers, thr, vx_keep):
        """persistence TESTED at vx_pers (must absorb intra-scan rotation smear at range), points RETAINED at
        vx_keep density (decoupled: a coarse test must not decimate the splat cloud)."""
        allp = []; allk = []; perkeys = []
        for k in [kk for kk in range(n) if kk not in _xclude]:
            P = frames[k]["lidar_pts"][:, :3].astype(np.float64)
            r = np.hypot(P[:, 0], P[:, 1]); P = P[(r > max(1.2, lo)) & (r < hi)]
            Pw_ = P @ poses[k][:3, :3].T + poses[k][:3, 3]
            kk = keyi(Pw_, vx_pers); allp.append(Pw_); allk.append(kk); perkeys.append(np.unique(kk))
        uk, cnt = np.unique(np.concatenate(perkeys), return_counts=True)
        persistent = uk[cnt >= thr]
        pool = np.concatenate(allp); poolk = np.concatenate(allk)
        m = np.isin(poolk, persistent); pool = pool[m]
        _, idx = np.unique(keyi(pool, vx_keep), return_index=True); return pool[idx]
    if a.geom == "radar":
        # RADAR geometry: CFAR BEV points (fwd,lat,power) in the lidar frame, LIFTED to vertical columns (radar has
        # no elevation -> assign each range a ground->+3 m column), world-aggregated with BEV persistence. Coarse
        # (~0.5 m cell), ~30 m wall, mover-filtered. The exact twin pipeline, radar swapped in for lidar geometry.
        import data as data_l2
        Rr = np.asarray(getattr(ds, "RADAR_R", np.eye(4)), float)
        HCOL = z0 + np.array([0.3, 0.9, 1.5, 2.1, 2.7])
        allp = []; allk = []; perkeys = []
        for k in range(n):
            rp = data_l2.radar_points(frames[k]["radar_bev"], frames[k]["la"], frames[k]["fa"], R=Rr)   # (M,3) fwd,lat,pw
            if len(rp) == 0: perkeys.append(np.array([], np.int64)); continue
            base = np.repeat(rp[:, :2], len(HCOL), 0); zz = np.tile(HCOL, len(rp))
            col = np.column_stack([base, zz])                                   # lifted columns, lidar frame
            Pw_ = col @ poses[k][:3, :3].T + poses[k][:3, 3]
            kk = keyi(Pw_, 0.5); allp.append(Pw_); allk.append(kk); perkeys.append(np.unique(kk))
        uk, cnt = np.unique(np.concatenate(perkeys), return_counts=True); persistent = uk[cnt >= 2]
        pool = np.concatenate(allp); poolk = np.concatenate(allk)
        m = np.isin(poolk, persistent); pool = pool[m]
        _, idx = np.unique(keyi(pool, 0.3), return_index=True); Pw = pool[idx]
        print(f"[gsmove] RADAR geometry: {len(Pw)} world points (columns, pers0.5>=2, keep0.3, {n} fr)", flush=True)
    else:
        Pnear = tier(1.2, 18, 0.08, 3, 0.08); Pfar = tier(18, 60, 0.60, 2, 0.18)
        Pw = np.vstack([Pnear, Pfar])
        print(f"[gsmove] {len(Pw)} world static points (near {len(Pnear)} pers0.08>=3 + far {len(Pfar)} pers0.60>=2/keep0.18 of {n} fr)", flush=True)
    # ---- colour init from the mid frame (fallback first/last) ----
    gains = {}; imgs = {}
    def img_of(k):
        if k not in imgs:
            g = 220.0 / max(np.percentile(frames[k]["cam"].astype(np.float32), 99), 1.0)
            gains[k] = g; imgs[k] = np.clip(frames[k]["cam"].astype(np.float32) * g, 0, 255) / 255.0
        return imgs[k]
    def proj(k, Pts):
        Ps = (Pts - poses[k][:3, 3]) @ poses[k][:3, :3]                          # world -> sensor_k (planar R)
        Pc = (T[:3, :3] @ Ps.T).T + T[:3, 3]; z = Pc[:, 2]
        u = fx * Pc[:, 0] / np.maximum(z, 1e-6) + cx; v = fy * Pc[:, 1] / np.maximum(z, 1e-6) + cy
        ok = (z > 0.5) & (u >= 0) & (u < IW) & (v >= 0) & (v < IH)
        return u, v, z, ok
    K = sorted(set([0, n // 4, n // 2, 3 * n // 4, n - 1]))                       # fit poses (headings tile the sweep)
    # OCCLUSION-AWARE colour probing: a point may only take a pose's pixel colour if it is FRONT-MOST there
    # (z within 1.5 m of the probe z-buffer) — otherwise background points sample the foreground object's pixels
    # (the "black blob" was far trees painted with a near tree's dark pixels THROUGH it). Best-visibility sample wins.
    col0 = np.full((len(Pw), 3), 0.5, np.float32); seen = np.zeros(len(Pw), bool)
    bestm = np.full(len(Pw), 1e9, np.float32); GQ = 4; GW = IW // GQ; GH = IH // GQ
    for k in K + [n // 8, 3 * n // 8, 5 * n // 8, 7 * n // 8]:
        u, v, z, ok = proj(k, Pw); seen |= ok
        oki = np.where(ok)[0]
        pix = (v[oki] / GQ).astype(int) * GW + (u[oki] / GQ).astype(int)
        zb = np.full(GH * GW, 1e9, np.float32); np.minimum.at(zb, pix, z[oki])
        marg = (z[oki] - zb[pix]).astype(np.float32)
        upd = (marg < 1.5) & (marg < bestm[oki])
        tgt = oki[upd]
        col0[tgt] = img_of(k)[v[tgt].astype(int), u[tgt].astype(int)]; bestm[tgt] = marg[upd]
    Pw = Pw[seen]; col0 = col0[seen]
    rr = np.linalg.norm(Pw[:, :2] - poses[n // 2][:2, 3], axis=1); scale = 0.06 + 0.003 * rr
    nreal = len(Pw)                                                            # real-geometry gaussians (dome appended after)
    if a.backdrop:
        # DECLARED-SYNTHETIC BACKDROP DOME: the sensor barely samples backlit canopy/sky (sub-1% fill), so
        # directions with no real geometry get an image-painted shell at 60 m, LOW opacity (real surfaces win).
        ctr = np.mean([p[:3, 3] for p in poses], 0)
        heads = [np.arctan2(p[1, 0], p[0, 0]) for p in poses]
        azg = np.arange(min(heads) - 0.7, max(heads) + 0.7, np.radians(1.2))
        elg = np.arange(np.radians(-4), np.radians(42), np.radians(1.2))
        AZ, EL = np.meshgrid(azg, elg); AZ = AZ.ravel(); EL = EL.ravel(); RD = 60.0
        D = ctr + RD * np.stack([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)], 1)
        dcol = np.full((len(D), 3), 0.72, np.float32); dseen = np.zeros(len(D), bool)
        for k in K + [n // 8, 3 * n // 8, 5 * n // 8, 7 * n // 8]:
            u, v, z, ok = proj(k, Pw)                                           # REAL geometry z-buffer at this pose
            oki = np.where(ok)[0]
            pix = (v[oki] / GQ).astype(int) * GW + (u[oki] / GQ).astype(int)
            zb = np.full(GH * GW, 1e9, np.float32); np.minimum.at(zb, pix, z[oki])
            du, dv, dz, dok = proj(k, D)
            di = np.where(dok)[0]
            dpix = (dv[di] / GQ).astype(int) * GW + (du[di] / GQ).astype(int)
            fresh = (zb[dpix] > 1e8) & ~dseen[di]                               # only where NO real surface in that direction
            tgt = di[fresh]
            dcol[tgt] = img_of(k)[dv[tgt].astype(int), du[tgt].astype(int)]; dseen[tgt] = True
        D = D[dseen]; dcol = dcol[dseen]
        Pw = np.vstack([Pw, D]); col0 = np.vstack([col0, dcol])
        scale = np.concatenate([scale, np.full(len(D), 0.95, np.float32)])
        print(f"[gsmove] +{len(D)} SYNTHETIC backdrop-dome gaussians (image-painted, 60 m, low-opacity)", flush=True)
    print(f"[gsmove] {len(Pw)} camera-seen gaussians", flush=True)
    S = 2; RH2, RW2 = IH // S, IW // S; npix = RH2 * RW2
    def footprints(k):
        u, v, z, ok = proj(k, Pw)
        rad = np.clip(fx * scale / np.maximum(z, 1e-6) / S, 0.6, 6.0)
        gi = []; pi = []; wv = []; zs = []
        for i in np.where(ok)[0]:
            r_ = rad[i]; ui, vi = u[i] / S, v[i] / S
            x0, x1 = int(max(0, ui - 2.2 * r_)), int(min(RW2 - 1, ui + 2.2 * r_))
            y0, y1 = int(max(0, vi - 2.2 * r_)), int(min(RH2 - 1, vi + 2.2 * r_))
            if x1 < x0 or y1 < y0: continue
            gxx, gyy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            w = np.exp(-0.5 * (((gxx - ui) / r_) ** 2 + ((gyy - vi) / r_) ** 2)).ravel()
            keep = w > 0.05
            pi.append((gyy.ravel() * RW2 + gxx.ravel())[keep]); gi.append(np.full(keep.sum(), i))
            wv.append(w[keep]); zs.append(np.full(keep.sum(), z[i], np.float32))
        gi = np.concatenate(gi); pi = np.concatenate(pi); wv = np.concatenate(wv); zs = np.concatenate(zs)
        zmin = np.full(RH2 * RW2, 1e6, np.float32); np.minimum.at(zmin, pi, zs)       # per-pixel nearest splat depth
        nearm = zs <= zmin[pi] + 1.5                                                   # the nearest surface band
        dn = np.zeros(RH2 * RW2, np.float32); np.add.at(dn, pi[nearm], wv[nearm])      # ...and its per-pixel DENSITY
        supp = np.exp(-3.0 * np.minimum(dn[pi], 1.2)); supp[nearm] = 1.0               # DENSITY-AWARE occlusion: a near
        wv = wv * supp                                                                 # surface only occludes where OPAQUE —
        return (torch.tensor(gi), torch.tensor(pi),                                    # stray sparse foreground points no
                torch.tensor(wv, dtype=torch.float32), torch.tensor(zs))               # longer erase the scene behind them
    HOLD = [k for k in range(2, n - 1, 3) if k not in K][:8]                      # held-out poses
    print(f"[gsmove] fitting on poses {K}, evaluating held-out poses {HOLD}", flush=True)
    fps = {k: footprints(k) for k in K + HOLD}
    tgts = {k: torch.tensor(cv2.resize(img_of(k), (RW2, RH2)).reshape(-1, 3), dtype=torch.float32) for k in K + HOLD}
    ol0 = np.zeros(len(Pw), np.float32)
    if a.backdrop and len(Pw) > nreal: ol0[nreal:] = -0.8                       # dome starts translucent
    c = torch.tensor(col0, dtype=torch.float32, requires_grad=True); ol = torch.tensor(ol0, requires_grad=True)
    expo = torch.ones(len(K), 3, requires_grad=True)                               # per-fit-frame exposure (auto-exposure drift)
    _params = [c, expo] if os.environ.get("LF_GS_FREEZEOP") else [c, ol, expo]     # LF_GS_FREEZEOP=1: opacity frozen (collapse diagnostic)
    opt = torch.optim.Adam(_params, lr=0.03)
    def composite(k):
        gi, pi, wv = fps[k][:3]; w = wv * torch.sigmoid(ol)[gi]
        num = torch.zeros(npix, 3).index_add_(0, pi, w[:, None] * c.clamp(0, 1)[gi])
        den = torch.zeros(npix).index_add_(0, pi, w)
        return num / (den[:, None] + 1e-4), den
    for it in range(a.iters):
        loss = torch.zeros(())
        for j, k in enumerate(K):
            img, den = composite(k); m_ = den > 0.05
            loss = loss + (((img * expo[j]) - tgts[k])[m_] ** 2).mean()
        loss.backward(); opt.step(); opt.zero_grad()
        if it % 100 == 0: print(f"  it{it} mse {float(loss)/len(K):.5f}", flush=True)
    # ---- held-out-pose eval: twin vs temporal-mean baseline ----
    mean_img = np.mean([cv2.resize(img_of(k), (RW2, RH2)) for k in range(0, n, 3)], 0)
    ps_t = []; ps_m = []; ps_e = []
    with torch.no_grad():
        for k in HOLD:
            img, den = composite(k); r_ = img.reshape(RH2, RW2, 3).numpy(); cov = (den > 0.05).reshape(RH2, RW2).numpy()
            t2 = cv2.resize(img_of(k), (RW2, RH2))
            ps_t.append(10 * np.log10(1.0 / max(((r_ - t2) ** 2)[cov].mean(), 1e-9)))
            e = np.array([(r_[..., i][cov] * t2[..., i][cov]).sum() / max((r_[..., i][cov] ** 2).sum(), 1e-9) for i in range(3)])
            ps_e.append(10 * np.log10(1.0 / max(((r_ * e - t2) ** 2)[cov].mean(), 1e-9)))   # closed-form exposure-matched
            ps_m.append(10 * np.log10(1.0 / max(((mean_img - t2) ** 2)[cov].mean(), 1e-9)))
    print(f"[gsmove] exposure-matched twin PSNR {np.mean(ps_e):.1f} dB (raw {np.mean(ps_t):.1f})", flush=True)
    print(f"[gsmove] HELD-OUT-POSE PSNR (covered): twin {np.mean(ps_t):.1f} dB   temporal-mean baseline {np.mean(ps_m):.1f} dB"
          f"   -> twin {'BEATS' if np.mean(ps_t) > np.mean(ps_m) else 'trails'} the mean by {np.mean(ps_t)-np.mean(ps_m):+.1f} dB", flush=True)
    if a.deptheval:
        print("[gsmove] TWIN DEPTH vs held-out raw lidar (scans excluded from twin):", flush=True)
        errs = {b: [] for b in ((0, 5), (5, 10), (10, 20), (20, 40))}
        with torch.no_grad():
            for k in HOLD:
                gi, pi, wv, zs = fps[k]
                rm = gi < nreal                                                # DEPTH from real geometry only (no dome)
                gi, pi, wv, zs = gi[rm], pi[rm], wv[rm], zs[rm]
                w = wv * torch.sigmoid(ol)[gi]
                dz = torch.zeros(npix).index_add_(0, pi, w * zs.float())
                dw = torch.zeros(npix).index_add_(0, pi, w)
                dmap = (dz / (dw + 1e-6)).numpy(); cov_ = (dw > 0.1).numpy()
                P_ = frames[k]["lidar_pts"][:, :3].astype(np.float64)              # the held-out frame's OWN raw scan
                Tk_ = poses[k]; Ps_ = (P_ - Tk_[:3, 3]) @ Tk_[:3, :3] if False else P_   # scan already in sensor frame
                Pc_ = (T[:3, :3] @ P_.T).T + T[:3, 3]; zc_ = Pc_[:, 2]
                uu = (fx * Pc_[:, 0] / np.maximum(zc_, 1e-6) + cx) / S; vv = (fy * Pc_[:, 1] / np.maximum(zc_, 1e-6) + cy) / S
                okp = (zc_ > 0.5) & (uu >= 0) & (uu < RW2) & (vv >= 0) & (vv < RH2)
                pix_ = vv[okp].astype(int) * RW2 + uu[okp].astype(int)
                gtz = np.full(npix, 1e9, np.float32); np.minimum.at(gtz, pix_, zc_[okp])    # nearest-surface GT per pixel
                m_ = cov_ & (gtz < 1e8)
                d_, g_ = dmap[m_], gtz[m_]
                for (lo_, hi_) in errs:
                    bb = (g_ >= lo_) & (g_ < hi_)
                    if bb.sum(): errs[(lo_, hi_)].append(np.abs(d_[bb] - g_[bb]))
        for (lo_, hi_), ee in errs.items():
            if ee:
                e = np.concatenate(ee)
                print(f"  {lo_:2d}-{hi_:2d} m: med|Δd| {np.median(e):.2f} m   p90 {np.percentile(e, 90):.2f}   ({len(e)} px)", flush=True)
        # ---- depth visualization at the middle held-out pose ----
        km = HOLD[len(HOLD) // 2]
        with torch.no_grad():
            gi, pi, wv, zs = fps[km]
            rm = gi < nreal                                                    # DEPTH from real geometry only (no dome)
            w = (wv[rm]) * torch.sigmoid(ol)[gi[rm]]
            dz = torch.zeros(npix).index_add_(0, pi[rm], w * zs[rm].float()); dw = torch.zeros(npix).index_add_(0, pi[rm], w)
            dmap_v = (dz / (dw + 1e-6)).reshape(RH2, RW2).numpy(); cov_v = (dw > 0.1).reshape(RH2, RW2).numpy()
            imgv, _ = composite(km); rgb_v = imgv.reshape(RH2, RW2, 3).numpy()
        P_ = frames[km]["lidar_pts"][:, :3].astype(np.float64)
        Pc_ = (T[:3, :3] @ P_.T).T + T[:3, 3]; zc_ = Pc_[:, 2]
        uu = fx * Pc_[:, 0] / np.maximum(zc_, 1e-6) + cx; vv = fy * Pc_[:, 1] / np.maximum(zc_, 1e-6) + cy
        okp = (zc_ > 0.5) & (uu >= 0) & (uu < IW) & (vv >= 0) & (vv < IH)
        pixg = (vv[okp] / S).astype(int) * RW2 + (uu[okp] / S).astype(int)
        gtz_v = np.full(npix, np.nan, np.float32)
        gtz_tmp = np.full(npix, 1e9, np.float32); np.minimum.at(gtz_tmp, pixg, zc_[okp]); gtz_v[gtz_tmp < 1e8] = gtz_tmp[gtz_tmp < 1e8]
        gtz_v = gtz_v.reshape(RH2, RW2)
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        from matplotlib import cm
        fig2, ax2 = plt.subplots(1, 5, figsize=(25, 4.6))
        ax2[0].imshow(np.clip(img_of(km), 0, 1)); ax2[0].set_title(f"(a) real held-out frame {km}")
        ax2[1].imshow(np.clip(rgb_v, 0, 1)); ax2[1].set_title("(b) twin RGB render (same pose)")
        dshow = np.where(cov_v, np.clip(dmap_v, 0, 30), np.nan)
        i2 = ax2[2].imshow(dshow, cmap="jet", vmin=0, vmax=30, interpolation="nearest"); ax2[2].set_title("(c) TWIN DEPTH — read from the reconstruction")
        plt.colorbar(i2, ax=ax2[2], fraction=0.035, label="depth (m)")
        i3 = ax2[3].imshow(np.clip(gtz_v, 0, 30), cmap="jet", vmin=0, vmax=30, interpolation="nearest"); ax2[3].set_title("(d) held-out RAW lidar (this scan NOT in the twin)")
        plt.colorbar(i3, ax=ax2[3], fraction=0.035, label="depth (m)")
        err_v = np.where(cov_v & np.isfinite(gtz_v), np.abs(dmap_v - gtz_v), np.nan)
        i4 = ax2[4].imshow(np.clip(err_v, 0, 5), cmap="magma", vmin=0, vmax=5, interpolation="nearest"); ax2[4].set_title("(e) |error| (clipped 5 m)")
        plt.colorbar(i4, ax=ax2[4], fraction=0.035, label="|Δd| (m)")
        for aa in ax2: aa.set_xticks([]); aa.set_yticks([])
        fig2.suptitle(f"Distance READ from the reconstruction — held-out pose {km}, scans excluded from twin ({a.dataset} {a.pid0}-{a.pid1})", fontsize=13)
        out2 = os.path.join(HERE, "eval_artifacts", f"scene_depth_{ds.SEQ.replace('.', '')}_{a.pid0}_{a.geom}.png")
        plt.tight_layout(rect=[0, 0, 1, 0.92]); plt.savefig(out2, dpi=115, facecolor="white"); plt.close(fig2)
        print(f"[gsmove] saved depth figure {out2}", flush=True)
    kshow = HOLD[len(HOLD) // 2]
    with torch.no_grad():
        img, den = composite(kshow); rshow = img.reshape(RH2, RW2, 3).numpy()
    if os.environ.get("LF_GS_DEBUG"):                                          # pose-kshow coverage autopsy from INSIDE the pipeline
        gi_, pi_, wv_ = fps[kshow][:3]
        dd = den.reshape(RH2, RW2).numpy()
        blob = np.zeros((RH2, RW2), bool); blob[:175, :60] = True
        pix_in_blob = np.isin(pi_.numpy(), np.where(blob.ravel())[0])
        print(f"[DEBUG] pose{kshow}: blob entries {int(pix_in_blob.sum())}, blob wv sum {float(wv_.numpy()[pix_in_blob].sum()):.1f}, "
              f"blob den>0.05 frac {float((dd[:175,:60]>0.05).mean()):.2f}, den median {float(np.median(dd[:175,:60])):.4f}", flush=True)
        np.savez(os.path.join(HERE, "eval_artifacts", "gs_debug.npz"), den=dd, wv=wv_.numpy()[pix_in_blob][:50000], pi=pi_.numpy()[pix_in_blob][:50000])
    if a.video:                                                                 # novel-view sweep: twin re-rendered at EVERY pose
        import imageio; from matplotlib import cm
        yaw0 = np.arctan2(poses[0][1, 0], poses[0][0, 0]); vid = []; dmode = (a.videomode == "depth")
        DV = 30.0                                                                # depth colour range (m), jet
        def colorize(dm, mask):
            rgb = (cm.jet(np.clip(dm / DV, 0, 1))[..., :3] * 255).astype(np.uint8); rgb[~mask] = 25; return rgb
        if dmode:                                                               # D435 depth -> colour frame: coaxial affine resample (Z cancels)
            assert a.pack, "--videomode depth needs --pack (the D435 depth PNGs live in <pack>/depth/)"
            di = cb["intrinsics"]; dsc = float(cb.get("depth_scale", 0.001)); fxd, fyd, cxd, cyd = di["fx"], di["fy"], di["cx"], di["cy"]
            UC, VC = np.meshgrid(np.arange(IW), np.arange(IH))
            mapx = ((UC - cx) * fxd / fx + cxd).astype(np.float32); mapy = ((VC - cy) * fyd / fy + cyd).astype(np.float32)
        print(f"[gsmove] rendering {n}-frame twin {a.videomode} video ...", flush=True)
        for k in range(n):
            if k not in fps: fps[k] = footprints(k)
            yaw = np.degrees(np.arctan2(poses[k][1, 0], poses[k][0, 0]) - yaw0); fit = " (fit pose)" if k in K else ""
            real8 = (np.clip(cv2.resize(img_of(k), (RW2, RH2)), 0, 1) * 255).astype(np.uint8)
            if dmode:
                with torch.no_grad():                                           # TWIN depth = weighted splat z (real geometry only, no dome)
                    gi, pi, wv, zs = fps[k]; rm = gi < nreal; w = wv[rm] * torch.sigmoid(ol)[gi[rm]]
                    dz = torch.zeros(npix).index_add_(0, pi[rm], w * zs[rm].float()); dw = torch.zeros(npix).index_add_(0, pi[rm], w)
                    tdep = (dz / (dw + 1e-6)).reshape(RH2, RW2).numpy(); tcov = (dw > 0.1).reshape(RH2, RW2).numpy()
                twin8 = colorize(tdep, tcov)
                draw = cv2.imread(os.path.join(a.pack, "depth", f"p{frames[k]['pid']:06d}.png"), cv2.IMREAD_UNCHANGED)   # D435 depth (mm)
                dmm = cv2.remap(draw, mapx, mapy, cv2.INTER_NEAREST, borderValue=0).astype(np.float32) * dsc            # -> colour frame, m
                dsm = cv2.resize(dmm, (RW2, RH2), interpolation=cv2.INTER_NEAREST); d435_8 = colorize(dsm, dsm > 0.1)
                panel = cv2.resize(np.concatenate([real8, d435_8, twin8], 1), (RW2 * 2 * 3, RH2 * 2), interpolation=cv2.INTER_NEAREST)
                cv2.putText(panel, "real camera", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(panel, "D435 depth (from cam)", (RW2 * 2 + 10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 235, 0), 2)
                cv2.putText(panel, "twin depth (GS recon)", (RW2 * 4 + 10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 230, 40), 2)
                cv2.putText(panel, f"frame {frames[k]['pid']}   yaw {yaw:+.0f} deg{fit}   depth 0-30 m (jet)",
                            (10, RH2 * 2 - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
            else:
                with torch.no_grad(): img, den = composite(k)
                twin = np.clip(img.reshape(RH2, RW2, 3).numpy(), 0, 1); twin[~(den > 0.05).reshape(RH2, RW2).numpy()] = 0.0
                panel = cv2.resize(np.concatenate([real8, (twin * 255).astype(np.uint8)], 1), (RW2 * 4, RH2 * 2), interpolation=cv2.INTER_NEAREST)
                cv2.putText(panel, "real camera", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(panel, "GS reconstruction", (RW2 * 2 + 10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 230, 40), 2)
                cv2.putText(panel, f"frame {frames[k]['pid']}   yaw {yaw:+.0f} deg{fit}", (10, RH2 * 2 - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 235, 0), 2)
            vid.append(panel)
            if k % 10 == 0: print(f"  rendered {k}/{n}", flush=True)
        tag = "depthvideo" if dmode else "video"
        outv = os.path.join(HERE, "eval_artifacts", f"gsmove_{ds.SEQ.replace('.', '')}_{a.pid0}-{a.pid1}_{tag}.mp4")
        imageio.mimwrite(outv, vid + vid[::-1], fps=a.fps, codec="libx264", macro_block_size=16)   # sweep fwd+back = loop
        print(f"[gsmove] saved video {outv} ({n}x2 frames @ {a.fps}fps, {len(Pw)} splats, {disp:.2f} m / {yaw:.0f} deg sweep)", flush=True)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(21, 5))
    axs[0].imshow(np.clip(img_of(0), 0, 1)); axs[0].set_title("(a) real frame 0 (fit pose)")
    axs[1].imshow(np.clip(img_of(kshow), 0, 1)); axs[1].set_title(f"(b) REAL held-out frame {kshow} (ego has moved)")
    axs[2].imshow(np.clip(rshow, 0, 1)); axs[2].set_title(f"(c) TWIN rendered at held-out pose {kshow}\nPSNR {np.mean(ps_t):.1f} dB vs mean-img {np.mean(ps_m):.1f} dB")
    axs[3].imshow(np.clip(mean_img, 0, 1)); axs[3].set_title("(d) temporal-mean baseline (motion-blurred)")
    for ax in axs: ax.axis("off")
    fig.suptitle(f"MOVING-window Gaussian twin — planar odometry {disp:.1f} m, {len(Pw)} splats ({a.dataset} {a.pid0}-{a.pid1})", fontsize=13)
    out = os.path.join(HERE, "eval_artifacts", f"scene_gsmove_{ds.SEQ.replace('.', '')}_{a.pid0}_{a.geom}.png")
    plt.tight_layout(rect=[0, 0, 1, 0.92]); plt.savefig(out, dpi=120, facecolor="white"); plt.close(fig)
    print(f"saved {out}", flush=True)

def gs_depth_maps(dataset, pid0, pid1, iters=400, agg=6):
    """Fit the lidar-GS twin (gsfit core: static-voxel aggregation -> lidar-initialised Gaussians, colours+opacities
    fitted by differentiable splatting) then RENDER DEPTH at the identity (static) pose by alpha-compositing each
    Gaussian's ground-plane RANGE with the SAME footprints x fitted opacity. Returns rendered depth maps (NOT
    reprojected points) -> this is the actual GS reconstruction output, with its hole/edge-mixing error.
      -> dict(soft, front, cov, IH, IW, RH2, RW2): soft = opacity-weighted-mean range (native splat depth, smears at
         edges); front = nearest significant contributor per pixel (front-surface extraction, the edge-mixing fix);
         cov = covered mask; grids are RH2xRW2 = IH//2 x IW//2."""
    import torch, camera_detector as CD, cv2
    ds = data.variant(dataset) if isinstance(dataset, str) else dataset
    cb = CD.geo_calib(ds.SEQ); ci = cb["color_intrinsics"]; T = np.linalg.inv(np.array(cb["camera_to_lidar"], float))
    fx, fy, cx, cy = ci["fx"], ci["fy"], ci["cx"], ci["cy"]; IH, IW = int(ci["height"]), int(ci["width"])
    frames = [f for f in ds.load_frames() if pid0 <= f["pid"] <= pid1]
    mid = frames[len(frames) // 2]
    gain = 220.0 / max(np.percentile(mid["cam"].astype(np.float32), 99), 1.0)
    VX = 0.12
    def keys_of(pts):
        q = np.round(pts / VX).astype(np.int64) + 2000
        return q[:, 0] * 16_000_000 + q[:, 1] * 4000 + q[:, 2]
    sel = frames[::max(1, len(frames) // max(agg, 1))][:max(agg, 1)]
    allpts = []; allkeys = []; frame_keysets = []
    for f in sel:
        pts = f["lidar_pts"][:, :3].astype(np.float64)
        rng = np.hypot(pts[:, 0], pts[:, 1]); pts = pts[(rng > 1.2) & (rng < 45)]
        k = keys_of(pts); allpts.append(pts); allkeys.append(k); frame_keysets.append(np.unique(k))
    if len(sel) > 1:
        uk, cnt = np.unique(np.concatenate(frame_keysets), return_counts=True)
        persistent = uk[cnt >= max(2, (len(sel) + 1) // 2)]
        pool = np.concatenate(allpts); poolk = np.concatenate(allkeys)
        m = np.isin(poolk, persistent); pool = pool[m]; poolk = poolk[m]
        _, idx = np.unique(poolk, return_index=True); P = pool[idx]
    else:
        P = allpts[0]; _, idx = np.unique(allkeys[0], return_index=True); P = P[idx]
    Pc = (T @ np.c_[P, np.ones(len(P))].T).T[:, :3]; front = Pc[:, 2] > 0.3
    u = fx * Pc[:, 0] / np.maximum(Pc[:, 2], 1e-6) + cx; v = fy * Pc[:, 1] / np.maximum(Pc[:, 2], 1e-6) + cy
    infov = front & (u >= 0) & (u < IW) & (v >= 0) & (v < IH)
    P = P[infov]; u = u[infov]; v = v[infov]
    img_l = np.clip(mid["cam"].astype(np.float32) * gain, 0, 255) / 255.0
    col0 = img_l[v.astype(int), u.astype(int)]
    rng_g = np.hypot(P[:, 0], P[:, 1]).astype(np.float32)                              # per-Gaussian ground-plane range
    hgt_g = P[:, 2].astype(np.float32)                                                 # per-Gaussian lidar-frame height
    scale = 0.09 + 0.004 * rng_g
    S = 2; RH2, RW2 = IH // S, IW // S
    def footprints():
        Pc = (T[:3, :3] @ P.T).T + T[:3, 3]; z = Pc[:, 2]; ok = z > 0.5
        uu = (fx * Pc[:, 0] / np.maximum(z, 1e-6) + cx) / S; vv = (fy * Pc[:, 1] / np.maximum(z, 1e-6) + cy) / S
        rad = np.clip(fx * scale / np.maximum(z, 1e-6) / S, 0.7, 7.0)
        gi = []; pi = []; wv = []
        for i in np.where(ok)[0]:
            r = rad[i]; x0, x1 = int(max(0, uu[i] - 2.2 * r)), int(min(RW2 - 1, uu[i] + 2.2 * r))
            y0, y1 = int(max(0, vv[i] - 2.2 * r)), int(min(RH2 - 1, vv[i] + 2.2 * r))
            if x1 < x0 or y1 < y0: continue
            xs = np.arange(x0, x1 + 1); ys = np.arange(y0, y1 + 1); gxx, gyy = np.meshgrid(xs, ys)
            w = np.exp(-0.5 * (((gxx - uu[i]) / r) ** 2 + ((gyy - vv[i]) / r) ** 2)).ravel()
            keep = w > 0.05; pix = (gyy.ravel() * RW2 + gxx.ravel())[keep]
            gi.append(np.full(keep.sum(), i)); pi.append(pix); wv.append(w[keep] / (z[i] ** 0.5))
        return (np.concatenate(gi), np.concatenate(pi), np.concatenate(wv).astype(np.float32))
    gi_np, pi_np, wv_np = footprints()
    gi = torch.tensor(gi_np); pi = torch.tensor(pi_np); wv = torch.tensor(wv_np)
    tgt_full = np.mean([np.clip(f["cam"].astype(np.float32) * gain, 0, 255) for f in frames], 0) / 255.0
    tgt = torch.tensor(cv2.resize(tgt_full, (RW2, RH2)).reshape(-1, 3), dtype=torch.float32)
    c = torch.tensor(col0, dtype=torch.float32, requires_grad=True); ol = torch.zeros(len(P), requires_grad=True)
    opt = torch.optim.Adam([c, ol], lr=0.03); npix = RH2 * RW2
    def composite(gi, pi, wv):
        w = wv * torch.sigmoid(ol)[gi]
        num = torch.zeros(npix, 3).index_add_(0, pi, w[:, None] * c.clamp(0, 1)[gi])
        den = torch.zeros(npix).index_add_(0, pi, w)
        return num / (den[:, None] + 1e-4), den
    for it in range(iters):
        img, den = composite(gi, pi, wv); m = den > 0.05
        loss = ((img - tgt)[m] ** 2).mean(); loss.backward(); opt.step(); opt.zero_grad()
    # ---- render DEPTH: composite per-Gaussian RANGE with fitted opacity weights ----
    with torch.no_grad():
        w = (wv * torch.sigmoid(ol)[gi]).numpy()
    rg = rng_g[gi_np]; hg = hgt_g[gi_np]
    num = np.zeros(npix); den = np.zeros(npix); numh = np.zeros(npix)
    np.add.at(num, pi_np, w * rg); np.add.at(den, pi_np, w); np.add.at(numh, pi_np, w * hg)
    cov = den > 0.05
    soft = np.where(cov, num / np.maximum(den, 1e-6), np.nan).reshape(RH2, RW2)
    hgt = np.where(cov, numh / np.maximum(den, 1e-6), np.nan).reshape(RH2, RW2)         # rendered HEIGHT (for ground removal)
    # front-surface: among each pixel's SIGNIFICANT contributors (w >= 0.4 x pixel-max-w) take the NEAREST range
    pmaxw = np.zeros(npix); np.maximum.at(pmaxw, pi_np, w)
    sig = w >= 0.4 * pmaxw[pi_np]
    frontbuf = np.full(npix, np.inf); np.minimum.at(frontbuf, pi_np[sig], rg[sig])
    front = np.where(np.isfinite(frontbuf), frontbuf, np.nan).reshape(RH2, RW2)
    return dict(soft=soft, front=front, hgt=hgt, cov=cov.reshape(RH2, RW2), IH=IH, IW=IW, RH2=RH2, RW2=RW2, nsplat=len(P))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", nargs="?", default="static")
    ap.add_argument("--dataset", default="data_verified_night"); ap.add_argument("--pid0", type=int, default=16915)
    ap.add_argument("--pid1", type=int, default=17000); ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--agg", type=int, default=6, help="frames aggregated for the static lidar cloud (1 = single frame)")
    ap.add_argument("--pack", default=None, help="multiview_v1 window dir (manifest.csv + color/ + odometry.npz)")
    ap.add_argument("--backdrop", type=int, default=1, help="1: add the declared-synthetic image-painted backdrop dome")
    ap.add_argument("--noodom", type=int, default=0, help="1: identity poses (image-verified static window; ICP slides on degenerate corridors)")
    ap.add_argument("--deptheval", type=int, default=0, help="1: render twin depth at held-out poses (their scans EXCLUDED from the twin) vs their own raw lidar")
    ap.add_argument("--geom", default="lidar", choices=["lidar", "radar"], help="geometry source for the twin")
    ap.add_argument("--topq", type=float, default=90.0,
                    help="radar static cells = top (100-topq)%% power cells of the median map")
    ap.add_argument("--video", type=int, default=0, help="gsmove: render the twin at EVERY pose -> MP4 (novel-view sweep)")
    ap.add_argument("--videomode", default="rgb", choices=["rgb", "depth"],
                    help="rgb: real|twin RGB (2 panels) | depth: real cam|D435 depth|twin depth (3 panels)")
    ap.add_argument("--fps", type=int, default=10, help="gsmove --video output frame rate")
    a = ap.parse_args()
    if a.cmd == "paint": return paint(a)
    if a.cmd == "splat": return splat(a)
    if a.cmd == "gsfit": return gsfit(a)
    if a.cmd == "gsmove": return gsmove(a)
    ds = data.variant(a.dataset)
    R = np.asarray(getattr(ds, "RADAR_R", np.eye(4)), float)
    print(f"[scene] loading frames {a.pid0}-{a.pid1} ({a.dataset}) ...", flush=True)
    frames = [f for f in ds.load_frames() if a.pid0 <= f["pid"] <= a.pid1]
    assert frames, "no frames in window"
    z0 = float(np.percentile(np.concatenate([f["lidar_pts"][:, 2] for f in frames[:10]]), 5))
    # ---- radar: per-frame aligned raster -> temporal median = STATIC MAP; foreground = frame - median ----
    rs = np.stack([FP.radar_raster(f["radar_bev"], f["fa"], f["la"], R) for f in frames])     # (T,H,W) power
    rlog = np.log1p(np.maximum(rs, 0))
    static_r = np.median(rlog, 0)                                                              # radar static map
    fg = rlog - static_r[None]                                                                 # movers + speckle
    # ---- lidar: per-frame above-ground occupancy -> temporal median = reference static map ----
    static_l = np.median(np.stack([lidar_occ(f["lidar_pts"], z0) for f in frames]), 0)
    # ---- agreement metrics (±1 cell), overall + by range band ----
    rbin = static_r >= np.percentile(static_r[static_r > 0], a.topq)                           # radar structure cells
    lbin = static_l >= 1.0                                                                     # lidar structure cells
    rngmap = np.hypot((np.arange(H)[:, None] + .5) * CELL + FMIN, (np.arange(W)[None] + .5) * CELL + LMIN)
    inwedge = rs.max(0) > 1e-6                                                                 # radar FOV wedge only
    P = rbin & inwedge; L = lbin & inwedge
    prec = float((P & dilate(L)).sum() / max(P.sum(), 1)); rec = float((L & dilate(P)).sum() / max(L.sum(), 1))
    print(f"[scene] window {a.pid0}-{a.pid1} ({len(frames)} fr)  radar-static cells {int(P.sum())}, lidar cells {int(L.sum())}")
    print(f"  overall (±1 cell): precision {prec:.2f}  structure-recall {rec:.2f}")
    for lo, hi in ((0, 10), (10, 20), (20, 32)):
        b = (rngmap >= lo) & (rngmap < hi)
        pb = P & b; lb_ = L & b
        pr = float((pb & dilate(L)).sum() / max(pb.sum(), 1)); rc = float((lb_ & dilate(P)).sum() / max(lb_.sum(), 1))
        print(f"  {lo:2d}-{hi:2d} m: precision {pr:.2f}  recall {rc:.2f}   (radar {int(pb.sum())} / lidar {int(lb_.sum())} cells)")
    # ---- figure (light theme) ----
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    mid = len(frames) // 2; f0 = frames[mid]
    ext = [LMIN, LMAX, FMIN, FMAX]
    def show(ax, img, title, cmap="viridis", vmax=None):
        im = ax.imshow(img, origin="lower", extent=ext, cmap=cmap, vmax=vmax, aspect="equal")
        ax.set_title(title, fontsize=10); ax.set_xlabel("lateral (m)"); ax.set_ylabel("forward (m)"); return im
    fig, axs = plt.subplots(2, 3, figsize=(17, 11)); axs = axs.ravel()
    nz = static_r[static_r > 0]; vlo, vhi = np.percentile(nz, 55), np.percentile(nz, 99.7)   # contrast: structure, not wedge
    show(axs[0], np.clip(rlog[mid], vlo, vhi), f"(a) ONE radar frame (pid {f0['pid']}) — clutter + movers")
    show(axs[1], np.clip(static_r, vlo, vhi), f"(b) RADAR STATIC MAP — median over {len(frames)} frames")
    show(axs[2], np.clip(fg[mid], 0, None), "(c) foreground = frame − median (movers + speckle)", cmap="magma")
    show(axs[3], np.log1p(static_l), "(d) LIDAR static map (above-ground occupancy, reference)", cmap="cividis")
    axs[4].set_facecolor("white")
    ly, lx = np.where(L); axs[4].scatter((lx + .5) * CELL + LMIN, (ly + .5) * CELL + FMIN, s=4, c="salmon", alpha=.6, label=f"lidar ({int(L.sum())})")
    ry, rx = np.where(P); axs[4].scatter((rx + .5) * CELL + LMIN, (ry + .5) * CELL + FMIN, s=7, c="navy", marker="s", alpha=.8, label=f"radar static ({int(P.sum())})")
    axs[4].set_xlim(LMIN, LMAX); axs[4].set_ylim(FMIN, FMAX); axs[4].set_aspect("equal"); axs[4].legend(loc="lower right", fontsize=8)
    axs[4].set_title(f"(e) radar static cells (navy) vs lidar structure (salmon)\nprec {prec:.2f} / struct-recall {rec:.2f} (±1 cell)", fontsize=10)
    axs[4].set_xlabel("lateral (m)"); axs[4].set_ylabel("forward (m)")
    for u in f0["union_gt"]:
        b = u["box"]; axs[2].add_patch(plt.Rectangle((b[1], b[0]), b[3] - b[1], b[2] - b[0], fill=False, ec="lime", lw=1.5))
    axs[5].axis("off")
    axs[5].text(0.02, 0.95, ("Decomposition:\n  scene(t) = STATIC MAP (radar temporal median)\n"
                             "          + movers (foreground, green GT boxes in c)\n\n"
                             "Detection's FPs (walls/parked cars persisting in the median)\n"
                             "are reconstruction's TPs — tempcfar's discarded background\n"
                             "kept as the scene product. Quasi-static ego -> no odometry.\n\n"
                             f"window {a.pid0}-{a.pid1}: {len(frames)} frames, cell {CELL} m, grid {H}x{W}"),
                va="top", fontsize=11, family="monospace")
    fig.suptitle(f"Radar temporal-median STATIC SCENE MAP vs lidar reference — {a.dataset}, window {a.pid0}-{a.pid1}", fontsize=13)
    out = os.path.join(HERE, "eval_artifacts", "scene_static_fig.png")
    plt.tight_layout(rect=[0, 0, 1, 0.96]); plt.savefig(out, dpi=120, facecolor="white"); plt.close(fig)
    print(f"saved {out}", flush=True)

if __name__ == "__main__":
    main()
