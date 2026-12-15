"""Camera->BEV reconstruction tools (LSS-style lift + radar anchor + lidar supervision). Subcommand module.

Subcommands (python bev.py <cmd> [args]):
  lift      Camera->BEV LIFT (LSS) + RADAR anchor + LIDAR supervision — the generalizable reconstruction. Camera
            carries the scene (dense appearance), lifted to BEV via a learned per-pixel depth distribution; dense
            radar BEV is the metric anchor; lidar BEV supervises (train only). Tests whether the DENSE camera lift
            carries the scene where radar alone could not (corr ~0.10).  Run: python bev.py lift --n 2000 --ep 40
  cluster   CLUSTER training (self-contained, runs on CUDA): PRETRAINED resnet50 encoder + a PROPER DDPM/ADM diffusion
            denoiser (sinusoidal t-embedding, self-attention, EMA) OR a regression control; streams the full 18k via
            the lazy loader + a shard-blocked sampler; GENERALIZATION splits (within_{day,night}/cross_{d2n,n2d}).
            Run (GPU node): python bev.py cluster --split within_day --arch diffusion --epochs 80 --pretrained
  diffusion Generalizable camera->scene reconstruction via a CONDITIONAL DIFFUSION prior, lidar-supervised, NO RADAR.
            The camera->BEV lift conditions a diffusion that SAMPLES the lidar BEV scene (small inlined UNet).
            Run: BEV_CPU=1 python bev.py diffusion --n 1200 --ep 30 --heldshard 4
  overlay   Visualize the architecture's spatial logic per frame: camera lift FAN (depth-ambiguous blue cone), RADAR
            anchors (red x), LIDAR GT (black). Shows WHY the anchor is needed.  Run: python bev.py overlay --n 4 --shard 2

LSS: image encoder -> (context C-ch, depth logits D-ch) at /DS res; lift each feature cell over D depth bins
(prob-weighted context -> frustum), splat into the BEV grid by precomputed camera->lidar geometry; cat radar BEV;
BEV decoder -> lidar BEV height. Supervise L1 vs lidar BEV. Benchmark_v1_train (18k; dense camera+radar_ra+lidar).
"""
import os, sys, re, json, math, copy, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from voxel_detector import GRID, CELL
DEV = torch.device("cpu" if os.environ.get("BEV_CPU") else ("mps" if torch.backends.mps.is_available() else "cpu"))  # mps SIGBUSes on index_add backward -> BEV_CPU=1 for stability
FMIN, FMAX, LMIN, LMAX = GRID; Hh = int((FMAX - FMIN) / CELL); Ww = int((LMAX - LMIN) / CELL)   # 64x64 BEV
IH, IW, DS = 224, 384, 8                                        # input image, encoder downsample
FH, FW = IH // DS, IW // DS                                     # 28x48 feature grid
DMIN, DMAX, ND = 2.0, 40.0, 24                                  # depth bins (m)
C = 48                                                          # context channels


# ===========================================================================
# Canonical module-level helpers (from bev_lift)
# ===========================================================================
def frustum_bev_idx(calib, dev=DEV):
    """Precompute, per (fh,fw,d) frustum point, its flat BEV cell index (-1 outside). Fixed given calib (static
    intrinsics+extrinsic). camera frame: X right, Y down, Z fwd; pixel (u,v)@depth z -> Xc=(u-cx)z/fx etc.
    dev defaults to the module DEV; the cluster path passes its own device explicitly."""
    ci = calib["color_intrinsics"]; W0, H0 = ci["width"], ci["height"]
    sx, sy = IW / W0, IH / H0; fx, fy = ci["fx"] * sx, ci["fy"] * sy; cx, cy = ci["cx"] * sx, ci["cy"] * sy
    c2l = np.array(calib["camera_to_lidar"], float)
    depths = np.linspace(DMIN, DMAX, ND)
    u = (np.arange(FW) + 0.5) * DS; v = (np.arange(FH) + 0.5) * DS                  # feature-cell image pixels
    idx = np.full((ND, FH, FW), -1, np.int64)
    for di, d in enumerate(depths):
        Xc = np.broadcast_to((u[None, :] - cx) * d / fx, (FH, FW))
        Yc = np.broadcast_to((v[:, None] - cy) * d / fy, (FH, FW)); Zc = np.full((FH, FW), d)
        P = np.stack([Xc, Yc, Zc, np.ones((FH, FW))], -1) @ c2l.T                   # -> lidar frame
        fwd = P[..., 0]; lat = P[..., 1]
        gx = ((fwd - FMIN) / CELL).astype(int); gy = ((lat - LMIN) / CELL).astype(int)
        ok = (gx >= 0) & (gx < Hh) & (gy >= 0) & (gy < Ww)
        idx[di][ok] = (gx * Ww + gy)[ok]
    return torch.tensor(idx.reshape(-1)).to(dev)                                    # (ND*FH*FW,)


def depth_gt(pts, calib):
    """Project lidar into the image -> per feature-cell depth-BIN index (nearest return), -1 invalid. BEVDepth-style
    explicit supervision of the lift's depth distribution (without it, LSS depth degenerates at limited scale)."""
    ci = calib["color_intrinsics"]; W0, H0 = ci["width"], ci["height"]
    sx, sy = IW / W0, IH / H0; fx, fy = ci["fx"] * sx, ci["fy"] * sy; cx, cy = ci["cx"] * sx, ci["cy"] * sy
    L2C = np.linalg.inv(np.array(calib["camera_to_lidar"], float))
    P = np.asarray(pts, np.float32)[:, :3]; Pc = (L2C[:3, :3] @ P.T).T + L2C[:3, 3]; z = Pc[:, 2]; fr = z > 0.3
    u = fx * Pc[fr, 0] / z[fr] + cx; v = fy * Pc[fr, 1] / z[fr] + cy; zz = z[fr]
    inb = (u >= 0) & (u < IW) & (v >= 0) & (v < IH) & (zz >= DMIN) & (zz < DMAX)
    fw = (u[inb] / DS).astype(int); fh = (v[inb] / DS).astype(int)
    b = np.clip(((zz[inb] - DMIN) / (DMAX - DMIN) * ND).astype(int), 0, ND - 1)
    g = np.full((FH, FW), -1, np.int64); order = np.argsort(-zz[inb])            # far-first -> nearest overwrites
    g[fh[order], fw[order]] = b[order]
    return g


class CamEnc(nn.Module):
    def __init__(self):
        super().__init__()
        def b(ci, co, s): return nn.Sequential(nn.Conv2d(ci, co, 3, s, 1), nn.GroupNorm(8, co), nn.SiLU())
        self.net = nn.Sequential(b(3, 32, 2), b(32, 64, 2), b(64, 96, 2), b(96, C + ND, 1))   # /8
    def forward(self, x): return self.net(x)                                        # (B, C+ND, FH, FW)


class BEVLift(nn.Module):
    def __init__(self, bev_idx):
        super().__init__(); self.enc = CamEnc(); self.register_buffer("bev_idx", bev_idx)
        def b(ci, co): return nn.Sequential(nn.Conv2d(ci, co, 3, 1, 1), nn.GroupNorm(8, co), nn.SiLU())
        self.dec = nn.Sequential(b(C + 1, 64), b(64, 64), nn.Conv2d(64, 1, 1))      # +1 = radar BEV
    def lift(self, feat):                                                           # feat (B,C+ND,FH,FW) -> BEV (B,C,Hh*Ww)
        B = feat.shape[0]; ctx = feat[:, :C]; prob = feat[:, C:].softmax(1)         # (B,C,..),(B,ND,..)
        frus = (ctx[:, :, None] * prob[:, None]).reshape(B, C, ND * FH * FW)        # (B,C,ND*FH*FW)
        bev = torch.zeros(B, C, Hh * Ww, device=feat.device)
        m = self.bev_idx >= 0
        bev.index_add_(2, self.bev_idx[m], frus[:, :, m])
        return bev.reshape(B, C, Hh, Ww)
    def forward(self, img, radar):
        feat = self.enc(img); bev = self.lift(feat)
        return self.dec(torch.cat([bev, radar], 1))[:, 0], feat[:, C:]              # (B,Hh,Ww), depth logits (B,ND,FH,FW)


def lidar_bev(pts):
    rad = np.full((Hh, Ww), -1e3, np.float32); p = np.asarray(pts, np.float32)
    m = (p[:, 0] >= FMIN) & (p[:, 0] < FMAX) & (p[:, 1] >= LMIN) & (p[:, 1] < LMAX)
    gx = ((p[m, 0] - FMIN) / CELL).astype(int); gy = ((p[m, 1] - LMIN) / CELL).astype(int)
    np.maximum.at(rad, (gx, gy), p[m, 2]); rad[rad < -1e2] = 0.0
    return np.clip(rad, 0, 5) / 5.0


def radar_bev(xr, yr, db, R2, t2):
    xl = R2[0, 0] * xr + R2[0, 1] * yr + t2[0]; yl = R2[1, 0] * xr + R2[1, 1] * yr + t2[1]
    m = (xl >= FMIN) & (xl < FMAX) & (yl >= LMIN) & (yl < LMAX) & np.isfinite(db)
    gx = ((xl[m] - FMIN) / CELL).astype(int); gy = ((yl[m] - LMIN) / CELL).astype(int)
    num = np.zeros((Hh, Ww), np.float32); cnt = np.zeros((Hh, Ww), np.float32)
    np.add.at(num, (gx, gy), db[m]); np.add.at(cnt, (gx, gy), 1.0)
    return num / np.maximum(cnt, 1.0)


# ===========================================================================
# Cluster path: near-duplicate helpers (one-line-compressed variants, kept
# namespaced per the merge spec since they are not byte-identical to the
# canonical ones above) + the proper DDPM/ADM diffusion stack & dataset glue.
# ===========================================================================
def _cluster_lidar_bev(pts):
    rad = np.full((Hh, Ww), -1e3, np.float32); p = np.asarray(pts, np.float32)
    m = (p[:, 0] >= FMIN) & (p[:, 0] < FMAX) & (p[:, 1] >= LMIN) & (p[:, 1] < LMAX)
    gx = ((p[m, 0] - FMIN) / CELL).astype(int); gy = ((p[m, 1] - LMIN) / CELL).astype(int)
    np.maximum.at(rad, (gx, gy), p[m, 2]); rad[rad < -1e2] = 0.0; return np.clip(rad, 0, 5) / 5.0


def _cluster_radar_bev(xr, yr, db, R2, t2):
    xl = R2[0, 0] * xr + R2[0, 1] * yr + t2[0]; yl = R2[1, 0] * xr + R2[1, 1] * yr + t2[1]
    m = (xl >= FMIN) & (xl < FMAX) & (yl >= LMIN) & (yl < LMAX) & np.isfinite(db)
    gx = ((xl[m] - FMIN) / CELL).astype(int); gy = ((yl[m] - LMIN) / CELL).astype(int)
    num = np.zeros((Hh, Ww), np.float32); cnt = np.zeros((Hh, Ww), np.float32)
    np.add.at(num, (gx, gy), db[m]); np.add.at(cnt, (gx, gy), 1.0); return num / np.maximum(cnt, 1.0)


def _cluster_depth_gt(pts, calib):
    ci = calib["color_intrinsics"]; W0, H0 = ci["width"], ci["height"]
    sx, sy = IW / W0, IH / H0; fx, fy = ci["fx"] * sx, ci["fy"] * sy; cx, cy = ci["cx"] * sx, ci["cy"] * sy
    L2C = np.linalg.inv(np.array(calib["camera_to_lidar"], float))
    P = np.asarray(pts, np.float32)[:, :3]; Pc = (L2C[:3, :3] @ P.T).T + L2C[:3, 3]; z = Pc[:, 2]; fr = z > 0.3
    u = fx * Pc[fr, 0] / z[fr] + cx; v = fy * Pc[fr, 1] / z[fr] + cy; zz = z[fr]
    inb = (u >= 0) & (u < IW) & (v >= 0) & (v < IH) & (zz >= DMIN) & (zz < DMAX)
    fw = (u[inb] / DS).astype(int); fh = (v[inb] / DS).astype(int)
    b = np.clip(((zz[inb] - DMIN) / (DMAX - DMIN) * ND).astype(int), 0, ND - 1)
    g = np.full((FH, FW), -1, np.int64); o = np.argsort(-zz[inb]); g[fh[o], fw[o]] = b[o]; return g


def timestep_embedding(t, dim):                                        # sinusoidal, Transformer/DDPM-style
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1))
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], -1)
    return F.pad(emb, (0, 1)) if dim % 2 else emb


class ResBlock(nn.Module):                                             # DDPM/ADM residual block with t-embedding (FiLM-add)
    def __init__(self, ci, co, temb):
        super().__init__()
        self.in_layers = nn.Sequential(nn.GroupNorm(8, ci), nn.SiLU(), nn.Conv2d(ci, co, 3, 1, 1))
        self.emb = nn.Linear(temb, co)
        self.out_layers = nn.Sequential(nn.GroupNorm(8, co), nn.SiLU(), nn.Conv2d(co, co, 3, 1, 1))
        self.skip = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()
    def forward(self, x, temb):
        h = self.in_layers(x) + self.emb(temb)[:, :, None, None]       # inject timestep into EVERY block
        return self.out_layers(h) + self.skip(x)


class AttnBlock(nn.Module):                                            # self-attention over the BEV grid (low-res levels)
    def __init__(self, c):
        super().__init__(); self.norm = nn.GroupNorm(8, c); self.qkv = nn.Conv2d(c, c * 3, 1); self.proj = nn.Conv2d(c, c, 1)
    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, 1)
        q = q.reshape(B, C, H * W).transpose(1, 2); k = k.reshape(B, C, H * W); v = v.reshape(B, C, H * W).transpose(1, 2)
        att = torch.softmax((q @ k) * (C ** -0.5), -1)                 # (B, HW, HW); softmax upcasts to fp32 under AMP
        out = (att @ v).transpose(1, 2).reshape(B, C, H, W)
        return x + self.proj(out)


class UNet(nn.Module):                                                 # proper conditional diffusion denoiser on the 64x64 BEV
    def __init__(self, in_ch, out_ch, base=64, mults=(1, 2, 4)):
        super().__init__(); self.base = base; temb = base * 4
        self.tmlp = nn.Sequential(nn.Linear(base, temb), nn.SiLU(), nn.Linear(temb, temb))
        chs = [base * m for m in mults]; L = len(chs)
        self.inp = nn.Conv2d(in_ch, base, 3, 1, 1)
        self.down = nn.ModuleList(); self.datt = nn.ModuleList(); self.dsmp = nn.ModuleList(); prev = base
        for i, c in enumerate(chs):                                    # attn + downsample on the deeper (low-res) levels
            self.down.append(ResBlock(prev, c, temb)); self.datt.append(AttnBlock(c) if i >= L - 2 else nn.Identity())
            self.dsmp.append(nn.Conv2d(c, c, 3, 2, 1) if i < L - 1 else nn.Identity()); prev = c
        self.m1 = ResBlock(prev, prev, temb); self.matt = AttnBlock(prev); self.m2 = ResBlock(prev, prev, temb)
        self.up = nn.ModuleList(); self.uatt = nn.ModuleList(); self.usmp = nn.ModuleList()
        for i, c in reversed(list(enumerate(chs))):
            self.up.append(ResBlock(prev + c, c, temb)); self.uatt.append(AttnBlock(c) if i >= L - 2 else nn.Identity())
            self.usmp.append(nn.Upsample(scale_factor=2, mode="nearest") if i > 0 else nn.Identity()); prev = c
        self.out = nn.Sequential(nn.GroupNorm(8, prev), nn.SiLU(), nn.Conv2d(prev, out_ch, 3, 1, 1))
    def forward(self, x, t):
        temb = self.tmlp(timestep_embedding(t, self.base)); h = self.inp(x); skips = []
        for rb, at, ds in zip(self.down, self.datt, self.dsmp): h = at(rb(h, temb)); skips.append(h); h = ds(h)
        h = self.m2(self.matt(self.m1(h, temb)), temb)
        for rb, at, us in zip(self.up, self.uatt, self.usmp): h = us(at(rb(torch.cat([h, skips.pop()], 1), temb)));
        return self.out(h)


class ResBackbone(nn.Module):
    """pretrained resnet50 -> /8 feature -> (context C + depth ND) head."""
    def __init__(self, pretrained=True):
        super().__init__(); import torchvision as tv
        w = tv.models.ResNet50_Weights.DEFAULT if pretrained else None
        m = tv.models.resnet50(weights=w)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2)   # /8, 512ch (resnet50 bottleneck)
        self.head = nn.Sequential(nn.Conv2d(512, 256, 3, 1, 1), nn.GroupNorm(8, 256), nn.SiLU(), nn.Conv2d(256, C + ND, 1))
    def forward(self, x): return self.head(self.stem(x))


class CamBEV(nn.Module):
    def __init__(self, bev_idx, arch="diffusion", radar=False, pretrained=True, base=64):
        super().__init__(); self.enc = ResBackbone(pretrained); self.register_buffer("bev_idx", bev_idx)
        self.arch = arch; self.radar = radar; rc = 1 if radar else 0
        if arch == "diffusion": self.net = UNet(1 + C + rc, 1, base=base)   # noisy + cond + radar? ; t injected inside
        else:
            def b(ci, co): return nn.Sequential(nn.Conv2d(ci, co, 3, 1, 1), nn.GroupNorm(8, co), nn.SiLU())
            self.net = nn.Sequential(b(C + rc, 64), b(64, 64), nn.Conv2d(64, 1, 1))
    def lift(self, feat):
        B = feat.shape[0]; ctx = feat[:, :C]; prob = feat[:, C:].softmax(1)
        frus = (ctx[:, :, None] * prob[:, None]).reshape(B, C, ND * FH * FW)
        bev = torch.zeros(B, C, Hh * Ww, device=feat.device)
        m = self.bev_idx >= 0; bev.index_add_(2, self.bev_idx[m], frus[:, :, m])
        return bev.reshape(B, C, Hh, Ww)
    def cond(self, img):
        feat = self.enc(img); return self.lift(feat), feat[:, C:]       # cond BEV (B,C,H,W), depth logits


def shard_seq_map(ds):
    return [re.search(r"__(\d{4}\.\d{2}\.\d{2})__", os.path.basename(sh)).group(1) for sh in ds.shards]


def make_split(ds, mode, buffer=200, holdfrac=0.2):
    """-> (train_gidx, test_gidx). within_*: held-out contiguous middle window of the target seq + temporal buffer
    excluded from train. cross_*: train one sequence, test the other."""
    sseq = shard_seq_map(ds); seq_of = lambda gi: sseq[ds.index[gi][0]]
    seqs = sorted(set(sseq)); day, night = seqs[0], seqs[-1]            # 05.08 day, 05.11 night
    order = {}
    for gi in range(len(ds.index)): order.setdefault(seq_of(gi), []).append(gi)   # (shard,local) order = time order
    if mode.startswith("cross"):
        src = day if mode == "cross_d2n" else night; tgt = night if mode == "cross_d2n" else day
        return order[src], order[tgt]
    tgt = day if mode == "within_day" else night; o = order[tgt]; n = len(o)
    w0 = int(n * (0.5 - holdfrac / 2)); w1 = int(n * (0.5 + holdfrac / 2))
    test = o[w0:w1]; keep = set(o[:max(0, w0 - buffer)] + o[w1 + buffer:])
    train = [gi for gi in range(len(ds.index)) if (seq_of(gi) != tgt) or (gi in keep)]
    return train, test


class BevDS(torch.utils.data.Dataset):
    def __init__(self, ds, gidx, calib, radar):
        self.ds = ds; self.gidx = gidx; self.calib = calib; self.radar = radar
        self.R2 = {s: np.array(calib[s]["radar_to_lidar"], float)[:2, :2] for s in calib}
        self.t2 = {s: np.array(calib[s]["radar_to_lidar"], float)[:2, 3] for s in calib}
        self.seqid = {s: i for i, s in enumerate(sorted(calib))}
    def __len__(self): return len(self.gidx)
    def __getitem__(self, k):
        i = self.gidx[k]; s = self.ds[i]; seq = s["seq"]
        img = (cv2.resize(s["color"], (IW, IH)).astype(np.float32) / 255.0).transpose(2, 0, 1)
        lid = _cluster_lidar_bev(s["lidar"]); dgt = _cluster_depth_gt(s["lidar"], self.calib[seq])
        rad = np.zeros((Hh, Ww), np.float32)
        if self.radar:
            x, y, db = self.ds.radar_bev_xy(i); rad = _cluster_radar_bev(x, y, db, self.R2[seq], self.t2[seq])
        return (torch.tensor(img), torch.tensor(lid), torch.tensor(dgt).long(), torch.tensor(rad).float(), self.seqid[seq])


class ShardBatchSampler(torch.utils.data.Sampler):
    """shard-HOMOGENEOUS batches (one shard = one sequence) so (a) the lazy per-shard loader doesn't thrash and (b) every
    batch has a single seq -> a single lift geometry (set_bidx). Shuffles shard order + within-shard each epoch."""
    def __init__(self, ds, gidx, bs, shuffle=True, drop_last=False):
        self.bs = bs; self.shuffle = shuffle; self.drop_last = drop_last; blocks = {}
        for pos, gi in enumerate(gidx): blocks.setdefault(ds.index[gi][0], []).append(pos)
        self.blocks = list(blocks.values())
    def _batches(self):
        blks = [list(b) for b in self.blocks]
        if self.shuffle:
            import random; random.shuffle(blks)                        # shuffle shard ORDER + within-shard...
            for b in blks: random.shuffle(b)
        out = []
        for b in blks:                                                 # ...but keep each shard's batches CONTIGUOUS:
            for i in range(0, len(b), self.bs):                        # a cross-shard shuffle here makes the 1GB-per-shard
                chunk = b[i:i + self.bs]                               # lazy loader cache-miss on EVERY batch (hours/epoch)
                if self.drop_last and len(chunk) < self.bs: continue
                out.append(chunk)
        return out
    def __iter__(self): return iter(self._batches())
    def __len__(self): return len(self._batches())


def _default_root():                                                    # first existing: cluster path, then local Mac
    for p in ("~/gs_bundles/benchmark_v1_train", "~/CMU/Research/mobile_data_local/benchmark_v1_train"):
        p = os.path.expanduser(p)
        if os.path.isfile(os.path.join(p, "loader.py")): return p
    return os.path.expanduser("~/gs_bundles/benchmark_v1_train")


# ===========================================================================
# Subcommand: lift   (was bev_lift.main)
# ===========================================================================
def cmd_lift():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/CMU/Research/mobile_data_local/benchmark_v1_train"))
    ap.add_argument("--n", type=int, default=2000); ap.add_argument("--ep", type=int, default=40); ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--heldshard", type=int, default=4, help="held-out shard idx (4 = 05.08__04 DAY, camera visible; -1 = last/night)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, args.root); import loader
    ds = loader.Bench(args.root, "train"); print(f"[bev-lift] {len(ds)} frames; feat {FH}x{FW} D{ND} C{C} -> BEV {Hh}x{Ww}; dev {DEV}", flush=True)
    calib = {s: json.load(open(os.path.join(args.root, f"{s}.json"))) for s in ds.calib}
    bidx = {s: frustum_bev_idx(calib[s]) for s in calib}
    R2 = {s: np.array(calib[s]["radar_to_lidar"], float)[:2, :2] for s in calib}
    t2 = {s: np.array(calib[s]["radar_to_lidar"], float)[:2, 3] for s in calib}
    ciwh = {s: (calib[s]["color_intrinsics"]["width"], calib[s]["color_intrinsics"]["height"]) for s in calib}

    idxs = list(range(0, len(ds), max(1, len(ds) // args.n)))[:args.n]
    last = ds.index[-1][0] if args.heldshard < 0 else args.heldshard   # held-out shard (day shard => camera visible)
    IMG = []; RAD = []; LID = []; DGT = []; SEQ = []; split = []
    for c, i in enumerate(idxs):
        s = ds[i]; seq = s["seq"]
        img = cv2.resize(s["color"], (IW, IH)).astype(np.float32) / 255.0
        x, y, db = ds.radar_bev_xy(i); rb = radar_bev(x, y, db, R2[seq], t2[seq])
        IMG.append(img.transpose(2, 0, 1)); RAD.append(rb); LID.append(lidar_bev(s["lidar"]))
        DGT.append(depth_gt(s["lidar"], calib[seq])); SEQ.append(seq); split.append(ds.index[i][0] == last)
        if c % 400 == 0: print(f"  built {c}/{len(idxs)}", flush=True)
    IMG = np.array(IMG, np.float32); RAD = np.array(RAD, np.float32); LID = np.array(LID, np.float32)
    DGT = np.array(DGT); SEQ = np.array(SEQ); split = np.array(split)
    rmu, rsd = RAD[~split].mean(), RAD[~split].std() + 1e-6; RAD = (RAD - rmu) / rsd
    tr = np.where(~split)[0]; ev = np.where(split)[0]
    print(f"[bev-lift] train {len(tr)} / held-out {len(ev)}", flush=True)

    model = BEVLift(bidx[SEQ[tr[0]]]).to(DEV)
    def fwd_b(ii, seq):
        model.bev_idx = bidx[seq]                                   # seq-homogeneous batch -> one frustum index
        return model(torch.tensor(IMG[ii]).to(DEV), torch.tensor(RAD[ii][:, None]).to(DEV))
    def seq_batches(indices, shuffle):
        out = []
        for s in sorted(set(SEQ[indices].tolist())):
            ss = indices[SEQ[indices] == s]
            if shuffle: ss = np.random.permutation(ss)
            out += [(ss[i:i + args.bs], s) for i in range(0, len(ss), args.bs)]
        if shuffle: np.random.shuffle(out)
        return out
    if args.smoke:
        o, _ = fwd_b(tr[:2], SEQ[tr[0]]); cov = (model.lift(model.enc(torch.tensor(IMG[tr[:1]]).to(DEV)))[0].abs().sum(0) > 0).float().mean().item()
        print(f"[smoke] forward ok: out {tuple(o.shape)}  pooled-BEV coverage {cov:.2f}", flush=True); return

    opt = torch.optim.Adam(model.parameters(), 1.5e-3); torch.manual_seed(0)
    for ep in range(args.ep):
        model.train()
        for b, s in seq_batches(tr, True):
            pred, dlog = fwd_b(b, s); y = torch.tensor(LID[b]).to(DEV); dg = torch.tensor(DGT[b]).long().to(DEV)
            ce = F.cross_entropy(dlog.permute(0, 2, 3, 1).reshape(-1, ND), dg.reshape(-1), ignore_index=-1)   # mps-safe (no bool index)
            loss = F.l1_loss(pred, y) + 0.5 * ce                         # BEVDepth-style explicit depth supervision
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if ep % 10 == 0: print(f"    ep {ep} L1+0.5CE {loss.item():.4f}", flush=True)
    model.eval(); P = []; Y = []; EVO = []
    with torch.no_grad():
        for b, s in seq_batches(ev, False): P.append(fwd_b(b, s)[0].clamp(0, 1).cpu().numpy()); Y.append(LID[b]); EVO.append(b)
    pred = np.concatenate(P); y = np.concatenate(Y); evo = np.concatenate(EVO)   # global idx in pred/y order
    l1 = np.abs(pred - y).mean(); po = pred > 0.15; yo = y > 0.15
    iou = (po & yo).sum() / max(1, (po | yo).sum()); corr = np.corrcoef(pred.ravel(), y.ravel())[0, 1]
    print(f"\n=== CAMERA->BEV LIFT + radar anchor + lidar sup (held-out {len(ev)} fr) ===")
    print(f"  L1 {l1:.3f}   occ-IoU {iou:.3f}   corr {corr:.3f}")
    print(f"  (radar-only was corr ~0.10, Tier-1 sparse ~0; camera-lift corr jump => the DENSE camera carries the scene)")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sel = np.linspace(0, len(ev) - 1, 4).astype(int)
    fig, axs = plt.subplots(4, 4, figsize=(14, 13), facecolor="white")
    cols = ["camera", "radar BEV", "REAL lidar BEV", "pred (cam+radar->BEV)"]
    for r, s in enumerate(sel):
        ims = [IMG[evo[s]].transpose(1, 2, 0), RAD[evo[s]], y[s], pred[s]]
        for cc, im in enumerate(ims):
            axs[r, cc].imshow(im, origin=("upper" if cc == 0 else "lower"), cmap=(None if cc == 0 else "viridis"))
            axs[r, cc].axis("off")
            if r == 0: axs[r, cc].set_title(cols[cc], fontsize=10)
    fig.suptitle(f"Camera->BEV lift + radar anchor + lidar supervision (corr {corr:.2f}, IoU {iou:.2f})", fontsize=12)
    out = os.path.join(HERE, "eval_artifacts", "bev_lift.png")
    plt.tight_layout(rect=[0, 0, 1, 0.97]); plt.savefig(out, dpi=115, facecolor="white"); plt.close(fig); print(f"saved {out}", flush=True)


# ===========================================================================
# Subcommand: cluster   (was bev_cluster.main)
# ===========================================================================
def cmd_cluster():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=_default_root())
    ap.add_argument("--split", default="within_day", choices=["within_day", "within_night", "cross_d2n", "cross_n2d"])
    ap.add_argument("--arch", default="diffusion", choices=["diffusion", "regression"])
    ap.add_argument("--radar", action="store_true"); ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=80); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--T", type=int, default=200); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--buffer", type=int, default=200); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--base", type=int, default=64, help="diffusion UNet base width (mults 1,2,4; attn at low res)")
    ap.add_argument("--ema", type=float, default=0.999, help="EMA decay for the diffusion weights (used for sampling/eval)")
    ap.add_argument("--limit", type=int, default=0, help="cap train/eval frames for a quick CPU end-to-end test (0 = full run)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda" or a.smoke or a.limit, "full run needs a CUDA node (mps SIGBUSes on index_add); use --smoke (shapes) or --limit N (tiny CPU end-to-end test)"
    a.root = os.path.expanduser(a.root)                                 # expand ~ even if passed unquoted/programmatically
    assert os.path.isfile(os.path.join(a.root, "loader.py")), (
        f"--root={a.root!r} has no loader.py. The dataset folder itself must contain loader.py + *.json + train__*.npz "
        f"(loader is imported from --root, it is not a repo module). "
        f"Local Mac: --root ~/CMU/Research/mobile_data_local/benchmark_v1_train  |  cluster: ~/gs_bundles/benchmark_v1_train")
    sys.path.insert(0, a.root); import loader
    ds = loader.Bench(a.root, "train"); calib = {s: json.load(open(os.path.join(a.root, f"{s}.json"))) for s in ds.calib}
    bidx = {s: frustum_bev_idx(calib[s], dev) for s in calib}
    tr_g, ev_g = make_split(ds, a.split, a.buffer)
    if a.limit:                                                         # tiny CPU end-to-end test: cap frames (contiguous -> stays shard-local)
        tr_g = tr_g[:a.limit]; ev_g = ev_g[:max(a.bs, a.limit // 2)]
        print(f"[bev-cluster] *** LIMIT {a.limit}: end-to-end pipeline test on CPU (not a real result) ***", flush=True)
    print(f"[bev-cluster] split={a.split} arch={a.arch} radar={a.radar} pretrained={a.pretrained} | train {len(tr_g)} / held-out window {len(ev_g)} | dev {dev}", flush=True)
    sseq = shard_seq_map(ds)
    model = CamBEV(bidx[sseq[ds.index[tr_g[0]][0]]], a.arch, a.radar, a.pretrained, base=a.base).to(dev)
    ema = copy.deepcopy(model) if a.arch == "diffusion" else None        # EMA weights for sampling/eval
    if ema is not None:
        for p in ema.parameters(): p.requires_grad_(False)
    tr_ds = BevDS(ds, tr_g, calib, a.radar); ev_ds = BevDS(ds, ev_g, calib, a.radar)
    tl = torch.utils.data.DataLoader(tr_ds, batch_sampler=ShardBatchSampler(ds, tr_g, a.bs, True, drop_last=True), num_workers=a.workers, pin_memory=True)
    el = torch.utils.data.DataLoader(ev_ds, batch_sampler=ShardBatchSampler(ds, ev_g, a.bs, False, drop_last=False), num_workers=a.workers)
    seq_bidx = {self_i: bidx[s] for s, self_i in tr_ds.seqid.items()}
    betas = torch.linspace(1e-4, 0.02, a.T).to(dev); ac = torch.cumprod(1 - betas, 0)
    opt = torch.optim.AdamW(model.parameters(), 2e-4, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=dev.type == "cuda")
    nparam = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[bev-cluster] model {nparam:.1f}M params (backbone+{'diffusion UNet base '+str(a.base) if a.arch=='diffusion' else 'regression head'})", flush=True)

    def set_bidx(m, seqids): m.bev_idx = seq_bidx[int(seqids[0].item())]   # shard-blocked batch -> single seq

    @torch.no_grad()
    def ema_update():
        for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
        for be, bm in zip(ema.buffers(), model.buffers()): be.copy_(bm)   # BN running stats etc. (bev_idx reset at eval)

    if a.smoke:
        img, lid, dgt, rad, sid = next(iter(tl)); set_bidx(model, sid)
        cond, dlog = model.cond(img.to(dev))
        if a.radar: cond = torch.cat([cond, rad.to(dev)[:, None]], 1)
        if a.arch == "diffusion":
            t = torch.randint(0, a.T, (len(img),), device=dev)
            eps = model.net(torch.cat([torch.randn_like(lid.to(dev))[:, None], cond], 1), t)
            print(f"[smoke] cond {tuple(cond.shape)} dlog {tuple(dlog.shape)} eps {tuple(eps.shape)} ok", flush=True)
        else:
            print(f"[smoke] cond {tuple(cond.shape)} dlog {tuple(dlog.shape)} regout {tuple(model.net(cond).shape)} ok", flush=True)
        return

    import time; nbt = len(tl)
    for ep in range(a.epochs):
        model.train(); tot = 0; nb = 0; t0 = time.time()
        for bi, (img, lid, dgt, rad, sid) in enumerate(tl):
            img = img.to(dev); lid = lid.to(dev); dgt = dgt.to(dev); rad = rad.to(dev); set_bidx(model, sid)
            with torch.cuda.amp.autocast(enabled=dev.type == "cuda"):
                cond, dlog = model.cond(img)
                if a.radar: cond = torch.cat([cond, rad[:, None]], 1)
                ce = F.cross_entropy(dlog.permute(0, 2, 3, 1).reshape(-1, ND), dgt.reshape(-1), ignore_index=-1)
                if a.arch == "diffusion":
                    x0 = lid[:, None]; t = torch.randint(0, a.T, (len(img),), device=dev); eps = torch.randn_like(x0)
                    al = ac[t][:, None, None, None]; xt = al.sqrt() * x0 + (1 - al).sqrt() * eps
                    main_l = F.mse_loss(model.net(torch.cat([xt, cond], 1), t), eps)
                else:
                    main_l = F.l1_loss(model.net(cond)[:, 0], lid)
                loss = main_l + 0.5 * ce
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
            if ema is not None: ema_update()
            tot += loss.item(); nb += 1
            if bi % 50 == 0:                                            # intra-epoch heartbeat + throughput (so a slow epoch != a hang)
                elap = time.time() - t0; fps = (bi + 1) * a.bs / max(elap, 1e-6)
                eta_ep = (nbt - bi - 1) * elap / max(bi + 1, 1)
                print(f"    ep {ep} [{bi}/{nbt}] loss {loss.item():.4f}  {fps:.0f} fr/s  epoch-eta {eta_ep/60:.1f}m", flush=True)
        print(f"    ep {ep} done  mean-loss {tot/max(1,nb):.4f}  ({(time.time()-t0)/60:.1f}m, ~{(a.epochs-ep-1)*(time.time()-t0)/3600:.1f}h left)", flush=True)

    # ---- eval on the held-out window (diffusion: EMA weights for both conditioning + sampler) ----
    emodel = ema if ema is not None else model; emodel.eval()

    @torch.no_grad()
    def predict(cond):
        if a.arch == "regression": return model.net(cond)[:, 0].clamp(0, 1)
        B = cond.shape[0]; x = torch.randn(B, 1, Hh, Ww, device=dev); ts = torch.linspace(a.T - 1, 0, 40).long().to(dev)
        for j in range(40):
            t = ts[j]; al = ac[t]; tb = torch.full((B,), int(t), device=dev, dtype=torch.long)
            e = emodel.net(torch.cat([x, cond], 1), tb); x0 = ((x - (1 - al).sqrt() * e) / al.sqrt()).clamp(0, 1)
            ap_ = ac[ts[j + 1]] if j + 1 < 40 else torch.tensor(1.0, device=dev)
            x = ap_.sqrt() * x0 + (1 - ap_).sqrt() * e
        return x[:, 0].clamp(0, 1)
    P = []; Y = []
    with torch.no_grad():
        for img, lid, dgt, rad, sid in el:
            img = img.to(dev); set_bidx(emodel, sid); cond, _ = emodel.cond(img)
            if a.radar: cond = torch.cat([cond, rad.to(dev)[:, None]], 1)
            P.append(predict(cond).cpu().numpy()); Y.append(lid.numpy())
    pred = np.concatenate(P); y = np.concatenate(Y)
    mean_bev = y.mean(0)                                                 # trivial baseline (dataset mean)
    def mets(p):
        l1 = np.abs(p - y).mean(); po = p > 0.15; yo = y > 0.15; iou = (po & yo).sum() / max(1, (po | yo).sum())
        c = np.corrcoef(p.ravel(), y.ravel())[0, 1]; return l1, iou, c
    ml1, miou, mc = mets(np.broadcast_to(mean_bev, y.shape))
    pl1, piou, pc = mets(pred)
    print(f"\n=== BEV CLUSTER — {a.split} held-out window ({len(ev_g)} fr), arch={a.arch} pretrained={a.pretrained} radar={a.radar} ===")
    print(f"  mean-BEV baseline : L1 {ml1:.3f}  occ-IoU {miou:.3f}  corr {mc:.3f}")
    print(f"  model             : L1 {pl1:.3f}  occ-IoU {piou:.3f}  corr {pc:.3f}")
    verdict = "model BEATS mean-BEV -> reconstructs the unseen window" if pc > mc else "model <= mean-BEV: NO generalization at this setting"
    tiny = "  [NOTE: tiny held-out set -> mean-BEV is near-trivial; not representative]" if len(ev_g) < 200 else ""
    print(f"  => corr {pc:.3f} vs {mc:.3f} baseline: {verdict}{tiny}   (held-out window = unseen scene; GS twin ~0 here)")
    torch.save(emodel.state_dict(), os.path.join(HERE, f"bev_cluster_{a.split}_{a.arch}.pt"))   # EMA weights for diffusion
    np.savez(os.path.join(HERE, "eval_artifacts", f"bev_cluster_{a.split}.npz"), pred=pred[:40], y=y[:40])
    print("[bev-cluster] saved checkpoint + preds", flush=True)


# ===========================================================================
# Subcommand: diffusion   (was bev_diffusion.main)
# ===========================================================================
def cmd_diffusion():
    os.environ.setdefault("BEV_CPU", "1")
    class _SimpleUNet(nn.Module):                                       # small conditional-diffusion U-Net (inlined from the removed recon.py)
        def __init__(self, in_ch, out_ch, f=48):
            super().__init__()
            def blk(ci, co): return nn.Sequential(nn.Conv2d(ci, co, 3, 1, 1), nn.GroupNorm(8, co), nn.SiLU(),
                                                  nn.Conv2d(co, co, 3, 1, 1), nn.GroupNorm(8, co), nn.SiLU())
            self.d1 = blk(in_ch, f); self.d2 = blk(f, f * 2); self.mid = blk(f * 2, f * 2)
            self.u2 = blk(f * 2 + f * 2, f); self.u1 = blk(f + f, f); self.out = nn.Conv2d(f, out_ch, 1)
            self.pool = nn.MaxPool2d(2); self.up = nn.Upsample(scale_factor=2, mode="nearest")
        def forward(self, x):
            e1 = self.d1(x); e2 = self.d2(self.pool(e1)); m = self.mid(self.pool(e2))
            d2 = self.u2(torch.cat([self.up(m), e2], 1)); d1 = self.u1(torch.cat([self.up(d2), e1], 1))
            return self.out(d1)

    class CamDiff(nn.Module):
        """camera -> BEV-lift conditioning features + depth logits; diffusion UNet denoises lidar BEV | cond."""
        def __init__(self, bev_idx):
            super().__init__(); self.enc = CamEnc(); self.register_buffer("bev_idx", bev_idx)
            self.unet = _SimpleUNet(1 + C + 1, 1)                        # noisy(1) + cond(C) + t(1) -> eps(1)
        def cond(self, img):
            feat = self.enc(img); ctx = feat[:, :C]; prob = feat[:, C:].softmax(1)
            frus = (ctx[:, :, None] * prob[:, None]).reshape(img.shape[0], C, ND * FH * FW)
            bev = torch.zeros(img.shape[0], C, Hh * Ww, device=img.device)
            m = self.bev_idx >= 0; bev.index_add_(2, self.bev_idx[m], frus[:, :, m])
            return bev.reshape(img.shape[0], C, Hh, Ww), feat[:, C:]         # cond BEV, depth logits

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/CMU/Research/mobile_data_local/benchmark_v1_train"))
    ap.add_argument("--n", type=int, default=1200); ap.add_argument("--ep", type=int, default=30); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--T", type=int, default=100); ap.add_argument("--heldshard", type=int, default=4)
    args = ap.parse_args()
    sys.path.insert(0, args.root); import loader
    ds = loader.Bench(args.root, "train"); print(f"[bev-diff] {len(ds)} frames (NO radar); dev {DEV}", flush=True)
    calib = {s: json.load(open(os.path.join(args.root, f"{s}.json"))) for s in ds.calib}
    bidx = {s: frustum_bev_idx(calib[s]) for s in calib}
    idxs = list(range(0, len(ds), max(1, len(ds) // args.n)))[:args.n]
    IMG = []; LID = []; DGT = []; SEQ = []; split = []
    for c, i in enumerate(idxs):
        s = ds[i]; seq = s["seq"]
        IMG.append((cv2.resize(s["color"], (IW, IH)).astype(np.float32) / 255.0).transpose(2, 0, 1))
        LID.append(lidar_bev(s["lidar"])); DGT.append(depth_gt(s["lidar"], calib[seq]))
        SEQ.append(seq); split.append(ds.index[i][0] == args.heldshard)
        if c % 400 == 0: print(f"  built {c}/{len(idxs)}", flush=True)
    IMG = np.array(IMG, np.float32); LID = np.array(LID, np.float32); DGT = np.array(DGT); SEQ = np.array(SEQ); split = np.array(split)
    tr = np.where(~split)[0]; ev = np.where(split)[0]
    print(f"[bev-diff] train {len(tr)} / held-out {len(ev)}", flush=True)
    betas = torch.linspace(1e-4, 0.02, args.T).to(DEV); ac = torch.cumprod(1 - betas, 0)
    model = CamDiff(bidx[SEQ[tr[0]]]).to(DEV); opt = torch.optim.Adam(model.parameters(), 1.5e-3); torch.manual_seed(0)

    def seq_batches(indices, shuffle):
        out = []
        for s in sorted(set(SEQ[indices].tolist())):
            ss = indices[SEQ[indices] == s]
            if shuffle: ss = np.random.permutation(ss)
            out += [(ss[i:i + args.bs], s) for i in range(0, len(ss), args.bs)]
        if shuffle: np.random.shuffle(out)
        return out

    for ep in range(args.ep):
        model.train()
        for b, s in seq_batches(tr, True):
            model.bev_idx = bidx[s]
            img = torch.tensor(IMG[b]).to(DEV); cond, dlog = model.cond(img)
            x0 = torch.tensor(LID[b][:, None]).to(DEV); t = torch.randint(0, args.T, (len(b),), device=DEV)
            eps = torch.randn_like(x0); a = ac[t][:, None, None, None]
            xt = a.sqrt() * x0 + (1 - a).sqrt() * eps; tch = (t.float() / args.T)[:, None, None, None].expand(-1, 1, Hh, Ww)
            pred = model.unet(torch.cat([xt, cond, tch], 1))
            dg = torch.tensor(DGT[b]).long().to(DEV)
            ce = F.cross_entropy(dlog.permute(0, 2, 3, 1).reshape(-1, ND), dg.reshape(-1), ignore_index=-1)
            loss = F.mse_loss(pred, eps) + 0.5 * ce
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if ep % 10 == 0: print(f"    ep {ep} eps+0.5CE {loss.item():.4f}", flush=True)
    model.eval()

    @torch.no_grad()
    def ddim(idx, seq, steps=30):
        model.bev_idx = bidx[seq]; cond, _ = model.cond(torch.tensor(IMG[idx]).to(DEV))
        x = torch.randn(len(idx), 1, Hh, Ww, device=DEV); ts = torch.linspace(args.T - 1, 0, steps).long().to(DEV)
        for j in range(steps):
            t = ts[j]; a = ac[t]; tch = torch.full((len(idx), 1, Hh, Ww), float(t) / args.T, device=DEV)
            e = model.unet(torch.cat([x, cond, tch], 1)); x0 = ((x - (1 - a).sqrt() * e) / a.sqrt()).clamp(0, 1)
            ap_ = ac[ts[j + 1]] if j + 1 < steps else torch.tensor(1.0, device=DEV)
            x = ap_.sqrt() * x0 + (1 - ap_).sqrt() * e
        return x.clamp(0, 1).cpu().numpy()[:, 0]

    P = []; Y = []; EVO = []
    with torch.no_grad():
        for b, s in seq_batches(ev, False): P.append(ddim(b, s)); Y.append(LID[b]); EVO.append(b)
    pred = np.concatenate(P); y = np.concatenate(Y); evo = np.concatenate(EVO)
    l1 = np.abs(pred - y).mean(); po = pred > 0.15; yo = y > 0.15; iou = (po & yo).sum() / max(1, (po | yo).sum())
    corr = np.corrcoef(pred.ravel(), y.ravel())[0, 1]; sharp = np.mean([np.abs(np.gradient(p)).mean() for p in pred])
    ys = np.mean([np.abs(np.gradient(yy)).mean() for yy in y])
    print(f"\n=== CAM->BEV DIFFUSION (no radar), lidar-supervised (held-out {len(ev)} fr) ===")
    print(f"  L1 {l1:.3f}   occ-IoU {iou:.3f}   corr {corr:.3f}   sharp {sharp:.4f} (real {ys:.4f})")
    print(f"  (diffusion -> sharp sample; corr>0 => camera+prior carries the scene; ~0 => scale-limited hallucination)")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sel = np.linspace(0, len(pred) - 1, 4).astype(int)
    fig, axs = plt.subplots(4, 3, figsize=(11, 13), facecolor="white")
    for r, sidx in enumerate(sel):
        for cc, (im, t) in enumerate([(IMG[evo[sidx]].transpose(1, 2, 0), "camera"), (y[sidx], "REAL lidar BEV"), (pred[sidx], "DIFFUSION sample (cam->BEV)")]):
            axs[r, cc].imshow(im, origin=("upper" if cc == 0 else "lower"), cmap=(None if cc == 0 else "viridis")); axs[r, cc].axis("off")
            if r == 0: axs[r, cc].set_title(t, fontsize=10)
    fig.suptitle(f"Camera->BEV diffusion (no radar), lidar-supervised (corr {corr:.2f}, IoU {iou:.2f})", fontsize=12)
    out = os.path.join(HERE, "eval_artifacts", "bev_diffusion.png")
    plt.tight_layout(rect=[0, 0, 1, 0.97]); plt.savefig(out, dpi=115, facecolor="white"); plt.close(fig); print(f"saved {out}", flush=True)


# ===========================================================================
# Subcommand: overlay   (was bev_overlay.main)
# ===========================================================================
def cam_fan_bev(img, bidx):
    """splat per-feature-cell camera intensity over all depth bins into BEV (uniform-depth lift) -> (Hh,Ww)."""
    gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (FW, FH)).astype(np.float32) / 255.0   # (FH,FW)
    inten = np.tile(gray.reshape(-1), ND)                                   # (ND*FH*FW,) order (ND,FH,FW) == bidx
    idx = bidx; m = idx >= 0
    num = np.zeros(Hh * Ww, np.float32); cnt = np.zeros(Hh * Ww, np.float32)
    np.add.at(num, idx[m], inten[m]); np.add.at(cnt, idx[m], 1.0)
    return (num / np.maximum(cnt, 1.0)).reshape(Hh, Ww) * (cnt.reshape(Hh, Ww) > 0)


def cmd_overlay():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/CMU/Research/mobile_data_local/benchmark_v1_train"))
    ap.add_argument("--n", type=int, default=4); ap.add_argument("--shard", type=int, default=2)   # day shard
    args = ap.parse_args()
    sys.path.insert(0, args.root); import loader
    ds = loader.Bench(args.root, "train")
    calib = {s: json.load(open(os.path.join(args.root, f"{s}.json"))) for s in ds.calib}
    bidx = {s: frustum_bev_idx(calib[s]).cpu().numpy() for s in calib}
    R2 = {s: np.array(calib[s]["radar_to_lidar"], float)[:2, :2] for s in calib}
    t2 = {s: np.array(calib[s]["radar_to_lidar"], float)[:2, 3] for s in calib}
    sh_frames = [i for i, (si, li) in enumerate(ds.index) if si == args.shard]
    sel = [sh_frames[k] for k in np.linspace(0, len(sh_frames) - 1, args.n).astype(int)]
    ext = [LMAX, LMIN, FMIN, FMAX]                                           # lat (x, flipped), fwd (y)

    fig, axs = plt.subplots(2, args.n, figsize=(4.2 * args.n, 9), facecolor="white")
    for c, i in enumerate(sel):
        s = ds[i]; seq = s["seq"]
        cam = cam_fan_bev(s["color"], bidx[seq]); lid = lidar_bev(s["lidar"])
        x, y, db = ds.radar_bev_xy(i)
        xl = R2[seq][0, 0] * x + R2[seq][0, 1] * y + t2[seq][0]; yl = R2[seq][1, 0] * x + R2[seq][1, 1] * y + t2[seq][1]
        thr = np.nanpercentile(db, 97); strong = (db >= thr) & (xl >= FMIN) & (xl < FMAX) & (yl >= LMIN) & (yl < LMAX)
        axs[0, c].imshow(cv2.resize(s["color"], (IW, IH))); axs[0, c].axis("off"); axs[0, c].set_title(f"camera (frame {i})", fontsize=9)
        ax = axs[1, c]
        ax.imshow(lid > 0.05, extent=ext, origin="lower", cmap=ListedColormap(["white", "0.15"]), alpha=1.0)   # lidar GT (black)
        camm = np.ma.masked_where(cam < 0.02, cam)
        ax.imshow(camm, extent=ext, origin="lower", cmap="Blues", alpha=0.55, vmin=0, vmax=0.8)                 # camera fan (blue)
        ax.scatter(yl[strong], xl[strong], s=14, c="red", marker="x", linewidths=1.2, label="radar anchor")     # radar (red x)
        ax.set_xlim(LMAX, LMIN); ax.set_ylim(FMIN, FMAX); ax.set_aspect("equal")
        ax.set_xlabel("lateral (m)"); ax.set_ylabel("forward (m)"); ax.set_title("BEV: lidar GT(blk) · cam fan(blue) · radar(red)", fontsize=8)
    fig.suptitle("Camera BEV-lift fan (depth-ambiguous) + radar anchors + lidar GT — the architecture's spatial logic", fontsize=12)
    out = os.path.join(HERE, "eval_artifacts", "bev_overlay.png")
    plt.tight_layout(rect=[0, 0, 1, 0.97]); plt.savefig(out, dpi=120, facecolor="white"); plt.close(fig); print(f"saved {out}")


if __name__ == "__main__":
    _c = sys.argv.pop(1); {"lift": cmd_lift, "cluster": cmd_cluster, "diffusion": cmd_diffusion, "overlay": cmd_overlay}[_c]()
