# Scene reconstruction & cross-sensor depth — what was tested (cam+lidar GS → the radar case)

**Throughline:** reconstruction works where a sensor actually *measures* the scene; it fails wherever we made one
sensor stand in for another. Radar is a sparse metric *anchor*, never a scene carrier; the camera carries appearance;
lidar carries depth/geometry (at build/training, not inference).

Metric unless noted: BEV detection AP (euclid centre ≤ 2 m cars / 1 m person), greedy by score; "corr" = Pearson of
predicted vs real lidar BEV/RA. Scripts named per section; all artifacts under `eval_artifacts/`.

---

## A. Cam + lidar GS reconstruction (starting point) — `gsfit` / `gsmove` / `gs.py export`+`gs.py train`
Lidar-GS twin: geometry = lidar (never optimised, zero-parallax), appearance = camera-fitted colours/opacities.

| what | result | verdict |
|---|---|---|
| twin vs temporal-mean baseline | static: mean wins (47.7/26.1); translation 6.3 m: twin **+2.1 dB**; rotation 81°: twin **+7.2 dB** | twin beats averaging under motion |
| twin depth read | 0.07–0.37 m near, degrades at depth edges | measurement-grade for static geometry |

**Role:** per-scene *map*, lidar used at **build** not inference; **not generalizable** (a new scene needs a fresh lidar build).

## B. Reconstruction → depth-for-detection — `twin_detect`, cluster `gs.py train`
Camera (FRCNN) detects + bearing; depth from a reconstruction source.

| depth source | BEV-AP | verdict |
|---|---|---|
| monocular (camera-only estimation) | 0.03 | camera cannot estimate range |
| reprojected-lidar point-map (clean-assign) | **0.60–0.68** = live-lidar ceiling | the oracle geometry; the robust artifact |
| lite CPU GS render | 0.14–0.16 | looked architectural (it wasn't) |
| **full CUDA gsplat render** | motion **0.63–0.67**; static-8800 0.66; static-14936 **0.00** | near-ceiling **when the fit is sound** (parallax / open static); collapses on adversarial static geometry (near object vs close same-bearing background). **z-buffer** readout = robust + precise where sound, but can't fix a wrong single-view fit |

**Role settled:** the twin replaces *live* lidar at inference for *static* objects in a *pre-mapped* scene; beats the
point-map only on **motion** windows; else its value is **photometric** (novel-view / smoke appearance).

## C. Smoke protocol (deployment payoff) — `smoke.py bracket`, `smoke.py bevfig`, `reconstruct_smoke`
Real 10.15 smoke layers degrade clean 05.08 static-car frames (camera haze + beam-exact lidar occlusion + near-field
flood); camera detects on the smoke image, depth from each source.

| depth source (smoke-camera dets) | BEV-AP | 
|---|---|
| smoke live-lidar (occluded + near-flooded) | **0.00** |
| radar (penetrates, coarse) | 0.05 |
| **pre-smoke lidar MAP** | **0.63** (≈ clean ceiling 0.66) |

Gate: camera 2D-AP survives smoke (0.76 → 0.74) ⇒ a depth problem, not a detection one.
**Caveat:** depth is ~97 % lidar (live + *memorized* map); the robustness is **temporal lidar memory**, not tri-sensor fusion.

## D. Generalizing via sensor *translation* (the radar case) — ALL FAIL
`radar.py` (`forward` subcommand) — distillation arm removed (one-time experiment; result below)

| attempt | result | verdict |
|---|---|---|
| radar→lidar direct regression (K-Radar MDN) | info-limited (blurry mean) | ✗ |
| lidar→radar **feature distillation** | distill < baseline at every λ, distill ≤ null | ✗ radar info-limit |
| lidar→radar **forward model + inverse** | raw radar BEV = **99.9 % fixed sensor field**; object residual corr **0.22** | ✗ radar return ≠ f(lidar geometry): material/RCS missing |

**Unifying result:** lidar & radar carry **complementary, not nested** information — neither predicts the other in
*either* direction. **Fuse, don't translate.**

## E. Fuse instead — `fusion.py route`
Reliability-routed depth (camera + lidar / radar / pre-smoke-map; cross-sensor gate: trust live lidar only if it agrees
with the clean map).

| depth source | CLEAR | SMOKE |
|---|---|---|
| live-lidar | 0.63 | **0.00** |
| radar | 0.11 | 0.05 |
| pre-smoke MAP | 0.60 | 0.63 |
| **ROUTED FUSION** | **0.63** | **0.63** |
| oracle route (upper bound) | 0.68 | 0.65 |

Robust across both conditions where no single live sensor is. **But routing was ~97 % lidar (live+map) / 4–9 % radar**
⇒ "camera recognition + lidar-with-memory"; radar vestigial for *static* pre-mapped scenes. Radar's genuine role
(movers / unmapped objects in smoke) is untested here (static scene; smoke captures have movers but drives unmounted).

## F. Generalize via a generative (diffusion) prior + radar — (de-risk experiment code removed; result retained below)
Target: dense lidar BEV / RA, conditioned on camera + radar variants. Benchmark `benchmark_v1_train` (18k, dense
camera + dense radar RA + lidar).

| test | corr(pred, lidar) | verdict |
|---|---|---|
| Tier-1: diffusion vs regression, sparse radar + camera-detection fans | ~0.00 | conditioning underdetermines; diffusion = sharp hallucination; regression = blurry mean |
| De-risk A: **dense radar RA → BEV** | 0.11 | dense radar still doesn't carry the scene |
| De-risk A′: **native RA tensor** (not BEV) → lidar RA | 0.097 | representation is **not** the lever |

**Radar-representation question closed:** BEV / native-RA / RAD all give **corr ~0.10** — radar sees reflectivity (no
elevation, coarse azimuth), so it cannot carry the lidar scene regardless of representation; Doppler ≈ 0 for static
reconstruction (its value is movers / clutter-separation for *detection*).

---

## The one conclusion
Across translation, distillation, forward-modelling, fusion, and generative reconstruction, the same wall:
**you cannot recover what a sensor does not measure.** So the generalizable reconstruction — the open frontier — is
**camera→BEV lift + radar range-anchors + lidar supervision at scale** (a deliberate cluster build), **not** any
radar-to-scene model.

### Decision table (what to use)
| scene | depth for detection |
|---|---|
| clear, live sensors | live lidar (point-map / voxel); camera for recognition |
| static, pre-mapped, **smoke** | **pre-smoke lidar map** + smoke camera (0.63) — live lidar is 0.00 |
| motion window, camera-only inference | **full gsplat render** (near-ceiling); else point-map |
| any | **radar = sparse metric anchor only**, never the scene source |

### Scripts
`gs.py export`, `gs.py train`/`gs_run.sh`, `twin_detect.py`, `scene_recon.py` (`gsfit`/`gsmove`/
`gs_depth_maps`), `smoke.py bracket`, `smoke.py bevfig`, `smoke.py review`, `radar.py forward`,
`fusion.py route`.

## G. Tier-2: camera→BEV lift + radar anchor + lidar supervision — IMPLEMENTED — `bev.py lift`
The generalizable reconstruction. **Implemented and verified correct**, but a **cluster-scale method** that does not
converge at local MVP scale.

- **Camera→BEV LSS lift:** image encoder → context + per-pixel depth distribution; lift = prob-weighted context splatted
  into the 64×64 BEV via precomputed camera→lidar frustum geometry (verified: covers the forward cone).
- **Radar anchor:** dense radar BEV concatenated into the BEV decoder (metric anchor, not scene source).
- **Lidar supervision (train only):** L1 on output BEV **+ BEVDepth-style explicit depth supervision** (lidar projected
  into the image → cross-entropy on the lift's depth distribution). Inference = camera + radar only.

**Local MVP result** (day held-out so camera visible, 1163 train / 37 held-out, depth-sup, 30 CPU epochs): train loss
drops (1.29→0.72, depth CE learned), but **held-out corr −0.01, occ-IoU 0.00** — output collapses to near-empty.
Expected given 1163 frames vs LSS/BEVDepth's ~28k, from-scratch encoder, 30 CPU epochs, dense full-scene height target.
**Verdict:** right design + sound code, **cannot be validated locally — needs the cluster** (pretrained image backbone
+ full 18k + GPU + more epochs). The local de-risk proved the code path (geometry, lift, depth supervision, training)
and pinned requirements before committing GPU-weeks. mps SIGBUSes on `index_add` backward → `BEV_CPU=1` local / CUDA cluster.

## H. Radar-free generalizable variant: camera→BEV lift + DIFFUSION prior + lidar supervision — `bev.py diffusion`
Pause radar; make the cam+lidar reconstruction generalizable with a generative prior. Camera→BEV lift conditions a
conditional **diffusion** that *samples* the lidar BEV; lidar + BEVDepth depth supervision; **no radar** (the learned
prior replaces radar's metric anchoring).

**Local MVP** (day held-out, 1163 train, 30 CPU epochs): **corr −0.01, occ-IoU 0.085, sharpness 0.095 vs real 0.042.**
The diffusion produces **sharp, lidar-textured samples** (it learned the BEV *prior*) but in the **wrong places**
(`bev_diffusion.png`: col-3 speckle uncorrelated with col-2 real) → hallucination, not reconstruction. **Dropping
radar did not break the scale wall** — regression/lift were also corr ~0 locally; diffusion adds *sharpness/prior*,
not *correctness*. Needs the cluster (pretrained backbone + much more scale). **Generalization IS testable here** — a
held-out *time window* is a held-out *location* (a 30-min drive traverses many distinct scenes), so within-sequence
window-holdout and across-sequence day↔night are both valid (far stronger than the GS twin, which generalizes to
nothing beyond its single ~5-second window). The eval already holds out a trajectory segment, so corr ~0 is a
**genuine generalization test that failed at MVP scale** — a training-recipe/scale issue, not a data one.

**Net of A–H:** every reconstruction variant is now mapped. The generalizable camera→BEV reconstruction (±diffusion,
lidar-supervised, radar as optional anchor) is **implemented and correct** but a **cluster commitment** — needs a
pretrained image backbone, far more scale, and *more diverse scenes* than the 2-capture benchmark gives. Local
de-risks exhausted; next is the cluster run, not another local script.

---

## I. Cluster runbook — the generalization run — `bev.py cluster` + `bev_run.sh`
The cluster version of G/H, with the three things the local MVP lacked: a **pretrained resnet18 backbone**, the **full
18k streamed** (lazy loader + shard-blocked sampler, bounded memory), and a GPU. `bev.py`'s cluster path is nearly
self-contained (lift geometry, `lidar_bev`/`depth_gt`/`radar_bev`, and the UNet inlined); post-consolidation it imports
only `voxel_detector` (GRID/CELL → `boxes`), so ship `bev.py` + `voxel_detector.py` + `boxes.py` + the benchmark folder.
Smoke-tested on CPU (`--smoke`): split logic + backbone→lift→cond forward OK.

### Generalization protocol (the whole point)
A held-out **time window IS a held-out scene** — over a 30-min drive the platform traverses many distinct locations, so
the GS twin (§A/B) scores corr ~0 on any window it wasn't fit to. Two tests, both run:
- **Within-sequence** (`within_day`, `within_night`): hold out a **contiguous middle time-window** (20 %) of the target
  sequence, with a **temporal buffer** (±200 frames) excluded from train (no boundary leakage). Train on the rest
  (incl. the *other* sequence). Tests generalization to an unseen stretch of the *same* drive.
- **Across-sequence** (`cross_d2n`, `cross_n2d`): train one whole sequence → test the other (day↔night). The hard
  domain-gap test (lighting, scene, time).

### Steps
```
# 0. from the Mac — ship bev.py + its sibling imports (voxel_detector.py → boxes.py) + the benchmark:
scp bev.py voxel_detector.py boxes.py bev_run.sh  <user>@login-gpu.ece.local.cmu.edu:~/bev_run/
rsync -a ~/CMU/Research/mobile_data_local/benchmark_v1_train  <user>@login-gpu.ece.local.cmu.edu:~/gs_bundles/

# 1. login node -> COMPUTE node (login node is scp/submit only; NEVER train on it):
sinfo -o "%G" | sort -u                                   # find the GPU <type>
srun --gres=gpu:A100:1 --cpus-per-task=8 --mem=48G --time=08:00:00 --pty bash

# 2. on the compute node — the 4 splits (bev_run.sh builds the venv once: torch+torchvision cu121):
cd ~/bev_run
bash bev_run.sh within_day   --arch diffusion --epochs 80 --pretrained
bash bev_run.sh within_night --arch diffusion --epochs 80 --pretrained
bash bev_run.sh cross_d2n    --arch diffusion --epochs 80 --pretrained
bash bev_run.sh cross_n2d    --arch diffusion --epochs 80 --pretrained
#   +--radar to add the radar anchor;  --arch regression for the L1 (non-generative) control.

# 3. scp back — per split: bev_cluster_<split>_<arch>.pt  +  eval_artifacts/bev_cluster_<split>.npz (preds vs GT)
```

### Reading the result
Each run prints, on its **held-out window**: `corr` / `occ-IoU` / `L1`, for the **model** vs a **mean-BEV baseline**
(the dataset-mean occupancy — the score to beat; the MVP collapsed *to* this, corr ~0). The claim is proven iff
**model corr ≫ mean-BEV corr on held-out windows** (and cross-condition) — generalization the GS twin cannot do.
Then downstream: feed the reconstructed BEV depth into `twin_detect`-style detection and compare BEV-AP against the
point-map ceiling (§B 0.60–0.68) and the GS twin — the payoff is **detection on scenes the model never built**.

### ETA (80 epochs × 4 splits, bs 16, resnet18 /8 + 40-step DDIM eval)
H100/A100 ≈ **4–6 h/split** (~1 day for all 4); T4/L4 ≈ **16–24 h/split**. Regression arch is ~1.5× faster (no DDIM).
Start with `within_day` alone to check corr climbs off the mean-BEV baseline before committing all four.


---

# Appendix — original README reconstruction write-ups (moved 2026-12-15)

The detailed logs below were moved verbatim out of `late_fusion/README.md` (which kept only a detection-numbers
summary). They overlap sections A–I above; these are the fuller source write-ups.

## Scene reconstruction from camera+radar — #1: the radar temporal-median STATIC MAP (2026-12-11)

`scene_recon.py static` — tempcfar's discarded background kept as the product: with a quasi-static ego (phase
shift 0.0) the per-cell temporal median of the aligned radar BEV over a window IS a reconstruction of the static
scene. **Detection's FPs (walls, facades, parked cars persisting in the median) are reconstruction's TPs.**
Decomposition: `scene(t) = STATIC MAP (median) + movers (foreground = frame − median)` — movers average out of the
median and pop in the foreground (the detection/tracking input), no odometry needed.

Validation vs the lidar static map (above-ground occupancy, same window; night 16915–17000, 85 fr, ±1-cell):

| range | radar-static precision | structure recall | note |
|---|---|---|---|
| 0–10 m | 0.59 | 0.30 | near-field ground-bounce/multipath ring pollutes |
| 10–20 m | **0.96** | 0.17 | building facade + wall lines match lidar |
| 20–32 m | **0.99** | 0.47 | far facade mapped almost error-free |
| overall | 0.87 | 0.26 | **sparse but TRUSTWORTHY: map what radar asserts, trust it** |

A *reliable partial* scene map: it asserts ~1/4 of the lidar structure (strong reflectors — facades, metal, poles;
vegetation/diffuse stays dark) but what it asserts is 96–99 % right beyond 10 m. Figure
`eval_artifacts/scene_static_fig.png` (single frame ≈ median confirms scene statics; foreground isolates the mover +
its multipath arc with the verified GT box). Next: camera semantic/texture painting along bearings onto the static
map; then the SMOKE protocol — reconstruct during smoke from camera+radar only, evaluate vs the PRE-smoke lidar
static map of the same scene (free, honest GT where lidar fails).

**#1b — camera painting of the static map (`scene_recon.py paint`).** Each static cell projects a vertical strip
(ground → +2.5 m at the cell's BEV position) into the colour image via `inv(camera_to_lidar)`; the strip's median
colour textures the cell. **Radar places the structure, camera says what it looks like** — camera never asked for
depth (RGB-only); out-of-FOV structure stays radar-navy. Day 8800s: the parked-car row paints car-texture at 9–12 m,
tree line green at 15–21 m. Night 16915s: lit building bright at ~20–24 m, trees dark (correct, if subtle —
exposure-lifted); FOV covers ~40 % of structure cells (painted 393/904 night, 306/900 day). Metric structure from
radar, appearance from camera. Figures `eval_artifacts/scene_paint_2026{0508,0511}.png`.

**#2 — radar-anchored depth completion (`depth_estimation.py unet --radar`).** RGB ⊕ radar CFAR returns rendered as
VERTICAL range stripes at their bearing columns (radar has no elevation; nearest-wins, +validity channel) → same
U-Net, same lidar supervision; the RGB-only U-Net above is the built-in no-radar ablation. MIXED: anchors pay where
RGB has nothing (15–60 m: −0.7…−2.4 m med; **object px 5.23→4.23 m**) but raw-CFAR stripes POISON the 5–15 m band
(1.05→1.80 m — near-field multipath/ghost arcs painted as confident columns); downstream BEV flat (0.08 vs 0.10) per
the radar-coverage wall (28 % of cars). NEXT LEVER: source stripes from the SCENE track's temporal-median static map
(96–99 % precise) + foreground movers, not raw CFAR — keep true anchors, drop the ghost arcs that broke the mid-band.
Ckpt `depth_unet_radar_2026.05.11.pt`, log `eval_artifacts/logs/depth_unet_radar.log`.

**#A — GS-lite scene twin (`scene_recon.py splat`): billboard Gaussians on radar geometry, camera appearance,
pure-torch splatter (no CUDA).** Structure cells → vertical stacks of 4 Gaussians (each coloured at its own height from
the image); in-FOV ground → flat ground Gaussians; 4,404 splats for the day window. NO photometric position optimisation
— quasi-static ego means photometry cannot recover depth, so geometry stays radar's. Results (day 8800s): same-pose
render recognisable but SCHEMATIC (car masses, tree band, road/sky) at PSNR 14.2 dB — far below the temporal-mean image
(47.9 dB), expected and fair: with a static scene + fixed pose the mean image IS a photograph, so same-pose photometry
is the wrong axis for a 3D twin. The twin's value is what the flat painted map cannot do: NOVEL VIEWS (+1.2 m / +12°
renders plausibly), occlusion-aware rendering, a slot for tracked movers. CEILING: appearance fidelity bounded by
radar's geometric resolution (0.5 m cells, recall 0.26) — photoreal needs solution B (lidar-fitted 3DGS twin offline,
radar keeps it alive in smoke; CUDA/cluster). Figure `eval_artifacts/scene_splat_20260508.png`.

**#B (lite) — LIDAR-fitted Gaussian twin (`scene_recon.py gsfit`): geometry from lidar, appearance FITTED to the
camera.** Gaussians initialised ON the mid-frame lidar cloud (voxel 0.12 m, in-FOV → 4,668 splats; positions/scales
NEVER optimised — zero-parallax data cannot improve geometry photometrically); colours + opacities fitted by Adam
through a differentiable normalised splatter whose footprints are precomputed once for the fixed pose → a
sparse-compositing optimisation: 400 iters in ~2 min on the Mac CPU, no CUDA. Results (day 8800s): held-out PSNR on
covered pixels **26.0 dB** vs the radar-geometry twin's **14.2** (the +11.8 dB IS the value of lidar geometry) vs the
47.7 static-pose mean-image bound; same-pose render genuinely recognisable (cars with colour/shape, trees, curb), novel
views show TRUE parallax with honest holes (lidar shadows/sky). The smoke protocol's offline product: fit the twin
pre-smoke while lidar is clean; at runtime radar movers keep it alive and camera residuals flag change. Full gsplat
(densification/SH, CUDA cluster) is the fidelity upgrade — but position optimisation stays pointless until a capture
has real ego motion. Figure `eval_artifacts/scene_gsfit_20260508.png`.

**#B+agg — multi-frame static aggregation (`gsfit --agg 6`, default on).** Lidar analog of the radar median: a voxel
is STATIC iff occupied in ≥⌈agg/2⌉ of the sampled frames; union of persistent voxels initialises the twin. MEASURED
EFFECT: +58 splats, PSNR 26.0→26.1, coverage 87 % unchanged — black holes are VANTAGE-LOCKED: a quasi-static ego
gives every frame the same occlusion shadows, sky never returns (same physics as the FOV-handoff infeasibility). What
aggregation DOES buy: dropped-return/speckle fill and — the real value — MOVER EXCLUSION: anything that moved fails
persistence and is kept OUT of the static twin (previously baked in at its mid-frame position). Hole-filling beyond
this needs ego motion (real parallax) or declared-synthetic sky-dome/ground-extension cosmetics; the holes double as
the twin's uncertainty mask (residuals valid only on covered pixels).

**#B-move — MOVING-window twin (`scene_recon.py gsmove`): odometry + world-frame aggregation + held-out-POSE eval.**
Chained planar odometry (canonical `window_core.icp`), persistence aggregation in the world frame, appearance fitted
at 5 key poses, evaluated at 8 HELD-OUT poses. Finding the window was its own lesson: an ICP-displacement survey said
verified windows move 1.4–2.7 m — **spurious: the street is a translation-degenerate corridor (long wall ⇒ aperture
problem; ICP slides along it; the images prove the ego never moved)** — motion must be detected from IMAGES
(frame-diff scan over the extracted jpgs), which found the real segment: **0508 pids 3580–3660, the plaza colonnade
walkway, 6.3 m at 0.77 m/s** (and exposed 0511's 26800s "motion" as a passing car). On the true moving window: **the
metric story flips — twin 18.9 dB BEATS the temporal-mean baseline 16.8 dB (+2.1 dB) at held-out poses** (static:
mean wins 47.7 vs 26.1 trivially); the held-out render reproduces columns/arcade/planter at the correct perspective
while the mean smears. With real parallax, aggregation finally densifies (105k world points, 20.7k seen splats). ENG:
`window_core._normals` caches by `id(B)` — keep ALL clouds alive in a list when chaining icp (freed id reuse serves a
stale KD-tree; canonical window.py already does this). Figure `eval_artifacts/scene_gsmove_20260508_3580.png`; motion
survey `eval_artifacts/motion_candidates.png`.

**#B-move / rotation regime — multiview-pack window (`gsmove --pack .../multiview_v1/0508/win_6545-6890`,
pids 6675–6725 = the 13–18 s segment).** The pack supplies frames + the CANONICAL window.py odometry
(poses/quality/deskew) — gsmove consumes it directly instead of re-chaining ICP. The segment is a TURN IN PLACE
(net 0.05 m translation, **−81° yaw**, 0.11 m/s median; odom inl 0.82, cond 2, 0 bad): no parallax, but the FOV sweep
paints the twin from many headings. Result: **twin 20.6 dB vs temporal-mean 13.4 dB (+7.2 dB)** — the largest twin
margin yet (rotation destroys image averaging; the twin re-renders the new heading; the parked truck passes
persistence and re-renders correctly at the held-out pose). Three motion regimes now measured: static (mean wins,
47.7 vs 26.1) · translation 6.3 m (twin +2.1 dB) · rotation 81° (twin +7.2 dB). Figure `eval_artifacts/scene_gsmove_20260508_6675.png`.

**Gap-closure pass on the turn-segment twin** (same window, 4 upgrades): (1) SOFT Z-BUFFER occlusion baked into the
precomputed footprints (per-pixel nearest-splat depth, far entries down-weighted — kills background bleed, zero
runtime cost); (2) finer geometry (voxel 0.12→0.08 m, smaller splats → 40.9k); (3) learned PER-FRAME EXPOSURE in the
fit + closed-form exposure match at eval (the camera re-exposes during the pan; colours now in neutral-exposure space
— raw 20.0 / exposure-matched **21.8 dB** vs mean 13.8); (4) the big central hole was NOT lidar shadow but a
COLOUR-PROBE COVERAGE BUG — colour probed at 3 poses while the 81° sweep makes the truck door camera-visible only
mid-sweep; probing at all fit poses + midpoints fills it (truck now complete). Remaining gap to the real frame is the
honest lite-renderer ceiling: half-res splatting, isotropic Gaussians, no view-dependent colour, 480p source,
sky/foliage dropouts — exactly what full gsplat (CUDA cluster) buys; data path, poses, supervision validated.

**Far-background fix — TWO-TIER persistence.** The left-background hole was neither lidar shadow nor colour: at range
the BEAM SPACING exceeds a fine persistence voxel (0.08 m), so the same far surface lands in different voxels every
frame and fails the ≥3-frames test — the persistence filter was silently deleting the far scene. Fix: near tier
0.08 m/≥3 (strict — movers must fail), far tier ≥18 m at 0.30 m/≥2 (beam-spacing-matched), cutoff 45→60 m → +41k far
points; the distant parked-car row and trees render. Remaining left-edge black is PHYSICS: sky through canopy (no
return), wind-moved foliage (genuinely non-static → correctly fails persistence), the sub-voxel sign pole. Rule:
persistence voxel size must track beam spacing with range, or the filter confuses sparsity with transience.

**The left-blob forensic chain (five hypotheses, each tested; three real renderer bugs found on the way):**
(1) far-tier persistence vs beam spacing — REAL, fixed (two-tier, test/retention decoupled: pers 0.60 m ≥2, keep
0.18 m); (2) opacity collapse — EXONERATED (frozen-opacity run unchanged); (3) hard soft-z-buffer — REAL flaw: sparse
point clouds aren't watertight, a single stray near point erased everything behind it → DENSITY-AWARE occlusion (near
surface occludes only where its accumulated weight is opaque); (4) colour probing without occlusion — REAL bug:
background points sampled the foreground tree's dark pixels THROUGH it (blob mis-painted, not missing — in-pipeline
den dump proved coverage first, then row-profiling disproved it for the upper canopy) → occlusion-aware probing
(z-buffer margin < 1.5 m, best-visibility sample wins); (5) the residual core, MEASURED: backlit upper canopy gets
~200 raw returns per frame over ~24k pixels (sub-1 % fill) + wind — the sensor barely samples it → **declared-synthetic
backdrop dome** (image-painted at 60 m, only in directions with NO real geometry, low initial opacity so real surfaces
always win; 2,047 dome splats). Final render: COMPLETE (no holes); exposure-matched 21.4 dB vs mean 13.4; raw-covered
PSNR dips as newly-covered approximate regions enter the metric — completeness and per-pixel error trade off.

**v2 rerenders with the full fix stack (density-aware z-buffer, occlusion-aware probing, two-tier aggregation,
per-frame exposure, backdrop dome):**
- **3580s colonnade (translation 6.3 m, chained ICP):** render now FULLY covered (v1 had large holes top-left +
  bottom); exposure-matched 19.0 / raw 17.0 vs mean 16.8. Raw margin narrowed vs v1's 18.9 for the documented reason —
  newly covered approximate regions (canopy/dome, near-field) now count in the covered metric; completeness up,
  per-pixel average down. Figure `scene_gsmove_20260508_3580.png`.
- **14936s corridor (STATIC — rendered with `--noodom 1`, identity poses):** the v1 run was corrupted by the spurious
  corridor-ICP (5.83 m fake motion smearing the aggregate, 22.4 dB). With identity poses + fixes the twin is
  near-photographic: **raw 23.7 / exposure-matched 28.0 dB** (both cars, wall, hillside crisp); the temporal mean
  (35.6) wins as it always will on a static window. `--noodom` is the correct mode for image-verified-static windows
  on translation-degenerate streets. Figure `scene_gsmove_20260508_14936.png`.

**Distance FROM the reconstruction (`gsmove --deptheval 1`):** the twin renders a dense, occlusion-aware metric depth
map at any pose — distance REPLAYED from measurement, not estimated. Honest protocol: held-out poses' scans EXCLUDED
from the twin; their own raw lidar is the reference. Colonnade: **0.26 m (0–5 m) / 0.37 m (5–10 m)** —
measurement-grade, ~3–6× better than the best learned camera depth at 5–10 m (U-Net 1.05 m), no scene-memorization
caveat. Far tail (>10 m here = 2.7 % of pixels, grazing views through the arcade) degrades to 3–12 m from
weighted-MEAN depth mixing near-edge splats with far background — fix: front-surface (max-weight) depth not the mean;
and the backdrop DOME must be excluded from depth rendering (appearance prop, not geometry — including it poisoned the
far bands 4.4→3.1 m at 10–20 m when removed). Scope: static scene only (movers need radar), covered pixels only (holes
= uncertainty mask), pose known or localized. Completes the depth ledger's law: assemble measurements, don't estimate.

**Depth figure** `eval_artifacts/scene_depth_20260508_3580.png` — dense twin depth vs held-out raw lidar vs
|error| (near-zero everywhere except the arcade depth discontinuity). Plotting gotcha for sparse/NaN maps:
matplotlib's default antialiased resampling PROPAGATES NaN — a 90 %-NaN ground-truth panel renders blank; use
`interpolation="nearest"` for sparse depth/error images.

**Twin depth across all three regimes (`--deptheval 1 --backdrop 0`; held-out scans excluded; med|Δd|):**

| true range | colonnade (translation) | 14936s (static, --noodom) | 6675s (rotation, pack) |
|---|---|---|---|
| 0–5 m | 0.26 m | 0.17 m | **0.07 m** |
| 5–10 m | **0.37 m** | 1.61 m | 1.25 m |
| 10–20 m | 3.12 m | 2.35 m | 1.84 m |
| 20–40 m | 12.1 m | **1.38 m** | 1.54 m |

- The colonnade's bad far band was ITS OWN special case (grazing view through the arcade = pure depth discontinuity),
  not a property of the method: scenes with continuous far structure (stone wall + hillside, tree line + parked row)
  read 20–40 m depth at **~1.4–1.5 m** — usable at all ranges.
- Error maps confirm the rule everywhere: |Δd| ≈ 0 on continuous surfaces, residue at depth DISCONTINUITIES
  (weighted-mean edge mixing — the front-surface extraction fix targets exactly these).
- The 14936s render also shows the dark-SUV effect: black paint + glass absorb 865 nm → sparse returns → partial
  holes on the vehicle itself (a lidar property, visible as the honest mask).
- Figures `eval_artifacts/scene_depth_20260508_{3580,14936,6675}.png`.

**Dome role-separation fix:** the depth evals initially ran `--backdrop 0` (dome poisoned depth), which also stripped
the dome from the RGB panels — holes returned. Now STRUCTURAL: dome splats are tagged (index ≥ nreal) and participate
ONLY in RGB compositing, never in depth (`rm = gi < nreal` in every depth render). One run yields both products:
complete RGB (dome fills unknowables) + honest depth (dome regions stay masked); depth numbers identical to dome-off
runs (0.26/0.17/0.07 m). General principle: synthetic appearance props must be channel-scoped — paint, never measure.

## Radar-geometry twin vs lidar-geometry twin (`gsmove --geom radar`, day 14936 static, same pipeline)

Swap the geometry source: radar CFAR BEV points (fwd,lat,power) LIFTED to vertical columns (radar has no elevation
→ each range gets a ground→+3 m column), world-aggregated with BEV persistence (0.5 m cell, ≥2, 30 m wall, movers
filtered); camera appearance + render + depth-eval identical. Same window, held-out lidar as the depth GT:

| twin depth, med\|Δd\| | lidar geometry | RADAR geometry |
|---|---|---|
| 0–5 m | **0.17 m** | 4.95 m |
| 5–10 m | 1.61 m | 6.72 m |
| 10–20 m | 2.35 m | 6.66 m |
| 20–40 m | 1.38 m | 25.4 m |
| render PSNR (exp-matched) | 28.0 dB | 24.3 dB |
| twin points | ~114k | 23k (columns) |

- **Radar geometry is ~5–18× worse in depth and far sparser** — quantified. Three causes, visible in the figure:
  (1) **no elevation** → the column lift smears each return vertically, so a 12 m car-row return paints the hillside
  above/road below at 12 m too (depth layered by bearing, not surface); (2) **coarse azimuth** → lateral blur (blobby
  columns, panel c); (3) **~25 m wall** → the 20–40 m band collapses (25 m error = everything defaulted near).
- **RGB holds up far better than depth** (24.3 vs lidar 28.0, only −3.7 dB): once radar places a column at roughly the
  right range+bearing, the camera paints it convincingly — appearance tolerates the coarse geometry that depth does
  not. The bottom-black band is radar's near/elevation blind spot (no ground returns to lift).
- **The deployment reading:** the honest cost of the smoke regime. In clear air use the lidar twin; in smoke lidar
  dies and ONLY the radar twin survives — a coarse (~5 m) metric scene + a recognisable camera-painted render, beating
  the alternative (nothing). The right hybrid: **lidar twin built pre-smoke, radar used in-smoke to (a) update/validate
  it and (b) carry the moving objects** — radar geometry as the fallback scaffold, not the primary.
  Figures `scene_{gsmove,depth}_20260508_14936_radar.png`.

### Detection AP from a lidar-trained static twin (camera-only / radar-only / camera+radar at inference)

**Setup (`twin_detect.py`, day 05.08 static windows 14936-14966 + 8800-8829, 60 fr / 163 static-car GT, BEV-AP
euclid ≤ 2 m, pooled).** TWO CAVEATS BOUND EVERY NUMBER HERE:
- **Not comparable to the canonical verified-set APs.** Two *hand-picked static windows*, evaluated on *all 60 frames*
  (no held-out split) — a favorable static parked-car population, NOT the canonical verified eval split. Do **not**
  place 0.60 next to the published camera 0.32 / night 0.131. Only the **internal bracket on the identical 60 frames**
  is valid (same detector + frames, only the depth source swapped).
- **The "twin" here is reprojected lidar, NOT the rendered GS splat.** The window's raw lidar points aggregated and
  projected into the fixed camera (`FP._project_channels_z` stacked) — no Gaussian fit, no render. So these are the
  **oracle / CEILING of the reconstruction approach (perfect geometry)**, not the GS twin's output; the actual
  rendered splat (holes, edge-mixing, 0.07–0.37 m near read error) would land *below* 0.60.

Lidar BUILDS the map (offline survey); at inference there is no live lidar — the detector queries the pre-built points
at each box. Per-scene map, not generalizable (accepted: survey once, then run camera-only). Reprojected-twin vs
live-lidar in-box depth: **median |Δ| = 0.02 m** — NEAR-TAUTOLOGICAL (aggregated vs single-frame lidar = same
measurement), i.e. the geometry ceiling, not evidence a reconstruction reproduces lidar.

Two depth sources from the same offline lidar are deliberately separated — the **reprojected-lidar oracle** (raw
points projected, the geometry ceiling) and the **actual GS twin** (`scene_recon.gs_depth_maps`: lidar-initialised
Gaussians, colours+opacities fitted by differentiable splatting, DEPTH rendered by compositing each Gaussian's range +
a parallel HEIGHT render for ground removal):

| inference input | depth source | R | P | **BEV-AP** |
|---|---|---|---|---|
| camera-only | monocular estimation (floor) | – | – | 0.03 |
| camera-only | **GS twin render, soft** (opacity-weighted-mean) *(the actual recon)* | 0.36 | 0.30 | 0.16 |
| camera-only | **GS twin render, front-surface** *(the actual recon)* | 0.34 | 0.27 | 0.15 |
| camera-only | **GS twin render, CLEAN-assign** (depth+height, same readout as the 0.60 below) | 0.33 | 0.27 | 0.14 |
| camera-only | reproj-lidar, DIRECT **near**-assign (contaminated) | 0.39 | 0.29 | 0.16 |
| camera-only | reproj-lidar, DIRECT **clean** object-assign *(geometry CEILING, not a recon)* | 0.67 | 0.50 | **0.60** |
| camera-only | reproj-lidar, **LEARNED** depth head | 0.54 | 0.40 | 0.29 |
| camera-only | live single-frame lidar near *(ceiling, needs lidar@test)* | 0.44 | 0.41 | 0.21 |
| camera-only | live single-frame lidar clean *(ceiling, needs lidar@test)* | 0.70 | 0.65 | **0.63** |
| radar-only | radar CFAR clusters (own range) | 0.98 | 0.02 | 0.09 |
| camera+radar | clean-reproj primary + radar fills 8 uncovered boxes | 0.67 | 0.48 | **0.60** |

**Findings.** (0) **THE ACTUAL GS RENDER DOES NOT HELP — 0.14–0.16 at every readout, ≈ the naive near-assign (0.16),
~4× BELOW the 0.60 geometry ceiling.** Even the clean ground-removal + nearest-cluster assignment that lifts raw
points 0.16→0.60 can't lift the render past 0.14. Reason: rendering collapses every pixel to ONE
opacity-weighted-mean depth/height, and the splat footprints blur car+ground+background together, so per-pixel values
no longer form the clean multi-modal 3-D clusters the assignment exploits. The offline lidar map's entire value lives
in the **raw points + 3-D geometric association**; rendering them into a dense 2-D Gaussian depth image destroys that.
**Reconstruction-as-a-rendered-depth-image is the wrong tool for depth-to-detection; reconstruction-as-a-queryable-
point-map is the right one.** (The render is pure-CPU lite, half-res, 0.7–4.7 k splats; a full CUDA gsplat would
sharpen the front-surface and lift coverage, but one blended depth per pixel is architectural — the point map gives
0.60 for free, no render.) (1) **Perfect reconstruction geometry (reprojected lidar) reaches ~95 % of the live-lidar
ceiling camera-only** — 0.60 vs 0.63, 20× the mono floor — the UPPER BOUND, from keeping points not rendering them.
(2) **DIRECT ≫ LEARNED** (0.60 vs 0.29): read a *measurement* with the correct geometric rule, don't regress it; a
scalar depth head throws away the structure clean-assign uses. (3) **The assignment RULE is the whole game, not the
sensor** — near-assign 0.16 vs clean-assign 0.60 on the *same* points; the gap is entirely the
road-below/background-behind contamination that ground-removal + nearest-cluster removes. (4) **Radar is redundant
here**: radar-only static-car detection is precision-starved (P 0.02, AP 0.09), and as a twin *fallback* a no-op (the
twin already covers every static target; radar filled only 8 boxes, moved AP by 0.00). Radar's value is movers /
smoke, **not** static-scene depth. Caveat: *static targets in a static scene* (the twin contains them); does **not**
transfer to movers (twin has a hole at a mover → the night-mover regime where camera+twin depth fails and live radar
range is the only anchor).

### Full CUDA gsplat build — prep + runbook (depth-to-detection retest, win_6545-6890)

> **Role & scope (what this twin is, in one paragraph).** The gsplat is a **pre-built, lidar-surveyed, per-scene
> depth map — not a model.** It lets the **camera run without a live lidar at inference**, for **static objects**, in
> **that one scene**: (1) lidar needed at **build** time, not inference — what's replaced is the live lidar *sensor at
> test*, not lidar in the pipeline; (2) replaces lidar's **depth/range role only** — the camera detector still does
> recognition, the twin just lifts each 2D box to a BEV range; (3) **static geometry only** — movers are
> persistence-filtered out (a hole), so moving objects still need a live range sensor (worked here because cars were
> *parked*); (4) **does not generalize** — a new scene needs a fresh lidar build; (5) since you need lidar to build it
> anyway, you also have the raw **point-map** (0.59–0.66 for free, robust), and the gsplat **beats the point-map only
> on *motion* scenes** (0.63 vs 0.34, photometry cleans odometry smear) — on static, just keep the points. The twin's
> unique value beyond the point-map is **photometric / novel-view / smoke-robustness**, not depth-for-detection per se.

Does a *full* CUDA gsplat (anisotropic, position-optimised, proper EWA rasteriser) lift the lite CPU blob-splat's
render-depth AP? The lite render gave 0.14–0.16 (≈ naive near-assign, 4× below the point-map ceiling); the open
question is whether a real gsplat on a **motion window** (parallax) + proper rasterisation closes that gap. Target
`win_6545-6890` (0508): ego circles parked cars, **346 posed frames** + **30 verified-GT frames** (6836–6865) — both
parallax (for gsplat) and GT (for the AP retest).

**No COLMAP** — lidar gives metric geometry + scale, pack `odometry.npz` gives poses. Pipeline (3 files):
`gs.py export` (local) → `gs_run.sh` (compute node) → `twin_detect.py --extdepth` (local).

1. **Export (local, done):** builds the gsplat bundle (posed images + lidar-init point cloud with per-point
   range/height feature channels) and self-verifies the coordinate pipeline:
   ```
   python gs.py export --pack ~/CMU/Research/mobile_data_local/multiview_v1/0508/win_6545-6890 \
                        --dataset data_verified --out ~/CMU/Research/mobile_data_local/gs_bundles/win_6545-6890
   ```
   VERIFY line printed `med|Δ| 0.38 m` (init-cloud range vs the frame's own raw lidar through the exported
   viewmat/K) → poses/frames/intrinsics correct. Bundle = 155 M (346 imgs + `cams.npz` + `meta.json`).

2. **Ship to the cluster** (login node is scp/submit ONLY — never compute there):
   ```
   scp -r ~/CMU/Research/mobile_data_local/gs_bundles/win_6545-6890 juntingd@login-gpu.ece.local.cmu.edu:~/gs_bundles/
   scp gs.py gs_run.sh juntingd@login-gpu.ece.local.cmu.edu:~/gs_run/
   ```

3. **Train on a COMPUTE node** (this cluster requests GPUs via interactive `srun --gres`, not sbatch
   partition/account). `gs_run.sh` builds its own venv + installs torch/gsplat + runs, all on the allocated GPU
   node. First set the torch CUDA tag (`cu121`→cluster's, via `module avail cuda`) in `gs_run.sh`:
   ```
   ssh juntingd@login-gpu.ece.local.cmu.edu
   sinfo -o "%G" | sort -u                       # find the GPU <type>, e.g. gpu:A100:4 -> A100
   srun --gres=gpu:A100:1 --cpus-per-task=8 --mem=48G --time=02:00:00 --pty bash
   # now ON the compute node:
   cd ~/gs_run && bash gs_run.sh ~/gs_bundles/win_6545-6890
   ```
   Writes `~/gs_bundles/win_6545-6890/rendered_depth.npz` (expected range+height maps at the 30 GT poses) + a
   held-in PSNR sanity line.

4. **Pull back + retest locally** (identical bracket, same 30 GT frames):
   ```
   scp juntingd@login-gpu...:~/gs_bundles/win_6545-6890/rendered_depth.npz ~/CMU/Research/mobile_data_local/gs_bundles/win_6545-6890/
   python twin_detect.py --dataset data_verified --windows 6836-6866 --gs 0 \
                         --extdepth ~/CMU/Research/mobile_data_local/gs_bundles/win_6545-6890/rendered_depth.npz
   ```

**References already measured on this window** (via a lidar-init raster stand-in, same 30 GT frames): mono floor
0.03 · reproj/init-cloud clean-assign ≈ **0.68** (= geometry ceiling, motion-window; the *raw* aggregate reproj-clean
is only 0.34 — odometry smear, so use the persistence cloud) · live single-frame lidar 0.68 · radar 0.11. **Success
test:** does full-gsplat CLEAN-assign beat the lite CPU 0.14 and approach the 0.68 ceiling? If it lands ≈0.14–0.2 like
the lite render, the "one blended depth per pixel" limit is architectural even for full gsplat; if it climbs toward
0.68, render quality *was* the lite limiter. Either way, an apples-to-apples answer on one window.

**RESULT (2026-12-12, 7 k iters, cov 100%):** the full gsplat climbs — it was render quality, not architecture.

| depth source (same 30 GT frames) | R | P | **BEV-AP** |
|---|---|---|---|
| monocular (floor) | – | – | 0.03 |
| **FULL gsplat render, soft (expected) depth** | 0.62 | 0.40 | **0.62** |
| FULL gsplat render, CLEAN-assign (depth+height) | 0.58 | 0.37 | 0.48 |
| reproj-lidar aggregate, near / clean | 0.53/0.52 | 0.34 | 0.44 / 0.34 |
| live single-frame lidar (CEILING*) | 0.68 | 0.59 | **0.68** |
| radar-only | 0.92 | 0.03 | 0.11 |

**This REVERSES the lite-GS conclusion.** The lite render's 0.14–0.16 (static windows) was limited by render quality
(half-res CPU blob-splat, no optimisation) and absent parallax — NOT the "one blended depth per pixel" architecture.
A proper CUDA gsplat on a motion window gives **expected-depth BEV-AP 0.62, near the live-lidar ceiling 0.68** (20×
mono), and beats the odometry-smeared reproj aggregate (0.34) because photometric optimisation cleans up the lidar
geometry. Two notes: (1) **soft/expected depth is the correct gsplat readout (0.62); the point-cloud CLEAN
post-processing HURTS it (0.48)** — the alpha-weighted expected depth is already front-surface-calibrated, so
re-clustering a blended render mis-assigns (on raw points clean helped; on a render, trust expected depth). (2)
CAVEAT: one motion window, not the same windows as the lite 0.14 — to lock the reversal, run the full gsplat on
static windows 14936/8800 (does it lift their 0.14?) and/or a second motion window. (Build coordinate-verified
med|Δ| 0.38 m; plumbing stand-in-tested; this is the real CUDA render.)

#### Follow-ups wired (floater suppression + controlled A/B)

The v1 render had **floater artifacts** (spurious semi-opaque Gaussians in free space) that poisoned near-object
depth — the near van read 8–27 m vs lidar 2.6 m (`eval_artifacts/gs_depth_examples.png`), stray far BEV dots, and
P 0.40. Two changes made, both ready to run:

- **(a) Floater suppression in `gs.py train`:** opacity-L1 (`--lambda_op 0.01`) + max-axis scale penalty
  (`--lambda_scale 0.01`) + periodic **pruning** of low-opacity / over-large Gaussians (fresh optimiser, no Adam
  surgery). Re-run the motion window to see if it lifts 0.62 toward the 0.68 ceiling and raises precision.
- **(b) Controlled A/B — full gsplat on the STATIC windows** (the lite got 0.14–0.16 there, same windows ⇒ a true
  apples-to-apples lite-vs-full). `gs.py export` now has a STATIC mode (`--windows`, identity poses from
  `camera_sync_pairs.csv`); bundles built: `static_14936` (11 M), `static_8800` (6.5 M). Train with
  **`--freeze_means`** (no parallax ⇒ depth-along-ray unobservable, keep lidar geometry; isolates render quality).

Three cluster runs (ship the updated `gs.py train` + the two static bundles first):
```
scp gs.py gs_run.sh juntingd@login-gpu...:~/gs_run/          # updated trainer
scp -r ~/CMU/Research/mobile_data_local/gs_bundles/static_14936 ~/CMU/Research/mobile_data_local/gs_bundles/static_8800 juntingd@login-gpu...:~/gs_bundles/
# then inside an srun GPU allocation:
bash gs_run.sh ~/gs_bundles/win_6545-6890                          # (a) motion, floater-suppressed re-run
bash gs_run.sh ~/gs_bundles/static_14936 --freeze_means           # (b) static A/B
bash gs_run.sh ~/gs_bundles/static_8800  --freeze_means
```
Pull the three `rendered_depth.npz` back, then retest each (static ones are directly vs the lite 0.14/0.16):
```
python twin_detect.py --dataset data_verified --windows 6836-6866  --gs 0 --extdepth .../win_6545-6890/rendered_depth.npz
python twin_detect.py --dataset data_verified --windows 14936-14966 --gs 0 --extdepth .../static_14936/rendered_depth.npz
python twin_detect.py --dataset data_verified --windows 8800-8829   --gs 0 --extdepth .../static_8800/rendered_depth.npz
```
**Reads:** motion ↑ after floater fix ⇒ v1 was undertrained, not architectural. Static full-gsplat ≈ lite 0.14 ⇒
PARALLAX was the deciding factor (full gsplat only pays with ego motion); static ≈ 0.6 ⇒ render QUALITY was the lite
limiter and even static scenes benefit. Either static outcome is a clean, publishable distinction.

**RESULTS (2026-12-13, all 3 runs valid):**

| depth source (camera-only, same GT frames) | **motion win_6545** | **static win_8800** | **static win_14936** |
|---|---|---|---|
| FULL gsplat render, soft | 0.63 | 0.38 | 0.00 |
| FULL gsplat render, **clean-assign** | **0.67** | **0.66** | **0.00** |
| reproj-lidar point-map, clean | 0.34 | 0.66 | 0.59 |
| live single-frame lidar (CEILING) | 0.68 | 0.66 | 0.66 |
| (prior) lite GS | – | 0.14–0.16 | 0.14–0.16 |

- **Floater fix worked** (motion): clean-assign 0.48 → **0.67 = live-lidar ceiling 0.68**; pruning floaters let the
  nearest-cluster readout recover the true front surface. Massively beats lite (0.14) — so the lite number WAS mostly
  render quality, not architecture.
- **Full gsplat reaches the ceiling in 2 of 3 windows** (motion 0.67, static-8800 0.66), **but static render is
  FRAGILE, not uniformly degenerate** (the earlier "parallax decides / static is degenerate" claim was premature,
  refuted by 8800). It fails only on **adversarial static geometry**: win_14936 → **0.00** because the cars sit
  against a steeply-rising hillside *immediately behind and above them* (`g32–46` vs `l10–20`,
  `eval_artifacts/gs_depth_14936.png`), so far Gaussians swamp the near car region. From a single viewpoint depth
  *ordering* is photometrically unconstrained (fitted opacities have no multiview signal), biting only when a near
  object shares a bearing with a close, similar-range background. On 8800 the tree-line is separated from the cars
  (open sky above) → cars keep their near surface → 0.66 (`eval_artifacts/gs_depth_8800.png`).
- **Verdict:** with floater-suppression + clean-assign, the GS render supplies **near-lidar depth-for-detection**;
  ego motion makes it *robust* (parallax disambiguates), static scenes *scene-dependent* (ceiling on open layouts,
  collapse on near-object-vs-close-background). The raw **point-map is the safe fallback everywhere** (0.59–0.66
  static) because it is measurement, not a photometric composite.

#### Hard z-buffer depth render (rescue the adversarial static case)

`gs.py train` now also renders a HARD Z-BUFFER depth: per pixel, the ground-plane range of the NEAREST Gaussian with
opacity > `--zbuf_opacity` (default 0.1), nearest-wins — immune to the far-Gaussian-swarm that beat the alpha-weighted
*expected* depth on win_14936. Output fields `range_z/height_z/cov_z` in `rendered_depth.npz`; `twin_detect.py
--extdepth` auto-reports **EXPECTED (alpha-mean)** vs **Z-BUFFER (nearest)**, soft + clean.

Re-run (ship updated trainer; gsenv cached so each is just the ~2–6 min train+render):
```
scp gs.py juntingd@login-gpu...:~/gs_run/
# inside an srun GPU allocation:
bash gs_run.sh ~/gs_bundles/static_14936 --freeze_means     # the failing case first
bash gs_run.sh ~/gs_bundles/win_6545-6890
bash gs_run.sh ~/gs_bundles/static_8800  --freeze_means
```
Pull the npz back, retest (now shows both readouts):
```
python twin_detect.py --dataset data_verified --windows 14936-14966 --gs 0 --extdepth .../static_14936/rendered_depth.npz
```
**Expected read:** if Z-BUFFER rescues 14936 (clean → ~0.6 vs EXPECTED 0.00), the static failure was the *compositing
rule*, not the reconstruction — and the fix generalizes. If Z-BUFFER also stays low, floater-suppression pruned the
car's near Gaussians (opacity too low to survive the threshold) — then the fix is less pruning on the near field.

**Z-BUFFER RESULTS (2026-12-13):**

| readout (clean-assign) | static 14936 (adversarial) | static 8800 (open) |
| readout (clean-assign) | motion 6545 | static 8800 | static 14936 |
|---|---|---|---|
| EXPECTED (alpha-mean) | 0.67 → **0.21** (unstable) | 0.63 (P 0.39) | 0.00 |
| **Z-BUFFER (nearest)** | **0.63 (P 0.65)** | **0.66 (P 0.87)** | **0.00** |
| live-lidar ceiling | 0.68 | 0.66 | 0.66 |

- **Z-buffer is the ROBUST + higher-precision readout.** The EXPECTED clean-assign swung **0.67 → 0.21** between two
  otherwise-identical motion runs (GPU nondeterminism → different near-floater residual, which the dense alpha-mean
  pseudo-cloud feeds to the nearest-cluster). The Z-BUFFER clean held at **0.63** (nearest-wins ignores the floater
  swarm) and on 8800 lifts precision **0.39 → 0.87**. (EXPECTED *soft* is stable at 0.63; only clean-assign on the
  dense alpha-mean is fragile.) → **Use z-buffer (nearest) + clean-assign** as the depth readout.
- **Z-buffer does NOT rescue 14936** — ruling out the "compositing rule" hypothesis. The single-view fit put the
  **opacity on the far hillside, not the near car** (z-buffer car-region cov ~1%), so there's no near-car Gaussian for
  nearest-wins to select. The no-parallax ambiguity lives in the **opacity assignment**; no readout trick recovers
  what the fit never represented — only parallax (motion) or the raw point-map (0.59, measurement).
- **Takeaway:** the GS render (z-buffer readout) gives near-lidar, high-precision, stable camera-only
  depth-for-detection when the reconstruction is sound (motion windows, open static layouts); it cannot fix a
  fundamentally wrong single-view reconstruction (near object vs close same-bearing background), where only ego motion
  or the raw point-map works.

### Smoke protocol — pre-smoke lidar map carries the camera through smoke (synthetic, verified static cars)

**Setup (`smoke.py bracket`):** real 10.15 smoke layers (`reconstruct_smoke`, cross-scene) degrade clean 05.08
verified static-car frames (camera haze + beam-exact lidar occlusion + near-field backscatter flood + radar blend);
the FRCNN detector runs on the SMOKE camera; depth from {pre-smoke lidar MAP · smoke-live-lidar · clean-live-lidar
ceiling · radar · mono}. 60 fr / 163 GT cars, smoke density 1.0 (whiteout), plume placed on a car. Static cars +
static ego = the regime where the map works; the "map" is the clean lidar POINT-MAP (robust), not the GS render.
(The real 10.15/10.24 smoke captures have MOVING targets + unmounted drives → can't test the static-map claim;
synthetic on verified static cars is the only path.)

**Gate — camera still detects in smoke?** 2D-AP clean 0.76 → smoke **0.74** (−0.02) ⇒ a DEPTH test, not a
2D-detection problem.

| depth source (smoke-camera detections) | R | P | **BEV-AP** |
|---|---|---|---|
| mono (floor) | – | – | 0.03 |
| smoke-LIVE-lidar (occluded + near-flooded) | 0.00 | 0.00 | **0.00** |
| radar (penetrates smoke) | 0.26 | 0.18 | 0.05 |
| **PRE-SMOKE lidar MAP** (the claim) | 0.67 | 0.51 | **0.63** |
| clean-live-lidar (CEILING, no smoke) | 0.70 | 0.65 | 0.66 |

**VALIDATED:** where live lidar collapses to **0.00**, the pre-smoke map + smoke-camera recovers **0.63** ≈ the
clean-lidar ceiling (0.66), 20× mono, with camera 2D detection intact (0.74). Mechanism: live lidar fails worse than
pure occlusion (35% cars lidar-dead) because the smoke **near-field backscatter flood** makes the nearest-cluster grab
the ~2–4 m smoke shell → everything mislocates near; the clean map has no shell → immune. Radar penetrates but is too
coarse to localize (0.05, P 0.18) — confirms "radar survives smoke," but the map supplies the precise range. Caveat:
synthetic smoke (real layers, cross-scene composite); static cars/ego; single density; see
`eval_artifacts/smoke_review.png`. **Per-detection BEV** (`eval_artifacts/smoke_bev_detections.png`,
`smoke.py bevfig`): map-placed detections (green) land on the GT cars; smoke-live-lidar (red ×) all clump at the
~2–4 m near-field smoke shell.

### Complementarity fusion — reliability-routed depth (clear vs smoke)

**Setup (`fusion.py route`):** camera detects (recognition survives both regimes); depth is ROUTED per detection to
the reliable sensor among {live-lidar, radar, pre-smoke MAP}. Reliability gate (no GT, condition-agnostic): trust live
lidar only if (a) its depth is plausible for the camera box size AND (b) it agrees with the clean pre-smoke MAP
(cross-sensor check — if live lidar disagrees hard, it's smoke-corrupted → route to map); else map, else radar. Day
05.08 static cars (14936+8800, 60 fr/163 GT), CLEAR vs synthetic SMOKE (real 10.15 layers, d1.0).

| depth source | CLEAR | SMOKE |
|---|---|---|
| live-lidar | **0.63** | **0.00** |
| radar (penetrates) | 0.11 | 0.05 |
| pre-smoke MAP | 0.60 | 0.63 |
| **ROUTED FUSION** | **0.63** | **0.63** |
| oracle route (upper bound) | 0.68 | 0.65 |

**No single LIVE sensor is robust across both** (lidar 0.63→0.00 in smoke; radar coarse everywhere), but the
**reliability-routed fusion holds 0.63 in both** — one policy, no condition knowledge. The **oracle route (0.68/0.65)
beats every single source in both conditions**, so per-detection source selection adds beyond robustness (small gate
headroom remains). Mechanism = a **cross-sensor reliability gate** (lidar↔map agreement flags smoke corruption),
operationalising the session's conclusion — radar/lidar/camera carry *complementary* info, so **fuse where each is
strong, don't translate** ([[radar-distillation-infolimit]]): lidar for live geometry when valid, pre-smoke map when
lidar is smoke-corrupted, radar as the penetrating fallback. Caveat: static cars (map robust alone here; fusion's
distinctive value is using LIVE lidar in clear → robust to map staleness / new objects the map misses); radar's role
(movers / map-holes) not exercised here.

**Correction — not a tri-sensor fusion.** Routing distribution: CLEAR L-lidar 77% / M-map 20% / R-radar 4%; SMOKE L 0%
/ M 91% / R 9%. The DEPTH is ~97% lidar in clear and ~91% in smoke, and **the map is memorized lidar** — so the smoke
robustness is **temporal lidar memory** (remembered lidar when live lidar is blinded), not cross-sensor fusion. Radar
is vestigial here (4–9%, coarse). The genuine complements are **camera×lidar** (camera = recognition, the non-lidar
part; lidar/memory = depth) and **live-lidar×its-own-memory** (temporal). Honest headline: *camera recognition +
lidar-with-pre-smoke-memory*. Radar is redundant **because the scene is static + fully pre-mapped**; its only
earn-spot is where the memory has a hole — **movers / new-unmapped objects in smoke** (the 9% slice) — which this
static test can't exercise. That (mover/unmapped-in-smoke, needs mover GT; drives unmounted) is the real test of
radar's complementary value.
