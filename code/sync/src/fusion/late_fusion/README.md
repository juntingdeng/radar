# Late Fusion, RL Selection, Temporal Memory, Belief Codec

Stages 4–7 of the pipeline (see `../../../README.md` for the overview). Everything runs on the per-capture outputs of sync + calibration + benchmark labeling.

### Document map (reorganised 2026-12-15)
This file holds only **current, cache-reproducible detection results** — CV on bench day/night + verified day/night,
tempcfar, the nuScenes AP-by-distance table, the camera-depth-limited / radar-coverage suite, head-recall diagnosis, and
label-quality. Everything else moved out:
- **[`docs/results_unsure.md`](docs/results_unsure.md)** — detection results whose **checkpoints are not on disk** (belief codec + reviewer responses — codec VAE/JSCC weights not saved). Not re-verifiable from cache.
- **[`docs/results_stale.md`](docs/results_stale.md)** — **superseded / corrected** numbers (operating-decode, pre-bugfix lidar, frame-confounded reads, tempcfar ad-hoc, mean-fold inflation).
- **[`docs/reconstruction.md`](docs/reconstruction.md)** — all **scene-reconstruction / GS-twin / gsplat / BEV-lift / smoke-map / complementarity** work (detection numbers those produced are summarised back here under "Reconstruction & depth-for-detection").

## Three frozen detectors (stage 4)

| detector | model | train | checkpoint |
|---|---|---|---|
| camera | frozen DETR-ResNet-50 + small trained heads (cls + gated range + extent); analytic bearing | `python camera_detector.py mixed` | `camera_detr.pt` (production) |
| lidar | voxel center-head (in_ch=4) | `python train_detectors.py lidar radar packextra` | `detectors_l2.pt` |
| radar | voxel center-head (in_ch=3) on CFAR-style points | (same command) | `detectors_l2.pt` |

- `packextra` = condition-balanced data-scale recipe (L2 train ×3 + pack day stride-20 + pack night
  stride-30); day-only scaling drowns night — balance is mandatory.
- Stage funnel per modality/condition: `python evaluate.py bev lidar day_clean 3`
  (signal → head-fires → proposal ceiling → operating recall; BEV viz to `eval_bev_viz/`).
- Pure-2D camera eval (two-world GT, forward bins, overlays): `python evaluate.py cam2d` → `eval2d_viz/`.

### Training-recipe comparison — full-benchmark clean 4-column (eval AP)

Car AP@2 m (center-distance), cam / lidar / radar / fusion. **AP is the VOC-style area under the full PR curve**
(`evaluate.py`: `Σ precision@TP / n_GT`), decoded at **`score_thr=0, topk=50`** (lidar/radar) and **camera
`EMIT=0.05`** so the sweep traces the *whole* curve, not an operating point. Four recipes, each scored on
**train** (in-sample), **auto-eval** (its own eval, auto GT), and **v-eval** (the fixed **120-frame verified**
eval, hand-verified GT — the one yardstick comparable across all columns).

| col | train set | auto-eval set | v-eval set |
|---|---|---|---|
| **1 Verified** | 210 verified, **manual** labels | — | 120 verified |
| **2 Auto@verified** | same 210 frames, **auto** labels | 120 eval (auto GT) | 120 verified |
| **3 Bench-mixed** | benchmark `train` day+night, **~3.6k** (stride-5) | benchmark `val` 2.7k (auto GT) | 120 verified |
| **4 Bench-day** | benchmark `train` 0508-day, **~1.3k** (stride-5) | benchmark `val` day 1.1k (auto GT) | 120 verified |

| modality | 1 Verified (tr / v-ev) | 2 Auto@verified (tr / a-ev / v-ev) | 3 Bench-mixed (tr / a-ev / v-ev) | 4 Bench-day (tr / a-ev / v-ev) |
|---|---|---|---|---|
| camera | 0.65 / 0.34 | 0.51 / 0.35 / 0.29 | 0.24 / 0.32 / **0.43** | 0.42 / 0.50 / 0.38 |
| lidar  | 0.51 / 0.11 | 0.34 / 0.15 / 0.14 | 0.29 / 0.30 / **0.24** | 0.51 / 0.47 / 0.21 |
| radar  | 0.78 / 0.28 | 0.68 / 0.27 / 0.14 | 0.13 / 0.14 / 0.17 | 0.39 / 0.38 / **0.33** |
| fusion | 0.76 / **0.38** | 0.76 / 0.46 / 0.36 | 0.32 / 0.31 / 0.37 | 0.51 / 0.48 / 0.30 |

*(Proper full-decode AP — re-measured 2026-11-27. The v-ev column fully decodes all three modalities
(lidar/radar `thr0/top50`, camera `EMIT=0.05`); the tr/a-ev cells fully decode lidar/radar with the camera
still at operating `EMIT=0.5` — fully decoding the camera there shifts its cells ~+0.03 cam / −0.04 fusion, no
re-ordering. Swapping the old operating decode (`thr0.3/top20`, `EMIT 0.5`) for this proper decode moves **every
cell by ≤0.06** — lidar +0.02–0.07, radar +0.01–0.02, camera 0–0.03, fusion −0.04 to +0.02 — changing **no ranking
or conclusion**. Why so small: these **one-hot center-heads** emit a sparse, high-confidence set, so the discarded
low-score tail held almost no TPs. Contrast the Gaussian-splat ablation below, where the head fires densely and the
same truncation mattered a lot — why its operating/full-decode APs diverge and this table's don't.)*

**Provenance / reproduce — every number below is traceable.** All detection numbers in this doc (this 4-column
table, the AP-by-distance tables, the radar-input and label-quality tables) are read back from cached
`eval_artifacts/results/*.json` (written by `evaluate.py l2`). `python aggregate_results.py` reconstructs each
table *from those JSONs*, prints the backing JSON + the exact `evaluate.py l2 … --proposals <pkl>` command for
every cell, and **fails if any printed number drifts from its JSON** (so there are no untraced numbers). The
label-quality table is col1 ∥ col2 re-tabulated — it reads the *same* canonical JSONs. Night rows are the mean
over the six `*_fold{0..5}.json`. End-to-end regeneration of a JSON: `precompute_proposals.py --dataset <ds>
--detectors <ckpt> --camera <ckpt> --out proposals_<X>.pkl --backend detr` → `evaluate.py l2 0 --proposals
proposals_<X>.pkl [--eval-split train]`.

**On the `Reproduce:` script names below.** Many per-experiment `*.py` names cited in the sections that follow
(e.g. `cv_night.py`, `cam_gate_cv.py`, `radar_cls_cv.py`, `frcnn_eval.py`, `breakdown_bev.py`, `temporal_bg_cv.py`) were
**one-off analysis/plot scripts**, several run from the **cluster job-scratch dir** — they are **not committed** to the
repo (their *results* are what's tabulated here). The committed, runnable pipeline is `train_detectors.py` /
`precompute_proposals.py` / `evaluate.py` + the subcommand modules (`radar.py`, `fusion.py`, `bev.py`, `gs.py`,
`smoke.py`) + `aggregate_results.py`; where a one-off was later merged into a committed module it is cited that way
(e.g. `fusion.py control`, `radar.py rescorer`, `radar.py temporal`).

**Overfit (train→eval):** verified columns **memorize** — train ≫ eval (col1 radar 0.78→0.28, fusion 0.76→0.38)
on 210 frames; benchmark columns barely overfit — train ≈ auto-eval (col4 cam/lid/rad/fus 0.42/0.51/0.39/0.51 ≈
0.50/0.47/0.38/0.48), *why* scale generalizes. Col3's train looks low (cam 0.24) only because it includes hard
**night** frames (camera near-blind), dragging day+night in-sample below its day-only v-eval. [bench train = matched
cam+lidar+radar subset of the training frames (593 day / 278 mixed), fusion head fit in-sample.]

**Radar is in the radar frame (unaligned) — applies to every radar number in this doc.** `data_l2.radar_points`
does **not** apply the `radar_to_lidar` extrinsic (`radar_to_lidar_auto` = −4.4° on both 0508/0511, ≈1 m shift at
20 m), so radar proposals are in the radar frame but matched against lidar-frame GT. Detectors train and eval on
this consistently, so partially learn the offset within their receptive field. Aligning to the lidar frame (night
6-fold CV): **voxel** radar ≈ unchanged (0.08 vs 0.11), but the dense **2D-BEV** radar head improves **+0.03**
(0.07→0.10). So the reported radar AP is the **radar-frame baseline**, not the aligned ceiling. (Alignment is
wired into `data_verified_night` via `radar_points(..., R=...)`; the day / benchmark paths still omit it.)

### AP-by-distance (nuScenes-style) + TP decomposition — where the mAP is lost

The AP above is at a single 2 m center radius. The **standard nuScenes mAP** averages over **{0.5, 1, 2, 4} m** (car-equiv; person at half), and NDS adds a TP-error decomposition. The per-threshold curve + **ATE** (TP centre error, m) / **ASE** (1 − centre-aligned IoU) shows *where* the AP lives. (`mAOE`/`mAVE` are **not computable** here — GT boxes are axis-aligned with no heading, and there's no velocity GT; the same GT gap that blocks tracking metrics.) **Caveat:** "lidar" here is the voxel **detector** (head-recall-limited), *not* lidar-as-depth (0.59–0.68 ceiling). Run: `python evaluate.py l2 0 --proposals <pkl>` (new `AP by distance threshold` + existing `ATE`/`ASE` columns).

**Protocols differ by row — compare WITHIN a row, not across.** Day/verified are **single benchmark splits** (the 4-col
`bench-day` a-ev / v-ev decomposed by threshold — no day 6-fold exists); night is **6-fold window-CV**. And **mAP (4-threshold
mean) sits well below the familiar AP@2m**: the `@2m` column *reproduces* the old single-threshold numbers (day a-ev cam **0.50**,
v-ev **0.38**; night cam **0.12**) — "the cam ~0.5" is **AP@2m on DAY**, not the multi-threshold mAP and not night (near-blind in the dark). The separate verified-day 6-fold CV cam ~0.5 is also *mean-fold-inflated* (0.59 mean → 0.51 pooled → 0.40 canonical).

| policy | @0.5m | @1m | @2m | @4m | **mAP** | ATE | ASE |
|---|---|---|---|---|---|---|---|
| **DAY — bench val, SINGLE split** (3574 GT; = 4-col bench-day *a-ev*) | | | | | | | |
| camera | 0.04 | 0.32 | 0.50 | **0.59** | 0.36 | 0.74 | 0.26 |
| lidar-det | 0.14 | 0.25 | 0.43 | 0.55 | 0.35 | 0.63 | 0.26 |
| radar | 0.15 | 0.23 | 0.36 | 0.48 | 0.31 | 0.79 | 0.32 |
| fusion | 0.09 | 0.34 | 0.51 | **0.60** | **0.38** | 0.69 | 0.24 |
| **VERIFIED-DAY — SINGLE split** (120 verified; = 4-col bench-day *v-ev*) | | | | | | | |
| camera | 0.01 | 0.17 | 0.38 | 0.40 | 0.24 | — | — |
| lidar-det | 0.01 | 0.04 | 0.21 | 0.32 | 0.14 | — | — |
| radar | 0.03 | 0.06 | 0.33 | 0.47 | 0.22 | — | — |
| fusion | 0.00 | 0.06 | 0.30 | 0.41 | 0.19 | — | — |
| **NIGHT — 6-fold window-CV** (tempcfar) | | | | | | | |
| camera | 0.01 | 0.05 | 0.12 | 0.25 | 0.11 | 1.11 | 0.29 |
| lidar-det | 0.08 | 0.25 | 0.36 | 0.40 | 0.27 | 0.70 | 0.33 |
| radar | 0.01 | 0.03 | 0.16 | 0.33 | 0.13 | 1.18 | 0.33 |
| fusion | 0.09 | 0.29 | 0.47 | **0.51** | **0.34** | 0.75 | 0.29 |

- **The mAP deficit is almost entirely in the tight-depth bins.** At **@0.5 m** *everyone* is ≤ 0.15 (nobody has precise depth, incl. the lidar detector); by **@4 m** cam/fusion reach **0.25–0.60**. "We failed mAP" = we fail @0.5–1 m; at operational tolerance cam+radar is competitive — on **day, fusion mAP 0.38 ≥ lidar 0.35 and cam/fusion beat lidar @4 m** (0.59/0.60 vs 0.55).
- **ATE is the one TP metric that captures the gap:** cam/radar **0.74–1.18 m** vs lidar **0.63–0.70 m** — lidar depth ~0.1–0.5 m tighter, not catastrophic; the real cost is strict-bin *recall*, not matched-box error. **ASE ≈ 0.25–0.33 for all** — extent/scale identical across modalities; the deficit is one-dimensional (longitudinal translation).
- **Day↔night is the robustness axis in mAP form:** cam 0.36→0.11, lidar 0.35→**0.27** (owns the dark), **fusion stable 0.38→0.34** — fusion wins in *both* regimes.

**Radar-input representation, by threshold** (night 6-fold mean) — which radar lifts the *operational* bins:

| | radar-only @2m / @4m / mAP | fusion @2m / @4m / mAP |
|---|---|---|
| plain | 0.13 / 0.26 / 0.11 | 0.40 / 0.43 / 0.28 |
| bev | 0.10 / 0.23 / 0.09 | 0.43 / 0.46 / 0.31 |
| bevtop10 | 0.11 / 0.26 / 0.10 | 0.42 / 0.46 / 0.29 |
| **tempcfar** | **0.16 / 0.33 / 0.13** | **0.47 / 0.51 / 0.34** |

- **Temporal-CFAR is best in both rows**, and the lift is **entirely in @2–4 m** (the @0.5–1 m bins stay flat — radar never buys precise depth). tempcfar vs plain: fusion **@4 m +0.08**, **@2 m +0.07**; **ATE flat** (~0.75 m) — a *reliability/recall* gain at operational tolerance, not a depth fix.
- **The fusion lift (+0.06 mAP) exceeds the standalone lift (+0.02)** — cleaner radar's value is as **fusion evidence**, the "fuse, don't translate" result in standard mAP.

**Col3 (bench-mixed) by condition** — each cell `tr / a-ev / v-ev` (same format as the 4×4 above). *(Still at the
original operating decode, not re-measured; its shift under the proper decode is the same ≤0.07 seen above,
immaterial.)* The only benchmark train/val conditions are **day (0508)** and **night (0511)**, both clear (glare/smoke are test-only — no pack sensor data):

| modality | day (tr / a-ev / v-ev) | night (tr / a-ev / v-ev‡) |
|---|---|---|
| camera | 0.39 / 0.51 / 0.43 | 0.07 / 0.08 / **0.12 ±0.07** |
| lidar  | 0.43 / 0.38 / 0.18 | 0.10 / 0.14 / **0.36 ±0.20** |
| radar  | 0.27 / 0.26 / 0.16 | 0.03 / 0.04 / **0.13 ±0.07** |
| fusion | 0.50 / 0.58 / 0.38 | 0.13 / 0.12 / **0.40 ±0.09** |

**‡ The night v-ev column is a *different* model from its own tr/a-ev cells.** The day column and the night
`tr`/`a-ev` cells are all the one **bench-mixed** model decomposed by condition (eval cam/lidar/radar, fusion
re-fit in-sample per subset); at night it's near-blind (a-ev 0.08–0.14). The night **v-ev** is instead a
**night-specialised verified model**: trained on the 203-frame verified-night train split, scored on the eval
verified-night frames (GT clipped to the 32 m grid), **6-fold window-CV** over all 330 frames (mean ±std;
`data_verified_night`, proper full decode). It asks a *separate* question — not "how does the bench-mixed model
do at night" but "**does a verified, night-trained model work at night**" — and it does: fusion **0.40 ≈ day's
0.38**, lidar **0.36 > day's 0.18**. So night's apparent near-blindness is mostly the **auto labels + the
non-night-specialised model, not a sensor ceiling** — verified labels plus a domain-matched model recover night to
day-fusion parity. (Radar is **aligned** to the lidar/GT frame — the exact `radar_to_lidar_auto` −4.43° + t warp
the editor used; alignment lifts radar-voxel 0.10→**0.13**, cam/lidar/fusion unchanged. The single best split reads
higher — fus 0.59 — but its eval windows are the two highest-fusion folds, a lucky draw; the CV mean is honest.
Radar stays weakest, 0.13, as everywhere.)

**⚠ Day vs night — same metric, different sequence (do not cross-compare).** Every camera number in this night
subsection (**v-ev ≈ 0.12**) is on the **NIGHT 0511** verified set, the night counterpart of the 4-column table's
**DAY 0508** camera **v-ev 0.34** (§ Training-recipe comparison) — *identical* `evaluate.py` BEV centre-distance
≤ 2 m metric (reproduced to the digit, 0.343, from that table's own day proposals). The ~3× gap is **daylight vs
dark**, not a regression: at night DETR recognition weakens *and* depth error grows 2.5 → 3.4 m (past the 2 m bar),
collapsing BEV 0.34 → 0.12. Honest same-sequence camera baselines are **day 0.34 / night 0.12**; never read day 0.34 against the night fusion numbers.

**Night-verified detector CV — all models (aligned radar, leakage-clean, 6-fold leave-one-window-out):** every
fold deletes all checkpoints and retrains fresh; radar is the editor-aligned BEV in both radar paths; radar-bev is
scored through the *same* `evaluate.py` matching as voxel (`precompute_proposals.py` `LF_RADAR_BEV` backend).

| model | detector input | AP train (in-sample) | AP v-ev (eval) | + camera-gate (lat+depth) |
|---|---|---|---|---|
| camera | DETR crop + mono range | 0.35 ±0.04 | 0.12 ±0.07 | — |
| lidar  | voxel (points) | 0.81 ±0.05 | **0.36 ±0.20** | — |
| radar — CFAR | voxel (per-range excess pts) | 0.30 ±0.03 | **0.13 ±0.07** | 0.12 |
| radar — BEV | RadarBEVNet (dense raster) | 0.22 ±0.03 | 0.10 ±0.06 | 0.13 |
| radar — top-10% area | voxel (top-10% BEV-power pts) | 0.24 ±0.04 | 0.11 ±0.04 | 0.10 |
| fusion | learned head (17-d) | 0.83 ±0.03 | **0.40 ±0.09** | — |

- **Large train→eval gap = data-starved, not capacity-bound** (fusion 0.83→0.40, lidar 0.81→0.36, radar-CFAR 0.30→0.13):
  every model memorises its ~203–275-frame fold-train split; the ceiling is train-set *size*, not architecture. (train standalone per-class BEV match == `evaluate.py`; fusion train via `evaluate.py --eval-split train`.)
- **CFAR is the best radar representation** (0.13 > top-10% 0.11 > BEV 0.10): per-range excess beats raw top-area
  (which piles points on the bright near arcs + misses far cars — `radar_bevtop_areas.png`) and the dense raster.
- **CFAR** also beats top-10%/BEV once the camera gate is applied (see the gate table below).
- Reproduce: `CV_TAG=… LF_RADAR_PTS={cfar,bevtopN} python cv_night.py` (scripts in the job scratch dir); per-fold
  camera-gate via `cam_gate_cv.py`. radar point sources: `data_l2.radar_points` (CFAR) / `radar_points_bevtop` (top-N%).

**Camera is depth-limited, not recognition-limited.** The camera AP above is **3D/BEV** — `evaluate.py` matches the
camera's **depth-lifted `bev_box`** centre within 2 m, charging the camera for its depth error. On the *same*
eval detections (127 frames, 134 GT), matching in **2D image IoU** vs **BEV** gives:

| camera match space | precision | recall | AP |
|---|---|---|---|
| 2D image (IoU ≥ 0.5) | 0.24 | 0.60 | **0.40** |
| BEV (depth-lifted centre ≤ 2 m) | 0.19 | 0.47 | **0.15** |

The 2.7× drop is the **depth-lift penalty**: of 80 cars recognised in the image, only 63 land within 2 m in BEV.
Error decomposition on recognised cars — forward |Δfwd| **1.92 m** median (8.6 m p90) vs lateral |Δlat| **0.48 m**;
**bearing error 1.06°** (near-perfect). So the camera's **bearing is reliable, its depth is not** — the weak 0.12 is depth-localisation, not a recognition failure.

**Camera-gate on radar — the depth-free bearing gate is the one that helps.** Each gate keeps a radar box iff some
camera det agrees on the chosen axis; THR measured per-fold on train co-detections (radar-voxel CFAR, 6-fold CV):

| gate | compares | AP | precision | recall |
|---|---|---|---|---|
| radar (ungated) | — | 0.13 ±0.07 | 0.07 | **0.55** |
| lateral-BEV | camera depth-lifted `lc` (depth-contaminated) | 0.15 ±0.09 | 0.19 | 0.32 |
| depth | camera forward `fc` | 0.07 ±0.05 | 0.12 | 0.21 |
| euclid (lat+depth) | camera BEV centre | 0.12 ±0.07 | **0.39** | 0.18 |
| **2D-image-lateral** | **camera image bearing at radar range** (depth-free) | **0.16 ±0.10** | 0.20 | 0.31 |

- The gate is a **precision fix**: ungated radar is recall 0.55 / precision 0.07 (clutter). Every gate trades recall for precision.
- **2D-image-lateral wins** — the only gate that beats ungated radar on AP (0.16 vs 0.13). It uses `|radar_lat − r_radar·sin(az_cam)|`
  with `az_cam = atan2(lc, fc)` (bearing survives the depth-lift), discarding camera depth entirely.
- The **BEV-coordinate gates ride on the camera's bad depth**: lateral-BEV is partially contaminated (`lc = r·sin(az)` leaks `Δr·sin(az)`);
  euclid over-prunes (precision 0.39 but recall 0.18); depth-only is worst. The single-fold BEV-radar gate spike (0.10→0.30) did **not** survive CV.
- Reproduce: `cam_gate_bearing_cv.py` (all gates + P/R, post-hoc from the voxel pkls); `verify_cam_2d_vs_bev.py` (2D vs BEV); `camera_predictions_4perwin.png` (image preview).

**Radar-only object/clutter classifier — can the radar BEV tell a real object from clutter, no camera?** The radar
precision problem (strong clusters it can't classify) as a learnable task: aligned CFAR points →
**DBSCAN** clusters (~22/frame, only **2% are real objects**) → per cluster a **16×16 BEV patch + 6 shape features**
(size, power, range, spread) → small CNN → P(object). Label = cluster ≤2 m from a GT car. No camera, no trained detector.

- **It works, modestly: 6-fold window-CV AP = 0.40 ±0.20 (~16× the 2% prior).** Real radar-only object/clutter signal —
  a car is a compact bright blob, clutter is extended sidelobe/ring arcs — far above the best single-feature baseline (0.15).
- **Ablation (which branch carries it):** patch-CNN **0.44** > shape-MLP **0.21**; BOTH **0.54** — the *learned 2-D patch* is the
  backbone, hand shape-stats (global extent of big arcs, truncated by the patch window) a complement. (single-split numbers.)
- **Capacity-saturated at 3 K params — enlarging only overfits.** Under CV, eval-AP is flat across 23× params (small 0.41 →
  xlarge 0.40) while train-AP climbs 0.46→0.72 (gap 0.05→0.32). Ceiling is **data (~150 object clusters), not model size.**
- **METHOD WARNING — single-window splits on this set are unreliable.** The single train/eval split read **AP 0.65**,
  but that was **easy-window luck**: every *no-learning* single-feature ranker scores ~**2× higher on the eval windows
  than on train**, per-window CV AP ranges **0.10 (hardest) → 0.77 (easiest)**, and test-AP came out 20% *above* train-AP
  — the easy split, not a learned gain. **Always 6-fold window-CV here; a single split inflates by ~0.25.**
- Reproduce: `radar_cluster_classifier.py`, `radar_cls_ablation.py` (branch ablation), `radar_cls_cv.py` / `radar_cls_cv_sizes.py`
  (window-CV + size sweep, **set `device="mps"`** — CPU is ~10× slower), `debug_cluster_ap.py` (single-feature baselines).

**Independent-detector validation — the verified labels are NOT label↔detector circular.** The editor seeded
boxes with **yolov8n** (3.2M), so our DETR detector evaluated on those labels is potentially circular. Test: run
**three architecture families** zero-shot (COCO, uninvolved in labelling), scored 2D (IoU≥0.5, conf 0.001) vs the
verified GT over **ALL verified camera frames** (day 0508 = 330 fr / 632 2D-GT; night 0511) — the *full* set, **not**
the eval 120 of the backbone-swap table below:

| detector | family | size | day recall / AP | night recall / AP |
|---|---|---|---|---|
| yolov8x | YOLO · 1-stage anchor-free | 68.2M | 0.91 / **0.83** | 0.94 / **0.63** |
| Faster R-CNN v2 | **two-stage R-CNN** | 43.7M | 0.92 / 0.73 | **0.96** / 0.58 |
| detr-r101 | transformer · query | 60.5M | 0.91 / 0.77 | 0.88 / 0.36 |
| detr-r50 | transformer · query | 41.5M | 0.91 / 0.75 | 0.83 / 0.37 |

- **⚠ Reconciles with the backbone-swap native 2D-AP (below), which looks lower — it's the FRAME SET, not a
  contradiction.** This table = **all 330 day frames**; the backbone-swap native column = the **eval 120 only**, a
  harder subset. The *same* FRCNN cache gives **0.74 (all 330) vs 0.55 (eval 120)** — both correct (eval windows are
  harder for 2D; night same, smaller gap: FRCNN 0.58 all vs 0.50 eval). Match the frame set first when comparing.
- **All three families find the verified objects** (day 0.91–0.92, night 0.83–0.96). **Faster R-CNN** — architecturally
  unrelated to the yolov8n labeller — gets the **highest night recall (0.96)**; a YOLO artifact wouldn't be confirmed
  this strongly by a two-stage R-CNN. Labels are robustly detectable, not family-circular.
- **"Our DETR" is a 41.6M pretrained model** (frozen `detr-resnet-50` 41.5M + 38.7K trained heads), *not* small. Its
  earlier 0.60 night recall was mostly the `CAND_THR=0.25` filter — at conf 0.001 it recalls 0.80 (day 0.91, = the
  others). The head is calibrated only at its 0.25/0.05 operating point (night 2D AP 0.40 ≈ zero-shot DETR 0.37);
  forced to the 0.001 tail it mis-ranks (AP 0.12).
- **The camera's night weakness is a DETR-query architecture limit, not labels / model-size / train-set.** Night recall
  splits by proposal mechanism: dense detectors (yolov8x 0.94, Faster R-CNN 0.96) beat **query-based DETR** (0.83–0.88,
  100-query ceiling) — confirmed by *two* non-YOLO dense families; scaling DETR r50→r101 (41→60 M) barely moves it.
- Reproduce: `yolo_independent_eval.py` (yolov8x), `zero_shot_detr_eval.py` (detr r50/r101), `frcnn_eval.py` (Faster R-CNN), `detr_lowconf_eval.py` (our DETR at low conf).

**Backbone swap — is the camera's BEV ceiling the 2D front-end or the depth-lift?** Replace the frozen DETR
proposal/feature source with a different frozen COCO backbone, keep **the same `DetrHeads`** (cls + range/extent/gate),
train the head fresh with the identical recipe, then evaluate — run on **both verified-DAY (0508, 120 fr, 2D-GT 207 / BEV-GT 313) and verified-NIGHT (0511, 127 fr, 2D-GT 134)**. Each cell is **day · night** (night column from `backbone_night.py`, same recipe). **Note:** the `native 2D-AP` here is on the **eval 120** (to match the `+head` eval columns) — a *harder* subset than the full set, so it reads lower than the all-frames native in the independent-families table above (FRCNN 0.55 eval vs 0.74 all-330; same cache, frame-set difference, not a discrepancy):

| backbone (frozen) | native 2D-AP (day · night) | + head 2D-AP, tr→eval (day · night) | + head BEV-AP, tr→eval (day · night) |
|---|---|---|---|
| yolov8x (68 M) | 0.73 · 0.58 | 0.73→0.32 ✗ · — | 0.58→0.15 ✗ · — |
| Faster R-CNN v2 (44 M, ROI feats) | 0.55 · 0.50 | 0.65→0.48 · 0.55→0.46 | 0.61→**0.35** · 0.27→**0.08** |
| DETR-r50 (41 M, query embeds) | 0.52 · 0.27 | 0.89→0.59 · 0.47→0.39 | 0.70→**0.41** · 0.31→**0.07** |

- **Day→night: 2D recognition degrades modestly, BEV collapses.** Native 2D: yolov8x 0.73→0.58, FRCNN 0.55→0.50 hold up;
  **DETR-r50 collapses 0.52→0.27** (the DETR-query architecture is the weak night front-end — dense yolo/FRCNN keep ~0.5–0.6).
  But **+head BEV craters day 0.35/0.41 → night 0.08/0.07** regardless of backbone — the night depth error (~3.4 m, past the
  2 m bar) is the whole story, as in the night-v table (camera BEV v-ev 0.12 ±0.07; these single-split fresh-head numbers
  sit at its low end). **2D holds, BEV collapses → confirms depth, not recognition, is the night camera failure.**
- Both tables use the camera's **own mono/D435 depth** for the BEV lift — the mechanism the RGB-only principle disables
  (depth from lidar instead → night BEV 0.57, above).

*(train→eval, one seed, shows every backbone **overfits hard** — DETR memorises best, 2D 0.89 train; BEV train 0.58–0.70 → eval 0.15–0.41. Data-starved, same signature as the depth-loss plot. Eval BEV is seed-noisy ±0.05 (FRCNN 0.35–0.37, DETR 0.38–0.41 across seeds), so **FRCNN≈DETR is a wash** — the backbone-agnostic BEV conclusion holds.)*

- **BEV is a wash across backbones (0.37 vs 0.38) → the ceiling is the depth-lift, not the 2D proposer.** A stronger
  2D detector doesn't buy BEV accuracy; once the box is right in the image, the error is all in range (cf. 2D-AP 0.40 → BEV 0.13).
- **The cls head *improves* DETR's 2D ranking** (native 0.52 → +head 0.56) but **not Faster R-CNN's** (0.55 → 0.48):
  DETR's query embeddings are a better per-object signal for the head than Faster R-CNN's ROI features.
- **yolov8x can't be lifted through the head (✗)** — a dense anchor-free detector with **no per-object classification
  embedding**; ROI-aligning its neck maps (even P3+P4+P5, balanced conf-0.001 pool) gives the cls head an unrankable
  feature (2D collapses to 0.10–0.31 vs its 0.73 native). An architectural limit, not tuning — so BEV not cleanly measurable.
- **Setup matters, not just the backbone:** Faster R-CNN at `box_score_thresh=0.001` floods a 49%-positive duplicate pool
  and breaks the head (2D-AP 0.09); at a clean `0.25` pool it recovers to 0.48 / 0.37. Always match the candidate threshold.
- Reproduce: `frcnn_head_day.py`, `detr_head_fresh_day.py`, `yolo_head_day.py`, `native_2d_heldout.py` (job scratch dir).

**BEV error is DEPTH, not lateral — axis decomposition (the definitive statement of the camera's depth-limited BEV).**
BEV TP = **Euclidean centre distance √(Δfwd²+Δlat²) ≤ 2 m**, greedy by score, centres only (`BX.center_dist_matrix`, *not*
IoU — IoU is too sensitive to the ~1.3 m extrinsic error; box extent only feeds ASE). So lateral and depth are weighted
**equally** — but the camera's error is almost all depth. Re-scoring BEV under each single axis (eval, FRCNN+head):

| regime · config | LATERAL R/P/AP | DEPTH R/P/AP | EUCLIDEAN R/P/AP | med \|Δlat\| · \|Δfwd\| |
|---|---|---|---|---|
| DAY · camera-only | 0.84/0.23/**0.61** | 0.78/0.21/0.52 | 0.61/0.16/**0.37** | 0.40 · 2.49 m |
| DAY · camera+radar | 0.84/0.23/0.61 | 0.76/0.20/0.52 | 0.62/0.17/0.37 | 0.38 · **2.05 m** |
| NIGHT · camera-only | 0.77/0.21/**0.47** | 0.55/0.15/0.14 | 0.33/0.09/**0.09** | 0.41 · 3.42 m |
| NIGHT · camera+radar | 0.73/0.20/0.42 | 0.50/0.14/0.16 | 0.29/0.08/0.10 | 0.42 · 3.60 m |

- **Lateral-axis AP ≫ Euclidean AP** (day 0.61→0.37, night 0.47→**0.09**, a 5× collapse): if BEV scored only the camera's
  *reliable* axis (bearing), AP would be 0.47–0.61 — the symmetric Euclidean metric drops it to 0.09–0.37 **purely on depth**.
- **The error is 6–9× worse in depth**: median \|Δlat\| **0.4 m** (far inside the 2 m radius) vs \|Δfwd\| **2.0–3.6 m** (over it).
  Depth-axis AP tracks it: day 0.52 (err 2.5 m, near bar) vs night 0.14 (err 3.4 m, far past).
- **Camera = strong angular detector (lateral AP 0.47–0.61) crippled to 0.09–0.37 by a 2–3.5 m depth error.** Depth —
  not detection, not bearing, not labels — is the entire BEV gap.

**Is depth the bottleneck for the WHOLE BEV, or only the camera?** The same axis decomposition across all three modalities
(night-verified eval, `breakdown_all_modalities.py`; radar/lidar from freshly-trained voxel detectors; the camera row is
raw-mono placement so its *absolute* AP is below the head table above — read the **axis balance within each row**, not the absolute):

| modality | euclid-AP | lateral-AP | forward-AP | med \|Δlat\| · \|Δfwd\| | bottleneck |
|---|---|---|---|---|---|
| camera (own mono) | 0.03 | **0.23** | 0.05 | 0.3 · 0.8 m | **DEPTH** |
| radar (voxel) | 0.10 | 0.28 | 0.23 | 0.6 · 0.6 m | **balanced** |
| lidar (voxel) | 0.27 | 0.29 | 0.33 | 0.2 · 0.6 m | **neither (recall)** |

- **Depth is the bottleneck for the CAMERA only — NOT universal.** Camera: forward-AP 0.05 ≈ euclid 0.03 ≪ lateral
  0.23 (depth fails; fixing lateral buys nothing). **Radar: balanced** — lateral-AP 0.28 ≈ forward-AP 0.23, med \|Δlat\| =
  \|Δfwd\| = 0.6 m, *both* axes well above euclid 0.10, so neither axis is the limit (radar's wall is **coverage +
  precision**, not an axis — localizes depth *and* lateral to ~0.6 m where it fires). **Lidar: accurate on both** (0.2 /
  0.6 m, all three APs ~0.27–0.33) — limited by **recall** (the one-hot head-target ceiling), not localization.
- So each sensor has a *different* BEV bottleneck — **camera → depth, radar → coverage/precision, lidar → recall** — exactly
  why the RGB-only principle below works: the camera has the system's *only* bad depth, while radar/lidar localize
  depth to ~0.6 m.

> **PRINCIPLE (adopted): the camera provides RGB only — 2D recognition + bearing — and DEPTH comes from lidar + radar,
> never the camera's own mono/D435 estimate.** Measured night-verified eval (`camera_rgb_depth_from_geom.py`,
> camera FRCNN dets, depth borrowed from the trained lidar/radar VoxelDetector box nearest in bearing):
>
> | depth source | 2D-AP | BEV-AP | depth-coverage |
> |---|---|---|---|
> | own mono (disabled) | 0.50 | **0.03** | 100% |
> | radar detector | 0.50 | 0.15 | 78% |
> | **lidar detector** | 0.50 | **0.57** | 56% |
> | lidar + radar | 0.50 | 0.49 | 85% |
>
> The camera's real standalone number is **2D-AP 0.50** (recognition + bearing, depth-independent). Its **own mono depth
> is useless (BEV 0.03)** — even the trained-head gated D435+mono only reached 0.12. Delegating depth to **lidar gives
> BEV 0.57**, a 19× jump and *above* the lidar detector alone (0.36) because the camera's recognition confirms the lidar
> boxes and strips their false positives; **lidar+radar 0.49 @ 85 % coverage** (radar fills the bearings lidar's detector
> missed, 56 %→85 %). So the camera is NOT a weak 3D detector (the old "BEV 0.12/0.34" framing) — it's a strong 2D
> detector whose depth is a *fusion* product. Report camera as 2D-AP; BEV belongs to lidar/radar. See [[camera-rgb-only-depth-delegated]].

- **Camera+radar fusion** (FRCNN ROI 1024 ⊕ radar BEV profile 64 sampled along the bearing, no trained radar model) tightens
  depth a little (day median \|Δfwd\| 2.49→**2.05 m**, eval depth err −0.3–0.4 m) but **stays sub-threshold** — the 2–3.5 m
  error must drop below 2 m to convert, and doesn't. The D435 active-IR depth is itself unreliable at 10–30 m (raw err 3.7–4.9 m,
  out of range), so no accurate depth source; the head overfits (train depth-loss <1 m, test ~4 m). Radar is a complement, not a fix.

![Profile fusion mechanism](eval_artifacts/profile_fusion_fig.png)

*The profile-fusion mechanism on a real night frame (car at 19.7 m): ① the camera box fixes a **bearing ray**; ② the sensor
BEV is sampled along that ray (max over a ±1.5 m lateral window) into a **64-d profile**; ③ the head must **regress** range
from that profile — but the radar profile is flat-high (cluttered) and even the lidar profile is multi-peak, so it
can't read the GT range off a concatenated vector; ④ the fusion path: `ROI(1024) ⊕ profile(64)` → `DetrHeads` →
regressed range. This soft regression is why fusion stays flat; hard-assigning the detector box's range (§ principle)
reaches 0.57. (`make_profile_fusion_fig.py`)*

**Radar vs lidar in the *identical* soft-concat strategy — all three in ONE harness (night-verified eval, `fusion.py control`):**

| config | EUCLID R/P/AP | DEPTH R/P/AP | 2D-AP | med \|Δfwd\| (matched) |
|---|---|---|---|---|
| camera-only | 0.31/0.08/**0.09** | 0.49/0.13/0.13 | 0.48 | 0.63 m |
| camera + **lidar** profile | 0.30/0.08/**0.07** | 0.48/0.13/0.11 | 0.42 | 1.01 m |
| camera + **radar** profile | 0.37/0.10/**0.11** | 0.54/0.15/0.16 | 0.46 | 0.77 m |

*(All three trained in the same run — gate-dropped, single split — so directly comparable; camera-only reads ≈ the
axis table's 0.33/0.09/0.09 within seed noise. Lidar = max-height (z) rasterised on the 32 m grid, profiled identically to radar.)*

- **CONTROL — the flatness is the FUSION STRATEGY, not radar (`fusion.py control`).** In one harness the three
  euclid-APs are **0.07 / 0.09 / 0.11** (lidar / camera-only / radar) — all within single-split noise (±0.02), and adding
  *either* sensor makes the **matched depth error worse** (0.63 → 0.77 / 1.01 m). So **neither lidar nor radar meaningfully
  injects depth** through the profile-concat — were radar's sparsity the cause, dense/accurate lidar would have rescued it and
  didn't. The profile-concat-into-a-regressor **can't extract depth from *any* sensor** on ~200 frames: reading a profile's
  peak-location as a distance just overfits (2D cls ranking even dips 0.48→0.42/0.46).
  **Proof it's the strategy, not the sensor:** same lidar, same frames, *hard* assignment (take the lidar **detector box's
  range** directly, § RGB-only principle) scores **BEV 0.57** vs the *soft* profile-concat's **0.07** here — identical depth
  information, the only difference soft-regress vs hard-assign. **Takeaway: depth fusion must be decision-level (assign the
  geometric sensor's measured range), not a soft feature concatenated into a regression head.** (Radar's coverage wall still
  caps the *hard-assignment* ceiling — a range only for the ~28 % of cars it sees — but the soft profile-concat was doomed regardless of sensor.)

**Does a better fusion *operator* (attention) help? — lidar & radar, same eval (`fusion.py attn`):**

| config | LATERAL R/P/AP | DEPTH R/P/AP | EUCLID R/P/AP | 2D-AP | med \|Δlat\|·\|Δfwd\| |
|---|---|---|---|---|---|
| camera-only | 0.77/0.21/0.45 | 0.53/0.14/0.14 | 0.30/0.08/**0.08** | 0.48 | 0.63·0.90 m |
| camera+lidar (concat) | 0.77/0.21/0.38 | 0.48/0.13/0.11 | 0.30/0.08/**0.07** | 0.42 | 0.61·1.01 m |
| camera+lidar (**attention**) | 0.78/0.21/0.43 | 0.45/0.12/0.07 | 0.34/0.09/**0.05** | 0.46 | 0.63·0.92 m |
| camera+radar (concat) | 0.77/0.21/0.46 | 0.54/0.15/0.15 | 0.35/0.09/**0.10** | 0.46 | 0.61·0.70 m |
| camera+radar (**attention**) | 0.77/0.21/0.46 | 0.52/0.14/0.15 | 0.34/0.09/**0.10** | 0.46 | 0.45·0.98 m |

- **A better operator doesn't help either.** "Attention keyed by range" (`RangeAttnHead`: depth = soft-argmax over the
  profile's range bins — query = ROI, keys tagged by range, values = ranges) has the right inductive bias, yet every soft
  variant lands in a **0.05–0.10 euclid-AP band, all within ±0.03 of camera-only's 0.08** (lidar concat 0.07 / attn 0.05;
  radar concat 0.10 / attn 0.10 — *identical*). Attention has no clean peak to lock onto: the **raw profiles are ambiguous**
  (lidar max-height multi-peak; radar flat-cluttered) and **~200 frames** too few to learn *which* peak is the car.
  **So the bottleneck is the profile + data, not the fusion mechanism** — concat and attention equally flat; only hard-assign (0.57), using the detector's *object-discriminated* range, escapes both.
- Reproduce: `breakdown_bev.py` (axis R/P/AP), **`fusion.py`** — the committed profiling + fusion module (API:
  `radar_raster` / `lidar_raster` / `profile` / `fuse_feat` / `RangeAttnHead`; `fusion.py control` runs the
  one-harness concat table, `fusion.py attn` runs the attention-vs-concat table above), `camera_rgb_depth_from_geom.py`
  (hard range-assignment → BEV 0.57), `plot_depth_loss.py` /
  `camera_radar_depth_loss.png` (train-vs-test depth loss), `camera_radar_fusion_projection.png` (ROI-on-heatmap viz).

#### Why camera↔radar depth fusion can't close the gap — it's radar COVERAGE, not the head

The premise is sound (camera = reliable bearing, radar = depth the camera lacks) but the fusion only ever adds **+0.02
BEV**. A four-step investigation (night-verified eval) pins the cause to radar **coverage**, not learning, clutter,
or fusion wiring:

1. **Depth-source breakdown** (`investigate_radar_depth.py`) — for the 130 camera-detected cars, the radar has a strong-
   return cluster within 2 m of the car **only 28% of the time**. Where it *does* (28%), the cluster range is **right**
   (median err **1.9 m**, inside the bar) — the complementarity is real but rare. The raw profile **peak** is clutter
   (median err **9.4 m**); feeding it adds noise, why `+profile` barely moved and the object-flag binding hurt.
2. **Coverage vs range** (`coverage_vs_range.py`, all 451 GT cars) — radar coverage **cliffs at ~25 m**: `5–10 m` 51% →
   `10–25 m` ~40% → `25–30 m` **5%** → `30 m+` **0%** (the ~25 m radar max-range; 21% of cars are past it), and even
   in-range it's only ~40% (power fades 29→16 dB). **Camera sees cars at all ranges (73%).** The killer: radar is blindest
   (5–0%) **exactly where the camera's depth is worst (far range)** — the two sensors' strengths don't overlap where it matters.
3. **Radar-only depth** (`radar_only_depth_night.py`) — disable the camera's depth entirely (zero mono-range + D435 geom,
   RGB appearance + bearing only), let radar supply depth: BEV **drops 0.12 → 0.08–0.09** (via profile *or* classifier
   cluster-range). The camera's *unreliable* depth still beats radar's *nothing*: it gives every car some estimate;
   radar gives a good one for ~30% and nothing for the rest. So radar can **supplement** the near cars it sees, never **replace** camera depth.
4. **Multi-frame accumulation** (`accumulate_radar_coverage.py`) — the proposed unlock (integrate neighbour frames to raise
   weak returns) **degrades** coverage, every operator: single-frame **32%** is the ceiling → max-hold 13–26% (relative CFAR
   floor rises *with* the signal), mean ±4 30% / ±8 17% (dilutes movers), point-stack 2–14% (DBSCAN merges smeared points
   into fewer, mislocated clusters — cluster count falls 19→10, the signature that returns move). **Ego-compensation is a
   confirmed no-op:** consecutive-frame phase shift is **0.0 cells** (scene exactly static), so `egoc ±4` ≡ `mean ±4` —
   the smear is **moving cars + weak-return speckle**, not ego motion, and neither is fixable from the Cartesian BEV product.
   (`mean ±4` is coverage-neutral while cutting clutter 19.3→15.8 clusters/frame — a small *precision* aid, not recall.)

**Conclusion.** Camera+radar depth fusion is structurally capped by radar car-detection **recall (~28–40%, 0% past 25 m)**,
not the camera, head, or fusion design. Post-hoc BEV accumulation can't raise it (motion smear + hard range wall);
improving coverage needs **signal-domain Doppler integration** (coherent range-Doppler processing, where a mover's
energy stacks in its Doppler bin instead of smearing) — an upstream radar change — and even that can't beat ~25 m.
Radar's coverage becomes *uniquely* valuable in **smoke** (camera + lidar near-IR scatter, radar penetrates); the next
test is coverage-vs-range on the smoke sequence, not more accumulation. Scripts:
`investigate_radar_depth.py`, `coverage_vs_range.py`, `radar_only_depth_night.py`, `accumulate_radar_coverage.py`,
`frcnn_radar_flag_night.py` (classifier-flag binding: BEV 0.09–0.10 vs camera-only 0.12 — the flag confirms objects but
carries no depth, so can't move the depth-limited BEV).

#### Temporal-background masking — robustly helps the FUSION (+0.07, 6/6 folds); modest for standalone radar

The scene is **exactly static frame-to-frame** (phase shift 0.0 cells, § accumulation above), so per BEV cell the static
clutter (walls, sidelobe arcs) has a high *temporal* median while a moving car is transient. **Background = per-cell
median over a local consecutive window (W = ±8); foreground = current − background — a TEMPORAL CFAR** subtracting
persistent clutter — the same stationarity that made *accumulation* fail (nothing to integrate, movers smear), in reverse.
**Wired into the canonical pipeline** as `LF_RADAR_PTS=tempcfar` in `data_verified_night` (unsupervised — raw radar only, no GT — so leakage-safe across folds).

![Radar clutter: CFAR vs temporal masking](eval_artifacts/radar_clutter_fig.png)

*What the clutter is and how each method handles it (example night frame, GT car ★): **(a)** the raw radar BEV's
structured clutter is **static concentric *sidelobe arcs*** (not periodic multipath ghosts); **(b)** a clean range-FFT
(forward-axis, Hann) shows energy only at low frequency + a smooth decay — **no periodic spike to notch** (ruling out an
FFT-notch approach); **(c)** per-range **CFAR** removes the range envelope but the *angular* arcs persist; **(d)** **temporal
masking** subtracts the *static* arcs → cleanest. The arcs being static and angular, masking is the right-shaped tool, not an FFT notch. `make_radar_clutter_fig.py`.*

**Canonical full 6-fold CV** (the whole `cv_night.py` pipeline, `LF_RADAR_PTS=tempcfar`, radar-bev skipped = unaffected),
RAW vs tempcfar, mean over folds:

| model | RAW CV | tempcfar CV | per-fold (RAW→temp) |
|---|---|---|---|
| camera | 0.12 | 0.12 | *unchanged (tempcfar touches only radar — sanity ✓)* |
| lidar | 0.36 | 0.36 | *unchanged ✓* |
| radar-voxel | 0.128 | **0.156** (+0.03) | 0.110→0.113 · 0.163→**0.281** · 0.071→0.092 · 0.261→0.242 · 0.044→**0.126** · 0.117→0.083 |
| **fusion** | 0.403 | **0.474** (+0.07) | 0.284→0.342 · 0.498→0.636 · 0.347→0.395 · 0.546→0.612 · 0.323→0.397 · 0.422→0.462 |

- **The robust win is the FUSION: +0.07 (0.40→0.47), improving in ALL 6/6 folds.** Cleaner radar proposals (clutter
  removed, pooled proposals per fold drop ~15–30%) give the learned fusion head better evidence. Tellingly, in the two
  folds where tempcfar *hurt* standalone radar (f3 0.261→0.242, f5 0.117→0.083) **the fusion still improved**
  (0.546→0.612, 0.422→0.462) — tempcfar's value is *cleaner radar evidence to the fusion*, not a better standalone detector.
- **Standalone radar-voxel gain is modest and fold-mixed** (0.128→0.156, up in 4, down in 2) — it helps where clutter
  dominates (f1, f4) and is flat/down where returns were already clean (f3). A precision/clutter fix (single-frame
  coverage falls 32%→23% because **parked cars look like static background** and get subtracted; radar was clutter-limited
  so net positive). Does NOT touch the >25 m range wall.
- **Does per-range CFAR *on top of* temporal masking help? No — redundant** (`cv_both.py`, radar-only 6-fold CV):

| radar input | CV AP | prec@0.3 | pts/frame |
|---|---|---|---|
| CFAR — envelope only | 0.078 ±0.05 | 0.09 | 2702 |
| tempcfar — temporal only | **0.201** ±0.08 | 0.17 | 1574 |
| both — CFAR *then* temporal | 0.193 ±0.08 | 0.16 | 705 |

  *(focused-script AP, offset from the canonical 0.128/0.156 above — read the relative comparison.)* **both ≈ tempcfar**
  (within ±0.08, 3 folds up / 3 down): per-range CFAR buys nothing because **temporal masking already subtracts the
  static range envelope** (static → in the per-cell temporal median). "both" just prunes harder (705 vs 1574 pts/frame)
  and loses as many real returns as clutter. **Temporal masking is the single right preprocessing — it subsumes envelope removal; stacking CFAR on top only over-prunes.**
- **CORRECTION / method note:** an earlier *ad-hoc* CV (`temporal_bg_cv.py`, my own train+eval loop) read the radar-only
  gain as 0.106→**0.186** (~1.75×) — **over-stated**: its scratch AP over-penalised RAW clutter proposals in a way
  `evaluate.py`'s VOC AP does not; the canonical radar-only gain is the smaller +0.03. Classic
  [[use-canonical-pipeline-not-adhoc]]: reproduce the pipeline number first. The *direction* held, and the canonical pipeline surfaced the fusion gain the scratch radar-only metric couldn't see.
- **Corroborating single-split fusion test** (`frcnn_radar_masked_fusion_night.py`, camera+radar FRCNN head): camera-only
  BEV 0.11 → +raw profile 0.15 → +masked-alone 0.13 (worse — drops stopped-car returns) → **+raw+masked together 0.17**.
  The masked channel helps as a **complement** (tells the head which returns are transient=object vs persistent=clutter),
  not a replacement — consistent with the canonical fusion gain. Scripts: `temporal_bg_radar.py`, `temporal_bg_cv.py`,
  `frcnn_radar_masked_fusion_night.py`; pipeline hook `LF_RADAR_PTS=tempcfar` (`_radar_points_tempcfar` in `data_verified_night`).

**Night is near-blind for the bench-mixed model** (camera auto-eval day 0.51 → night 0.08; lidar/radar roughly
halve) — so the night half of col3 adds almost no day-relevant signal *to that model*. That is *why* **bench-day
(col4) beats bench-mixed (col3)** on the day yardstick despite 3× the frames: night dilutes bench-mixed. (train
subsets small: 95 day / 183 night, noisy; auto-eval large: 1062 / 1647. Fusion re-fit in-sample per subset;
cam/lidar/radar eval. Day cells at the original operating decode; the night v-ev at proper full decode — the ≤0.07 decode shift is immaterial.)

**Reading (on v-ev, the common yardstick):**
- **Verifying labels helps radar** (col1 0.28 vs col2 0.14, *same 330 frames, labels only differ*) — 2×; a
  modality-specific precision fix (the auto-labeler over-proposes, teaching radar to over-fire). cam +0.05; lidar/fusion ~tie.
- **Benchmark scale helps the geometry modalities** — lidar col3/col4 **0.24/0.21 vs 0.11–0.14** verified; camera col3 **0.43**
  (most camera frames of any recipe) vs 0.29–0.38. Free auto data at scale beats the tiny verified set for cam + lidar.
- **Day-consistency is decisive for radar** — col4 day radar **0.33** vs col3 mixed **0.17**: adding night (0511) to
  training *poisons* day radar (radar's range-power structure differs night↔day), even though col3 has 3× the frames.
- **Fusion is robust** — ~0.30–0.38 across all four; the learned head compensates for per-modality weakness, so no recipe
  is clearly best on fusion.
- **No single winner** on the day yardstick: col3 for camera (0.43), col4 for radar (0.33) + lidar (0.21), col1 for
  fusion (0.38). Best practical day recipe = **bench-day** (col4): top radar+lidar, strong cam, without night poisoning.

**Method / honesty:**
- `train`/`benchday` modes (`train_detectors.py`, `camera_detector.py`) train on the benchmark `train` split only;
  auto-eval uses `val` (reserved by the benchmark split; test splits lack pack sensor data). All 330 verified frames live
  in `test_clear`, **disjoint** from train/val → no v-eval leakage, no ±50 guard needed.
- **All 3 modalities use stride-5** (same frames) for cross-modality consistency. "Mixed" = day+night, both *clear* —
  glare/smoke are test-only in benchmark_v1, so you can't train on them.
- Caveats: lidar capped at 12k pts/frame (memory); camera is the DETR-forward bottleneck (~0.7 fps CPU); `pack_day` loader
  had a 515× per-frame npz bug (now fixed). col1/col2 use the verified recipe (full points, 210 frames), not identical preprocessing to col3/col4 — the v-ev column is still the common honest comparison.
- **Decode / "correct by default":** `precompute_proposals.py` now emits the **full detection set by default**
  (lidar/radar `score_thr=0, topk=50`, camera `EMIT=0.05`) so the AP it feeds `evaluate.py` is the area under the
  whole PR curve — the operating point is no longer baked into the eval cache. Each pkl records its decode
  (`dict["decode"]`). To reproduce the **old operating-point** proposals, set `LF_VOXEL_THR=0.3 LF_VOXEL_TOPK=20
  LF_CAM_EMIT=0.5`. (`window.py`/belief-codec keeps the operating point — stores detections in memory, passes `thr/topk/emit_thr` explicitly.)
- Reproduce: `train_detectors.py --dataset data_l2 lidar radar bench [benchday]`; `camera_detector.py bench [day]`;
  v-eval `precompute_proposals.py --dataset data_verified --detectors detectors_bench_{mixed,day}.pt --camera
  camera_bench_{mixed,day}.pt` → `evaluate.py l2 --eval-split test`; auto-eval via the val-proposals builder →
  `eval_artifacts/proposals_bench_{mixed,day}_val.pkl`. Checkpoints in `checkpoints/`, pkls in `eval_artifacts/`.

### Why detector AP is low — recall is a head-firing failure, not a sensor limit

PR curves (`eval_artifacts/lidar_pr.png`, COCO 101-pt) show **all three modalities cap at ~0.35–0.55 eval
recall** — the curves fall off a cliff, not a slope. Not a rejection stage: the grid ROI holds 100% of GT (all
within 20 m), and lowering `decode score_thr` 0.3→0.0 leaves recall **flat** (lidar 0.66, radar 0.54; `topk 20→50`
buys a small +0.1). So the dense objectness head produces **no activation** for the missing cells. Counting lidar
points inside each GT box (median), matched vs missed **at the recall ceiling** (thr0/top50):

| head | set | n | pts/box | **centre-cell pts** | pts/cell |
|---|---|---|---|---|---|
| original one-hot + BCE | matched | 208 | 610 | **10** | 9.0 |
| | missed | 105 | 282 | **3** | 4.8 |
| **Gaussian + focal (fix)** | matched | **247** | 619 | **8** | 10.0 |
| | missed | **66** | 278 | **2** | 4.7 |

**Zero no-signal objects** — every missed car has abundant returns (median ~280 box points; radar same: 0 missed
with zero points). The **centre-cell count is the real discriminator**: the one-hot objectness target (`build_target`
sets a single cell) fires when that exact cell holds ~10 points but misses at ~3 — missed cars, dense on their visible
*faces* (~280 box pts), are **hollow at the centre** in BEV. So the ceiling is a **fully recoverable target-design problem**, not the union-GT penalty.

**Fix — Gaussian-splat target + focal loss** (CenterNet-style; `build_target_gaussian`/`focal_loss`, run with the
`gaussian` flag) spreads the positive over the footprint instead of one hollow centre cell. The diagnostic confirms
the mechanism: the fix **recovers 39 of the 105 missed** (ceiling recall 0.66→0.79) — its matched set now fires on
sparser-centre cars (matched centre-cell median 10→**8**), and the residual 66 misses are the very sparsest (centre-cell
**2**). AP below is the **same VOC-style area-under-the-full-PR-curve metric as the 4×4** (`thr0/top50`, not an operating point); the one-hot **0.21** here is exactly the 4×4 col4 lidar v-ev cell:

| lidar head (120 verified eval) | AP | recall ceiling | ATE (m) | learned target shape |
|---|---|---|---|---|
| one-hot + BCE (original) | 0.21 | 0.66 | 1.05 | — |
| Gaussian — obj splat, fixed σ | 0.35 (+67%) | 0.79 | 0.95 | rule |
| Gaussian — learned σ | 0.39 | 0.78 | 0.86 | σ 1.14× |
| **Gaussian — learned σ + radius** (best) | **0.39** | **0.83** | **0.82** | σ 1.13×, radius-coef 0.44 (←0.40) |
| Gaussian + spread reg/mask | 0.26 | 0.81 | 0.87 | rule |

Rows 3–4 make the Gaussian **target shape trainable** (differentiable `render_gaussian_torch`, `learnsigma` /
`learnradius` flags): the target is `σ = (2·radius+1)/6 · exp(log_s)`, `radius = exp(log_a)·min(w,l)/cell`, where
`log_s` (global spread) and `log_a` (the size-coefficient, was fixed 0.4) are `nn.Parameter`s — together learning
the whole `σ(size)=A·size+B` line. A *free* σ/radius is degenerate (focal lowers itself by inflating the spread —
init grads −1.9/−1.4), so **L2 priors** `LAM·log_s² + LAM·(log_a−log0.4)²` anchor them. They settled at small
deviations — **σ 1.13× / radius-coef 0.44** (from 0.40) for lidar (σ 1.06× / 0.42 radar), not running away: the
hand-rules were close but slightly tight. **Learning both is the best config** (row 4): it **ties learned-σ on AP
(0.39)** and wins on the other two — recall ceiling 0.79→**0.83**, ATE 0.95→**0.82** — best overall.
The Gaussian fix lifts this lidar head from one-hot **0.21** to **0.39**, now **above radar (0.33)** and level with
camera (0.38) on the same v-ev. Row 5 ablates *also* spreading the regression (`spread_reg=True`: mask/reg at ~21
cells): it nudges recall/ATE but AP drops to **0.26** (below fixed-σ 0.35) — every footprint cell emits a valid box →
redundant detections NMS can't fully merge + a 21× heavier reg loss destabilises objectness → FPs rank high. (The
operating decode exaggerated this as a "0.17 collapse"; under the proper full-curve AP it's a real but milder net
loss.) **Verdict: learn the *objectness* target shape (σ + radius), regress from the centre cell** — the CenterNet
split; spreading the regression is a net AP loss. Further headroom: dilated receptive field, `topk 20→50`, lidar
precision (ghost-FP ranking). Recommended ckpt `checkpoints/detectors_bench_day_gauss_lsr.pt` (learned σ+radius); `_gauss_ls.pt` (learned σ), `_gauss.pt` (fixed)
and `_gauss_sr.pt` (spread-reg) kept for the record.

![One-hot vs Gaussian objectness target on the BEV grid](eval_artifacts/splat_target.png)

*Where the splat happens (`eval_artifacts/splat_target.png`). A **training-target** change only — a full **retrain**,
not an eval-time trick: backbone + decode (`sigmoid→topk→score_thr→NMS`) are byte-identical, only the objectness label
differs. A car's lidar returns form an **L-shape** on the near face + one side with a **hollow centre**; the one-hot
target (left) puts its single positive on that empty centre (~3 pts) → head under-fires, while the Gaussian (right) spreads over ~21 footprint cells that hold points → head fires. Pipeline:*

```
 points ─▶ voxel backbone ─▶ objectness logits (H×W)
                                     ├─ TRAIN: focal loss  vs  TARGET   ◀── ★ splat here (one-hot → Gaussian)
                                     └─ INFER: sigmoid → topk → score_thr → NMS → boxes   (unchanged)
```

Reproduce: `train_detectors.py --dataset data_l2 lidar radar bench benchday gaussian` (fixed σ → `..._gauss.pt`);
swap `gaussian`→`learnsigma` for learned σ (→ `..._gauss_ls.pt`), →`learnradius` for the **best** learned σ+radius
(→ `..._gauss_lsr.pt`), or add `spreadreg` for the spread-reg ablation (→ `..._gauss_sr.pt`). A/B + point
diagnostics are in the per-eval script. Figures: `eval_artifacts/{lidar_pr.png, splat_target.png}`.

### Label-quality control — same frames, auto vs verified labels

The three recipes above confound *labels* with *frames/domain*. This isolates **label quality alone**: the
**exact same 330 verified-day frames**, the **same 210/120 window-disjoint split**, same sensors and recipe —
only the GT changes (hand-verified boxes vs the benchmark **auto**-labeler's output, which over-proposes **1.45×**:
1167 vs 805 union objects). `data.py`'s `data_verified_auto` variant is byte-identical to the `data_verified` variant except it swaps `union_gt` for `benchmark_v1/labels/{train,val,test_clear}.json`.

| modality | verified labels (tr / **v-ev**) | auto labels (tr / a-ev / **v-ev**) | Δ on v-ev |
|---|---|---|---|
| camera | 0.65 / **0.34** | 0.51 / 0.35 / **0.29** | +0.05 verified |
| lidar  | 0.51 / **0.11** | 0.34 / 0.15 / **0.14** | tie (0.11 vs 0.14) |
| radar  | 0.78 / **0.28** | 0.68 / 0.27 / **0.14** | **+0.14 verified (2×)** |
| fusion | 0.76 / **0.38** | 0.76 / 0.46 / **0.36** | tie |

`tr` = in-sample (each on its own labels); `a-ev` = auto-trained evaluated on **auto** GT; **`v-ev` = evaluated
on the hand-verified GT** — the single honest yardstick, identical 120 frames for both label sources, so the
two **v-ev** columns are the apples-to-apples "does verifying help training" test.

- **Verifying labels helps radar most** (v-ev 0.28 vs 0.14, 2×) and camera marginally (0.34 vs 0.29); **lidar
  and fusion are ≈ unchanged** (tie, 0.11 vs 0.14 / 0.38 vs 0.36). So verification is a *modality-specific precision
  fix*, not a universal lift — refining the earlier "verified beats auto" reading, which had a frame/domain confound.
- **Why radar:** the auto-labeler's 1.45× over-proposal teaches radar to over-fire (auto-trained radar recall
  0.91, a-tr AP 0.68). That scores well on the lenient **auto** GT (a-ev 0.27) but collapses on the strict
  **verified** GT (v-ev 0.14). Hand-verification removes those phantom boxes → cleaner radar supervision.
- The auto→verified eval drop (a-ev→v-ev: radar 0.27→0.14, fusion 0.46→0.36) is a pure **label-definition**
  effect — same model, same frames, stricter GT.
- *Radar frame:* the radar AP in this table is the **radar-frame baseline** — `radar_points` does not apply the
  `radar_to_lidar` extrinsic (see the "Radar is in the radar frame" note under the 4-column table above; aligning
  lifts the 2D-BEV radar head ~+0.03, voxel ≈ unchanged).
- Reproduce: `train_detectors.py --dataset data_verified_auto lidar radar`;
  `camera_detector.py mixed --dataset data_verified_auto` (both write flat → move to `checkpoints/`);
  `precompute_proposals.py --dataset {data_verified_auto,data_verified} --detectors
  checkpoints/detectors_verified_auto.pt --camera checkpoints/camera_detr_verified_auto.pt
  --out eval_artifacts/proposals_verified_{auto,fromauto}.pkl`;
  `evaluate.py l2 --proposals eval_artifacts/proposals_verified_{auto,fromauto}.pkl --eval-split {train,test}`.

## System ladder + RL selection (stage 5) → legacy

*Runs on the **L2 167-frame** set (`proposals_l2.pkl`, `results_{l2,rl}.json`) — superseded for detection by the bench/verified results above, so moved to [`docs/results_stale.md`](docs/results_stale.md). The broader RL study is in `../rl_modality/` (own README).*

## Temporal memory on moving windows (stage 6)

Window data comes from `dev/extract.py multiview_cam` + per-window sensor extraction
(windows live under `~/CMU/Research/mobile_data_local/multiview_v1/0508/win_*`).

```bash
python window.py odometry win_8825-9175 viz   # point-to-line ICP + deskew + keyframes; V1-V7 validation
python window.py detect   win_8825-9175       # three frozen detectors per frame
python window.py memory   win_8825-9175 viz   # world-frame belief bank (radar-certified cam writes)
python window.py compare  win_8825-9175       # 6 sensor suites through the identical bank
```

**Locked metrics** (every table, fixed denominators): `LIVE` single-frame recall in current FOV ·
`BLIND` memory recall outside the cam wedge · `RETRIEVAL` n2/n1 on blind GT the suite ever knew ·
`WORLD` live+memory vs all GT ≤ 30 m · ghosts/frame. Unit of evaluation = one **memory cycle**
(accumulation window: warm-up W write-only, query span Q); sequences aggregate across tiled cycles.

Key per-window artifacts: `odometry.npz`, `proposals_window.pkl`, `odometry_viz/`
(V1–V7 odometry validation, M7/M8 memory flipbooks + stills).

Hard-won notes: pcap dropouts are invisible in the scan index (use real Δt everywhere); camera places well only
≤ 12 m (far writes need the radar range cross-check); point-to-point ICP damps translation on foliage (use
point-to-line + planarity filter); negative-evidence decay must be gentler than the detector's per-object miss streaks.


## Belief codec + channel studies · Reviewer responses (stage 7)

*Moved to [`docs/results_unsure.md`](docs/results_unsure.md) — these depend on learned codec weights (VAE / JSCC) that are **not on disk**, so they can't be re-verified from cache. **Preserved headline:** with GT placed in the memory, blind-AP rises 0.49 → 0.97 ⇒ **detection is the bottleneck, not the codec/mechanism**.*

## Camera depth: estimated vs measured — the dense-channel + depth-estimation ledger (2026-12-09)

**Question.** The cam-lidar projection (`eval_artifacts/camlidar_projection_fig.png`: raw 128-beam scan → camera
via `camera_to_lidar_auto`, depth + reflectivity channels) suggests two uses for lidar in the camera stream — the dense **depth/intensity as extra image channels**
(early fusion), or the projected depth as **per-box range** — and symmetrically, can the camera *estimate* that depth?
All arms below are night-verified (0511), canonical split (203/127 single-split or as noted), BEV-AP = euclid centre
≤ 2 m, 2D-AP = IoU ≥ 0.5, full-PR-curve AP (no eval threshold).

**1 · Per-box pooled channels + hard-assign (`fusion.py channels`, 3 seeds).** FRCNN dets + DetrHeads;
depth enters as in-box pooled stats (soft) or replaces the range (hard):

| config | BEV-AP | 2D-AP | med \|Δlat\|·\|Δfwd\| |
|---|---|---|---|
| camera-only (soft range regression) | 0.08 | 0.47 | 0.63 · 0.66 m |
| + lidar-depth feats (soft) | 0.10 | 0.46 | 0.59 · 0.83 m |
| + lidar-depth+intensity feats (soft) | 0.10 | 0.46 | 0.52 · 0.80 m |
| + lidar-depth **hard-assign** (in-box median) | **0.31** | 0.46 | 0.41 · 1.22 m |
| + hard-assign, ground-removal+nearest-cluster | 0.29 | 0.46 | 0.38 · 1.46 m |

In-box association is **capped ~0.31 by geometry, not pooling**: every estimator (median / percentiles /
ground-removed / clustered / train-fit +0.4 m near-surface offset) lands at med \|Δr\| 1.2–1.6 m, 74 % within 2 m —
the ~1.3 m camera↔lidar extrinsic error decides *which* points fall in the box, and no pooling undoes that. The
README's 0.57 (lidar-**detector**-box hard-assign) escapes by localising in the **lidar frame** (~0.6 m), using the camera only for bearing-matching.

**2 · Dense channels into the detector (`camlidar_channel_detector.py train --backend detr`).** DETR, frozen;
`InflatedStem` = frozen RGB conv1 + zero-init extra conv on dense depth(+intensity) (`dense_channels_fig.png`), so
ch-4/5 can only ADD signal; heads = DetrHeads (BCE+L1, no Hungarian — DETR's own set-loss SIGBUSes on MPS torch 2.0.1,
the head path is MPS-stable; FRCNN is MPS-impossible: `torchvision::nms` has no MPS kernel and its CPU-fallback SIGBUSes):

| 4th/5th channel | night 2D-AP / BEV-soft / BEV-hard | day 2D-AP / BEV-soft / BEV-hard |
|---|---|---|
| none (RGB, frozen DETR + converged head, **cached — no live phase**) | 0.39 / 0.16 / 0.31 | **0.53** / 0.21 / 0.29 |
| + **ZERO channel** (null control: live protocol, ch.4 = 0) | — | 0.50 / 0.20 / 0.28 |
| + real lidar depth | **0.41** / 0.17 / 0.32 | 0.49 / 0.20 / 0.27 |
| + real lidar depth + intensity | 0.41 / 0.15 / 0.31 | — |
| + **estimated** depth (U-Net, camera-only) | 0.39 / 0.16 / 0.33 | — |

**Deconfounded (day, `--depthsrc zero` null control):** the RGB row never runs the live phase (frozen cached
candidates + converged head) while the channel rows do (12 live ep drift the head + shift DETR's candidates), so
RGB-vs-channel mixes protocol with content. The null row splits it: **protocol drift −0.03/−0.01/−0.01; channel
content (real−null) −0.01/0.00/−0.01 ≈ ZERO.** The dense depth channel neither helps nor hurts either regime
(night's +0.02 reads the same); the apparent day "degradation" was the fine-tuning protocol. Depth's value stays decision-level (hard-assign), not input-level.

**3 · Camera depth estimation with real lidar GT (`depth_estimation.py`).** (a) DPT-hybrid (pretrained monodepth) +
global disparity→metric affine fit on train lidar; (b) from-scratch U-Net (1.9 M, RGB→log-depth, L1 at the sparse
projected-lidar pixels, 120 ep). Held-out vs lidar GT (`depth_estimation_fig.png`):

| range | U-Net med\|Δd\| / δ<1.25 | DPT+affine med\|Δd\| / δ<1.25 |
|---|---|---|
| 0–5 m | **0.15 m / 0.88** | 0.39 m / 0.52 |
| 10–15 m | 3.64 m / 0.43 | 6.73 m / 0.15 |
| 20–30 m | 10.6 m / 0.30 | 33.2 m / 0.04 |
| object-box px (med 13.3 m) | **5.23 m / 0.36** | 5.39 m / 0.13 |

The U-Net **memorises the static scene** (ego quasi-static, split window-disjoint in time → background shared;
0.15 m near-field) but still can't range the **cars** (novel positions; a 480p night blob carries no metric range).
Monocular error grows ~1/disparity — unbounded at 10–30 m — and the rig's 0.37 m camera height degenerates the ground cue: physics, not capacity.

**The estimated-vs-measured matrix (one harness):**

| depth → | as hard-assigned range (BEV-AP) | as input channel (Δ2D-AP) |
|---|---|---|
| hand-crafted mono (terminated pipeline) | 0.03 | — |
| soft-regressed (detector feats) | 0.08 | — |
| DPT + lidar affine | 0.01 | — |
| scene-trained U-Net | 0.10 | **+0.00** (≡ RGB: U-Net(RGB) is a function of the input — no new information) |
| **measured: in-box projected lidar** | **0.31–0.42** | +0.02 |
| **measured: lidar-detector box** | **0.57** | — |

**Every estimation route lands 0.01–0.10; every measurement route 0.31–0.57.** The only consumption that pays is
measured depth, hard-assigned as range — the decision-level fusion of the RGB-only principle, now closed from every
angle (estimator: hand-crafted/soft/pretrained/scene-trained; consumption: range/feature/channel).

*Side note (backbone-swap table above): re-running the DETR row with the lost-script recipe reproduces native 2D-AP
(0.52 · 0.28) and night +head BEV (0.07) exactly, but under strict full-curve total-GT AP the +head 2D column reads
0.35–0.45 (day) / 0.23–0.30 (night) — the head doesn't beat DETR's native 2D confidence; the old +head 2D figures carry the pre-fix AP inflation. (`camlidar_channel_detector.py reproduce`.)*

Repro: `fusion.py channels` · `camlidar_channel_detector.py {viz,cache,train,reproduce}` ·
`depth_estimation.py {affine,unet}` · figures in `eval_artifacts/`, **run logs in `eval_artifacts/logs/`** (convention:
all future training/eval run logs go there). Ckpt `checkpoints/depth_unet_2026.05.11.pt`.

---


## Temporal refinement: oracle ceiling + radar tracker baseline (2026-12-09)

> **Reproducibility:** the per-fold **detector + camera checkpoints exist** (`checkpoints/cvfolds{,_day}/fold*_{detectors,camera}.pt`), so the **oracle ceiling, classical tracker, and the reporting-schemes comparison below are directly reproducible**. Only the **learned re-rankers** (supervised rescorer / RL-PG / dense-Q) were **not checkpointed** — retrainable from the shipped trainers (`radar.py rescorer` / `radar.py rl`) + cached `cvfolds/*dets_fold*.pkl`, with seed variance (±0.05–0.09).

**Pipeline under evaluation:** start from the trained single-frame detector (low precision); an agent judges each
detection over time — right → keep, wrong → drop/adjust for the next frame. Before building it, the ORACLE
ceiling (perfect judge: TP keep / FP drop / near-miss ≤5 m snap) brackets the maximum payoff. With all FPs dropped,
precision = 1 at every rank, so **oracle-DROP AP = full-decode recall**; oracle-ADJUST additionally converts FPs
within 5 m of an unmatched GT. Canonical night 6-fold window-CV (reconstructed folds `eval_artifacts/cvfolds/`,
gap ≥ 50; per-fold ckpts via the SHIPPED trainers + `LF_NIGHT_SPLIT`; leakage asserted via ckpt `train_pids`; camera
= gated D435+mono propose at full-curve emit, radar = CFAR voxel decode 0.05/top100; `oracle_ceiling.py {folds,train,measure}`):

| modality | baseline AP | oracle-DROP AP | oracle-ADJUST AP |
|---|---|---|---|
| camera | 0.131 ±0.083 *(reproduces canonical 0.12)* | 0.310 ±0.126 | 0.499 ±0.172 |
| radar | 0.068 ±0.030 *(canonical 0.13; fold-set diff)* | **0.672 ±0.041** | **0.839 ±0.058** |

- **Radar is the target: a 10× ceiling, and the most stable stat in the table** (drop sd ±0.04). Every fold: recall
  0.62–0.72, precision 0.03–0.06 — pure FP flooding, the temporally separable kind (speckle flickers; static clutter
  never moves — the structure tempcfar already converted into +0.07 fusion).
- **Camera headroom is half the size and RECALL-bound** (glare folds 2/3/5 recall 0.13–0.24): FP removal can't
  exceed what the depth-lift proposes; the depth bias is persistent, not jitter, so temporal smoothing won't fix it.
- **"Adjust" is worth +0.17–0.19 over pure drop** for both — design a refine/snap action, not just keep/kill.
- Build order: Kalman + M-of-N (+ static-background handling) baseline → learned track rescorer imitating the
  oracle → agent/RL only if the action space earns it. Ego quasi-static → world ≈ sensor frame, no odometry
  (sidesteps the FUSION_FINDINGS step-13 drift failure). Caveat: persistence CONFIRMS static clutter (and parked
  cars) — static separation must come from background statistics, not persistence (tempcfar lost parked cars, coverage 32→23%; same tradeoff here).

**Radar tracker baseline — the non-learned floor (`radar.py temporal`, same folds/ckpts/matcher).** Per eval
segment: greedy gated association (2.5 m) + constant-velocity Kalman-lite + rescoring (never deleting — AP is
full-curve, only the ranking moves):

| variant | AP (6-fold) | mechanism |
|---|---|---|
| single-frame base | 0.068 ±0.030 | raw CFAR-voxel scores (reproduces the oracle run's baseline) |
| M-of-N support rescore | 0.077 ±0.034 | s · (0.2 + 0.8·hits/age) |
| + static-occupancy downweight | 0.078 ±0.033 | unsupervised per-segment occupancy, occ>0.8 & static → ×0.3 |
| + Kalman position (adjust) | 0.083 ±0.038 | smoothed track position replaces raw centre (hits ≥ 2) |
| track-pooled score (**best**) | **0.093 ±0.040** | track-mean raw score × capped-hits confirm + Kalman position |

**Floor vs ceiling: the classical tracker captures only ~4 % of the oracle gap (0.068 → 0.093 of a 0.672 ceiling).**
The +0.025 comes from killing the *flickering* speckle; the dominant FP mass is **persistent static clutter**, which
persistence-based evidence can't separate from parked cars (predicted above; occupancy barely fires because clutter
speckle wanders across cells while true statics — walls AND parked cars — both persist). **Conclusion: the headroom
is real (oracle 0.67) but the separating signal is APPEARANCE + cross-modal, not persistence** — next rung is the
learned track rescorer: track features ⊕ the existing radar patch-CNN object/clutter classifier (standalone AP 0.40,
§ radar-only classifier) trained to imitate the oracle keep/drop labels on train folds. Logs: `eval_artifacts/logs/{oracle_cv_train,oracle_cv_measure,radar_temporal_run2}.log`.

**Learned track rescorer (`radar.py rescorer`) — appearance ⊕ track evidence, imitating the oracle.** A tiny net
(11×11-cell log-power BEV patch CNN ⊕ 7 track feats: raw/track-mean score, support, capped hits, age, speed,
occupancy) trained on the ORACLE's keep/drop labels, leakage-safe LOFO (every training det held-out w.r.t. its own detector; fold k's rescorer never sees fold-k frames). New score = σ(logit). 3 seeds × 40 ep:

| rung (radar, night 6-fold CV) | AP |
|---|---|
| single-frame CFAR-voxel | 0.068 ±0.030 |
| classical tracker (best: track-pooled + adjust) | 0.093 ±0.040 |
| **learned rescorer** | **0.157 ±0.057** |
| learned + Kalman position | 0.158 ±0.055 |
| oracle-drop / oracle-adjust | 0.672 / 0.839 |

- **2.3× single-frame and +69 % over the classical tracker — appearance is the separator persistence couldn't be**
  (the patch tells wall from parked car; 5/6 folds improve, fold4 0.039→0.25). Captures ~15 % of the oracle gap.
- **Matches the best-known standalone night radar** (tempcfar 0.156) via an entirely different mechanism — and the
  two compose in principle (tempcfar cleans the INPUT points, the rescorer re-ranks the OUTPUT detections).
- fold5 (the 2-segment window) stays hard (0.04→0.06) — its detections are weak at the source; rescoring can't
  create recall.
- Remaining ~0.5 of oracle headroom: stronger appearance (bigger patches / RA-domain), cross-modal feats
  (lidar/camera evidence under the det), tempcfar input, and only then RL over the keep/drop/adjust action space. Log: `eval_artifacts/logs/radar_rescorer_run.log`.

**RL adjuster (`radar.py rl`) — learns drop/keep/MOVE against GT reward; frozen, GT-free at inference.** Actions =
{drop, keep, snap-to-patch-peak, 8 dirs × {1,2} m}; reward (train only) = counterfactual two-pass matching: +1 GT
captured, −0.05 FP kept, −1 per LOST GT (only the drop that actually loses it — dropping a duplicate near a
captured car is a rewarded dedup), +0.02 clean drop; score = margin vs drop. Two algorithms, LOFO, 2 seeds,
early-stop on reward plateau. ENGINEERING: the first run collapsed to drop-all (reward mis-specified: kill penalty
per dropped det not per lost GT + too-high FP cost made drop optimal for the ambient 3.7% TP rate), fixed by the
counterfactual reward; REINFORCE then converges (+0.7–0.96/frame) but NEVER uses move (rare-action gradient dies); dense counterfactual Q (GT = perfect simulator → supervise ALL 19 actions per det) activates moves (15–30% of decisions).

| learner (same state: 11×11 patch ⊕ 7 track feats) | AP | moves |
|---|---|---|
| supervised rescorer (rank-only) | 0.157 ±0.057 | — |
| RL policy-gradient | 0.153 ±0.075 | 0 % |
| RL dense-Q (drop/keep/move) | 0.148 ±0.067 | 15–30 % |

**Three learners, one plateau (~0.15): the STATE is the bottleneck, not the optimizer.** Dense-Q's moves convert
near-misses on some windows (fold1 0.14→0.24) and relocate onto clutter on others (fold4 0.28→0.13) — net wash.
The remaining oracle gap (0.15 vs 0.67) needs richer EVIDENCE, not better learning: cross-modal feats under the
det (lidar height/occupancy, camera bearing), richer radar appearance (bigger patch / RA domain / multi-frame stack), tempcfar input dets. Logs: `eval_artifacts/logs/radar_rl{_fold*,q_fold*}.log`.

**The complete temporal-refinement ladder (radar, night 6-fold CV) — consolidated:**

| rung | AP | limiting factor |
|---|---|---|
| single-frame CFAR-voxel | 0.068 ±0.030 | precision 0.03–0.06 (FP flooding) |
| classical tracker (Kalman + pooled score) | 0.093 ±0.040 | persistence can't split wall vs parked car |
| supervised rescorer (rank-only) | **0.157** ±0.057 | appearance separates; cannot move/drop |
| RL policy-gradient (drop/keep) | 0.153 ±0.075 | never discovers move actions |
| RL dense-Q (drop/keep/**move**, 15–30 % moves) | 0.148 ±0.067 | moves fire but mis-target (evidence-blind) |
| **oracle** drop / adjust | 0.672 / 0.839 | — (perfect judge) |

Three learners, same state, one plateau ~0.15 → **next rung = STATE ENRICHMENT, not a better learner**: feed the
same dense-Q harness cross-modal evidence under each det (lidar height/occupancy in the det cell, camera-bearing
agreement — the repo's strongest known discriminators), richer radar appearance (bigger patch / RA-domain /
multi-frame patch stack), and tempcfar input dets — a genuinely multi-modal temporal agent, the first configuration with a credible shot at 0.3+ of the 0.67 ceiling.

**Same 3 learners + oracle on CAMERA (`--sensor camera`: canonical gated propose dets; patch = LIDAR max-height
raster at the det's BEV position — the camera has no BEV map of its own, its placement evidence is lidar):**

| camera (night 6-fold CV) | AP | action mix |
|---|---|---|
| single-frame baseline | 0.131 ±0.083 | — |
| supervised rescorer (+adj) | 0.128 ±0.061 (0.135) | rank-only |
| RL policy-gradient | 0.107 ±0.082 | unstable fold-to-fold |
| **RL dense-Q (drop/keep/move)** | **0.170 ±0.091** | **moves 49–82 %** |
| oracle drop / adjust | 0.310 / 0.499 | — |

- **The sensors fail differently and the learners split accordingly.** Radar (precision-bound): the gain came from
  DROP — rescorer 0.157 best, moves a wash. Camera (depth-bound): keep/drop rescoring buys NOTHING (0.128 ≈
  baseline, exactly as the recall-bound oracle predicted) and **the only learner that beats baseline is dense-Q
  with MOVE dominant** — it relocates camera dets onto nearby lidar evidence, RE-DERIVING the lidar hard-assign depth
  fix from reward (+30 %, 55 % of the drop-ceiling).
- Caveat: high variance — fold0 craters (0.258 → 0.044; moves misfire where the baseline was already placed well);
  fold1/4 jump to 0.275/0.298. A move-gate (only move when patch evidence is decisive) is the obvious stabiliser.
- Logs: `eval_artifacts/logs/cam_{rescorer_run,rlq_fold*,rlpg_fold*}.log`; dets cached `cvfolds/cam_dets_fold*.pkl`.

**FUSION pool (radar + camera) through the same harness (`--sensor fusion`).** Detection pool = per-frame UNION of
the fold's radar + camera dets; tracker associates across sensors; patch = **2-channel (radar power ⊕ lidar
height)**; feats += sensor flag, distance to nearest other-sensor det, other-sensor count ≤3 m (cross-sensor
corroboration). Oracle on the union pool: recall **0.742** (exceeds radar 0.67 / camera 0.44), adjust **0.914**.

**The complete sensor × learner matrix (night 6-fold CV, AP):**

| learner | radar | camera | **fusion** |
|---|---|---|---|
| single-frame baseline | 0.068 | 0.131 | 0.164 |
| supervised rescorer | **0.157** | 0.128 | 0.217 |
| RL policy-gradient | 0.153 | 0.107 | 0.174 |
| RL dense-Q (drop/keep/move) | 0.148 | **0.170** | **0.250 ±0.078** |
| oracle drop / adjust | 0.672 / 0.839 | 0.310 / 0.499 | **0.742 / 0.914** |

- **Fusion dense-Q 0.250 is the best learned result of the investigation** (+52 % over the union baseline; even the
  perennially hard fold5 reaches 0.141 vs 0.02–0.09 single-sensor; fold1/4 hit 0.33/0.34).
- **The state-enrichment prediction confirmed:** the same dense-Q that plateaued at 0.148 on radar-only state jumps
  to 0.250 with the 2-channel patch + cross-sensor feats — the 0.15 wall was the EVIDENCE, and richer evidence
  breaks it. With richer state, actions finally beat rank-only (dense-Q 0.250 > rescorer 0.217).
- **Each sensor's best learner matches its failure mode:** radar (precision-bound) → rescorer/DROP; camera
  (depth-bound) → dense-Q/MOVE; fusion → dense-Q using both + cross-sensor dedup.
- Context: the canonical 3-modality fusion head scores 0.40/0.47 — but that includes the LIDAR detector (night's
  strongest, 0.36). This 0.250 uses NO lidar detections (only the lidar raster as evidence). Obvious next step:
  add the fold-trained lidar detector's dets to the pool — a 3-sensor pool with oracle recall likely ≥0.8. Logs: `eval_artifacts/logs/fus_{rescorer_run,rlq_fold*,rlpg_fold*}.log`.

**Same comparison on DAY-verified (0508; `--dataset data_verified`, folds `eval_artifacts/cvfolds_day/`, per-fold
ckpts `checkpoints/cvfolds_day/`, canonical trainers via `LF_DAY_SPLIT`):**

| day (6-fold CV, AP) | radar | camera | fusion pool |
|---|---|---|---|
| single-frame baseline | 0.183 ±0.119 | **0.589 ±0.277** | 0.503 ±0.169 |
| supervised rescorer | **0.260 ±0.166** | 0.555 | 0.504 |
| RL policy-gradient | 0.157 | 0.472 | 0.431 |
| RL dense-Q (moves %) | 0.243 (40 %) | 0.488 (61 %) | 0.503 (26 %) |
| oracle drop / adjust | 0.666 / 0.866 | 0.665 / 0.787 | 0.775 / 0.897 |

- **Radar: the agent pays in BOTH regimes** — day 0.183 → 0.260 (+42 %), night 0.068 → 0.157 (+131 %); radar is
  precision-bound day and night, and keep/drop is its remedy everywhere.
- **Day camera: NOTHING helps — every learner ≤ baseline** (0.589 → 0.555/0.488/0.472). Day camera is already
  strong and well-ranked (folds 0/5 baseline 0.92!) with almost no FP-removal headroom (oracle-drop 0.665 ≈
  baseline 0.589); dense-Q's 61 % moves hurt a well-placed detector (the night fold-0 crater, now systematic). **Refinement has nothing to refine when the detector is recognition-strong.**
- **Day fusion pool is counterproductive:** union baseline 0.503 < camera alone 0.589 — pooling a strong sensor
  with a weak one DILUTES the ranking (uncalibrated scores), and no learner recovers past camera-alone. The fusion
  pool pays at NIGHT (0.164 → 0.250, both sensors weak + complementary); by day the right policy is camera-alone.
- **The regime law across the whole investigation:** temporal keep/drop/adjust refinement pays only where the
  detector is precision-bound (radar always; night camera via move-to-lidar), is neutral-to-harmful on
  recognition-strong detectors (day camera), and pooled fusion helps when sensors are complementary-weak (night),
  hurts when one dominates (day). A deployment agent should be CONDITION-AWARE (cf. the RL modality selector). Logs: `eval_artifacts/logs/day_*`.

**⚠ METRIC NOTE — "baseline" in the temporal-agent matrices is NOT comparable to the canonical camera/radar
tables.** It's the MEAN OF PER-FOLD APs (each fold's eval window ranked separately), over ALL 330 frames, with
fold models trained on 251–281 frames. Reconciliation for the eye-catching day camera 0.589: → 0.512 pooled (one
ranking, all 330; mean-of-window-APs inflates when window difficulty varies — day folds span 0.25–0.92) → 0.403
pooled on the canonical 120 eval pids → vs canonical 0.32 (210-frame training; remainder = documented camera
data-scale slope + seed). Night is immune (homogeneous windows: 0.131 mean = 0.131 pooled). All WITHIN-matrix
comparisons share the same aggregation and are unaffected; only cross-table reads against the canonical fixed-split numbers need the pooled-on-canonical-eval variant.

**Reporting schemes compared — hard-split vs CV-pooled vs CV-fold-mean vs per-window (worked example: day camera,
same detector family, same matcher, same full-curve AP):**

| scheme | how it is computed | camera | radar | fusion-pool | estimates | strengths | weaknesses |
|---|---|---|---|---|---|---|---|
| **hard-split** (canonical) | ONE model (210 train) scored once on the fixed 120-frame eval (4 picked windows), one ranking | 0.340 *(pub 0.32)* | **0.269** *(pub 0.26)* | 0.346 *(pub 0.37)* | performance on *those 4 windows* | fixed benchmark; continuity with all published tables; single model = no score mixing | 4-window sample with window APs spanning 0.09–0.74 → huge selection variance; windows were *picked*, not sampled; 1 model draw |
| **CV-pooled, canonical-120** | 6 fold models; only the 4 canonical windows' held-out dets, ONE ranking | 0.403 | 0.148 | 0.424 | same 4 windows, CV-trained (251–281 fr) | same frames as the benchmark → directly comparable; held-out everywhere | train-size differs from hard-split (+0.08 data-scale); mixes fold models' score scales — MINOR for camera, **MAJOR for radar** (see note) |
| **CV-pooled, all-330** ⭐ | every frame held-out once (its fold's model), ONE GT-weighted ranking over all 330 | 0.512 | 0.114 | 0.472 | expected AP on an unseen window of this capture | lowest-variance estimator (11 windows, all data); deployment-shaped ("AP over the stream"); the night canonical protocol | numbers sit above hard-split for data-scale reasons — say so when quoting |
| **CV fold-mean** | AP per fold window, averaged (what the temporal-agent matrices report) | 0.589 | 0.183 | 0.503 | expected *per-window* AP, windows equally weighted | exposes fold spread (±sd); fine when windows are homogeneous (night: mean = pooled 0.131) | INFLATES under heterogeneity — each easy window ranks only against itself, GT-weights ignored; never a headline |
| **per-window** | AP within each 30-frame window separately | 0.000 → 0.922 | 0.013 → 0.417 | 0.014 → 0.805 | scene-level behaviour | the only view that survives extreme window variance (5800s: 31 % of GT at AP 0.086 *decides* every scalar above); what reviewers should see | not a scalar; no single number to track |

*(Hard-split cells recomputed with THIS harness's matcher from the shipped 210-frame ckpts — they land on the
published 0.32/0.26/0.37, validating the harness. **Radar inverts the camera pattern**: CV-pooled 0.148 < hard-split
0.269 — pooling one ranking across 6 fold models punishes the voxel detector's fold-to-fold score-calibration drift
(camera's DETR-head scores are better calibrated, so it gains instead). For calibration-sensitive detectors, per-fold
score normalisation before pooling — or the fold-mean column — is the fairer CV read. Fusion mirrors the regime:
union ≥ camera at 120-scope (0.424 vs 0.403) but DILUTES at 330-scope (0.472 vs 0.512) — the per-window dilution rule in aggregate.)*

⭐ = recommended headline; keep hard-split as the continuity benchmark; attach the per-window table whenever window
variance is material; use fold-mean only as a spread diagnostic.

**Per-fold breakdown — each window evaluated exactly ONCE (by the fold model that held it out); fold rows pool
their windows into one ranking. Role = the window's assignment in the canonical hard-split:**

| fold | window (role, GT, med range) | camera AP | radar AP | fusion-pool AP |
|---|---|---|---|---|
| **0** | 2800–2834 (ex-train, **0 GT**, reviewed-empty) | — | — | — |
| | 9860–9889 (ex-train, 88 GT, 8.2 m) | 0.917 | 0.147 | 0.805 ↓ |
| | **fold-pooled (88 GT)** | **0.917** | **0.042** | **0.587** |
| **1** | 4850–4880 (ex-train, 92 GT, **17.1 m**) | 0.164 | 0.082 | 0.213 ↑ |
| | 10800–10829 (EVAL, 60 GT, 8.1 m) | 0.383 | 0.201 | 0.470 ↑ |
| | **fold-pooled (152 GT)** | **0.267** | **0.128** | **0.321** |
| **2** | 5800–5829 (EVAL, 97 GT, 13.1 m) | 0.086 | 0.013 | 0.039 |
| | 11800–11829 (EVAL, 77 GT, 6.7 m) | 0.465 | 0.138 | 0.500 ↑ |
| | **fold-pooled (174 GT)** | **0.249** | **0.064** | **0.245** |
| **3** | 6836–6865 (ex-train, 90 GT, 9.3 m) | 0.618 | 0.417 | 0.631 |
| | 13887–13916 (ex-train, 18 GT, **3.4 m**) | **0.000** | 0.018 | 0.014 |
| | **fold-pooled (108 GT)** | **0.484** | **0.208** | **0.500** |
| **4** | 8800–8829 (EVAL, 79 GT, 11.9 m) | 0.742 | 0.327 | 0.761 |
| | 14936–14966 (ex-train, 84 GT, 15.2 m) | 0.600 | 0.247 | 0.585 ↓ |
| | **fold-pooled (163 GT)** | **0.694** | **0.280** | **0.689** |
| **5** | 9800–9829 (ex-train, 120 GT, 9.1 m) | 0.922 | 0.376 | 0.675 ↓ |
| | **fold-pooled (120 GT)** | **0.922** | **0.376** | **0.675** |

*(Fold-pooled radar can sit below both its windows' APs — e.g. fold0 rad 0.042 vs window 0.147 — because the
reviewed-empty window 2800s contributes FPs but no GT to the fold pool: pure precision poison. Same pooling mechanics as mean-vs-pooled, one level down.)*

- **Camera difficulty is a range BAND, not monotone:** sweet spot 8–12 m (0.6–0.92); far windows degrade (17.1 m →
  0.16; 13.1 m + densest → 0.086); the EXTREME-NEAR window (3.4 m) fails OUTRIGHT (cam 0.000, radar 0.018 — objects too close for the 2D box/depth-lift geometry). Density compounds distance (5800s: 3.2 GT/fr at 13 m).
- **The day fusion-pool dilution is per-window resolvable:** the union ↑ helps every weak-camera window (4850s
  +0.05, 10800s +0.09, 11800s +0.04) and ↓ dilutes every strong-camera window (9800s −0.25, 9860s −0.11) — so the
  pool-vs-camera-alone decision is a per-window (condition-aware) choice, not a global one.
- 2800s has zero GT (reviewed-empty negatives); 13887s has 18 GT at 0.6/fr — the two degenerate windows
  fold-mean aggregation silently averages in.
- The 4 canonical EVAL windows (0.086–0.742) sit clearly below the ex-train windows (up to 0.92) — the
  quantified source of the hard-split-vs-CV gap.

**Where the OLD (canonical) eval split lives in the CV:** the 4 old-eval windows map to folds **2 (5800s +
11800s — both old-eval, the hard pair)**, **1 (10800s)** and **4 (8800s)**; folds **0 / 3 / 5 contain NO old-eval
window** (all their eval material is old-TRAIN windows — the source of the 0.92 camera folds). Fold 2's pooled
numbers (cam 0.249 / rad 0.064) are the closest single-fold proxy for the old hard-split regime, and the canonical-120-pooled rows are reassembled from folds {1, 2, 4} only.

**The day learner matrix under GT-weighted POOLED aggregation (same dumps, one ranking per scope; fold-mean table
above for contrast — all its rows are fold-mean):**

| pooled ALL-330 | radar | camera | fusion pool |     | pooled CANONICAL-120 | radar | camera | fusion pool |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.114 | 0.512 | 0.472 | | baseline | 0.148 | 0.403 | 0.424 |
| rescorer | 0.114 | 0.472 | 0.418 | | rescorer | 0.152 | 0.329 | 0.265 |
| RL pg | 0.117 | 0.347 | 0.349 | | RL pg | 0.159 | 0.225 | 0.269 |
| **RL dense-Q** | **0.180** | 0.336 | 0.393 | | **RL dense-Q** | **0.175** | 0.186 | 0.346 |
| oracle drop/adjust | 0.65/0.85 | 0.63/0.76 | 0.75/0.89 | | oracle | 0.56/0.82 | 0.50/0.65 | 0.66/0.84 |

- **Aggregation flips the day-radar winner.** Fold-mean said rescorer (0.260 > dense-Q 0.243); pooled says
  **dense-Q (0.180 vs rescorer 0.114-flat at 330; 0.175 vs 0.152 at 120)**. Mechanism: pooling one ranking across
  6 fold models punishes score-calibration drift — the rescorer's six σ(logit) scales mix badly (soft re-scoring
  is calibration-SENSITIVE), while dense-Q's hard DROPS physically delete FPs before they pollute other folds'
  rankings (actions are calibration-IMMUNE). Under the deployment-shaped metric, the RL action advantage reappears.
- **Day camera/fusion: the null hardens** — under pooling every learner sits below baseline on both scopes
  (camera 0.512 → ≤0.472; fusion 0.472 → ≤0.418). Don't refine a recognition-strong day camera; don't pool it
  with radar.
- Takeaway for reporting: within-matrix deltas are aggregation-dependent when models are trained per fold — state
  the aggregation with every matrix, and prefer pooled for deployment claims, fold-mean only for spread.


## Reconstruction & depth-for-detection → [`docs/reconstruction.md`](docs/reconstruction.md)

All scene-reconstruction / GS-twin / full-gsplat / BEV-lift / smoke-map / complementarity-routing content moved to the reconstruction doc (GS checkpoints are not on disk). **Detection numbers those routes produced — kept here:**

| reconstruction route | detection result |
|---|---|
| lidar-trained static twin — GS-lite render | BEV-AP 0.14–0.16 (render) vs reproj-lidar 0.60 vs live-lidar 0.63 |
| full CUDA gsplat (z-buffer clean-assign) | motion 0.67 · static-8800 0.66 · static-14936 0.00 (vs live-lidar ceiling 0.66–0.68) |
| radar-anchored depth-completion | BEV 0.08 vs lidar 0.10 |
| pre-smoke lidar MAP + smoke camera | BEV-AP 0.63 (live-lidar collapses to 0.00; camera 2D-AP 0.76→0.74) |
| complementarity reliability-routed depth | 0.63 clear / 0.63 smoke (routing ~97% lidar-memory, radar vestigial for static) |

See [`docs/reconstruction.md`](docs/reconstruction.md) for methods + full tables.
