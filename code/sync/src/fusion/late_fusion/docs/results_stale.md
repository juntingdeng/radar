# Detection results — SUPERSEDED / corrected (stale log)

Split out of `../README.md` 2026-12-15. The README was kept corrected *inline*, so there's **no standalone stale
section** — this is the correction history: **superseded numbers / reads**, each pointing to the current truth in
`../README.md`. Nothing here is live.

## 1. Operating-point decode → proper full decode (2026-11-27)
Every detection table before 2026-11-27 reported AP from proposals decoded at the **operating point**
(`voxel_props thr0.3/top20`, camera `EMIT=0.5`) — a truncated set, not area-under-PR. Superseded by the **proper full
decode** (`thr0/top50`, `EMIT=0.05`). Deltas were small (≤0.06/cell, no ranking change — these one-hot centre-heads emit
a sparse high-confidence set), but the current README numbers are all proper-decode. *Truth:* README 4-column table.

## 2. Pre-bugfix lidar (wrong scan, bug ②)
`data_verified.py` loaded `l_{pid}.npy` before `l_{lidar_idx}.npy` → the **wrong lidar scan for ~60/330 frames**
(pid ≠ lidar_idx). Any lidar/fusion number from before this fix is stale. *Truth:* current README lidar rows.

## 3. "Verified labels beat auto across the board" (2026-11-25) — frame-confounded
Initial read: verified-trained detectors beat 800-auto on everything. That compared **different frames + different GT**
(auto union-GT vs verified GT). The frame-controlled test (2026-11-26, `data_verified_auto.py`, SAME 330 frames) showed
verifying is a **radar-only precision fix** (radar 0.26 vs 0.13; cam/lidar/fusion ~tie). *Truth:* README "Label-quality control".

## 4. "Catastrophic overfit → don't train on verified, dead end" (initial) — overfit artifact
The first verified-trained run (80 epochs / 210 frames) generalised terribly (held-out lidar 0.03) and was read as a
data-scale wall. It was an **overfitting artifact of the old recipe**; with overfit controlled, held-out jumped
(cam 0.12→0.32, radar 0.07→0.26, fusion 0.07→0.36). *Truth:* README 4-column table.

## 5. tempcfar ad-hoc CV over-statement (radar 0.106→0.186)
An ad-hoc CV over-stated the temporal-CFAR standalone-radar gain (scratch AP over-penalised raw clutter). The
**canonical full 6-fold CV** is radar-voxel **0.128→0.156** (+0.03) and **fusion 0.403→0.474** (+0.07, 6/6 folds).
*Truth:* README "Temporal-background masking".

## 6. mean-fold AP vs pooled (methodology caveat, not a result)
Mean-of-per-fold APs INFLATES vs pooled when window difficulty varies: e.g. day cam **0.589 mean-fold → 0.512 pooled →
0.403 canonical-eval**. The README CV tables quote the appropriate aggregation; never cite the mean-fold number alone.
This is also why the night rows in the nuScenes AP-by-distance table are 6-fold CV while day/verified are single splits —
**compare within-row only** (see README note).

## 7. Legacy — L2 167-frame benchmark (system ladder + RL selection, stage 5)
The original curated **L2 167-frame, 4-condition** set (`data_l2`, `proposals_l2.pkl`, `split.json`) and its
system-ladder + RL-selection numbers (`results_{l2,rl}.json`). **Superseded** for detection by the bench day/night +
verified day/night results in `../README.md` — current results use the benchmark pack + verified datasets, not the
167-frame L2 set. Kept for provenance / RL reproduce:
```bash
LF_CAM_BACKEND=mono python precompute_proposals.py   # detectors -> proposals_l2.pkl (cache)
python evaluate.py l2 5                               # single / equal / learned fusion + BEV viz (on the L2 set)
python rl_fusion.py                                  # cost-aware sensor-subset policy
python evaluate.py bev lidar day_clean 3             # per-modality ceiling funnel on the L2 set
```
Scene split = `split.json`; the broader RL study (contextual bandit over probes) is in `../../rl_modality/`.
