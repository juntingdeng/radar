# eval_artifacts — current proposal + result snapshots

Snapshots that back the **4×4 training-recipe table** and the **label-quality control** in `../README.md`
(stage 4). **Layout (2026-12-02): every `proposals_*.pkl` lives in `eval_artifacts/proposals/` and every
`results_*.json` in `eval_artifacts/results/`.** The pipeline writes new outputs straight there —
`precompute_proposals` → `proposals/`, `evaluate.py` / `rl_fusion.py` → `results/` — and readers resolve a
`--proposals <name>` by **basename** into `proposals/`, so old bare or `eval_artifacts/…` paths still work. The
default cache is `proposals/proposals_l2.pkl`. (The table below names files by basename.)

`results_*.json` = `evaluate.py l2 --proposals <pkl> --eval-split {test,train}` output; a `_trainsplit`
suffix is the `--eval-split train` (in-sample) run of the same pkl.

**Decode (2026-12-02):** every `proposals_*.pkl` here carries the **whole ranked detection set** so AP is the
area under the full PR curve (voxel `thr 0 / top 50`, camera `EMIT 0.05`), recorded in each pkl's `["decode"]`. The AP-fix `_fulldec` rebuilds
were promoted into these canonical names and the operating-point originals + `_lowdec` intermediates deleted, so
the names below now hold the full-decode proposals that reproduce the reported numbers.

## 4×4 table → files (car AP@2 m)

| cell | proposals pkl | eval-split test (json) | eval-split train (json) |
|---|---|---|---|
| col1 **verified** (v-tr/v-ev) | `proposals_verified_trained.pkl` | `results_verified_trained.json` | `results_verified_trained_trainsplit.json` |
| col2 **auto@verified** a-tr/a-ev | `proposals_verified_auto.pkl` | `results_verified_auto.json` | `results_verified_auto_trainsplit.json` |
| col2 **auto@verified** v-ev | `proposals_verified_fromauto.pkl` | `results_verified_fromauto.json` | — |
| col3 **L2-full** auto-tr/auto-ev | `../proposals_l2.pkl` (flat) | *(not archived — regen: `evaluate.py l2 --proposals ../proposals_l2.pkl`)* | `results_l2_trainsplit.json` |
| col3 **L2-full** v-ev | `proposals_verified_by_l2.pkl` | `results_verified_by_l2.json` | — |
| col4 **L2-day** auto-tr/auto-ev | `proposals_l2day_allday.pkl` | `results_l2day_allday.json` | `results_l2day_allday_trainsplit.json` |
| col4 **L2-day** v-ev | `proposals_verified_l2day.pkl` | `results_verified_l2day.json` | — |
| stage-5 RL selection | (`../proposals_l2.pkl`) | `results_rl.json` | — |
