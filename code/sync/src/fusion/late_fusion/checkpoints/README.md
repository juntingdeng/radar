# checkpoints — trained detector + camera weights

Experiment checkpoints for the **4×4 training-recipe table** (see `../README.md` stage 4), loaded via the
explicit `--detectors` / `--camera` flags. The pipeline **defaults stay flat** in the parent dir
(`detectors_l2.pt`, `camera_detr.pt`) since `load_detectors`/`load_nets` fall back to them; so does
`camera_detr_dayfull.pt` (the `cam2d` eval hard-loads it). Training modes write their `OUT` flat too — move
the file here afterwards to refresh this archive.

| table column | detectors (lidar+radar) | camera |
|---|---|---|
| col1 **verified** | `detectors_verified.pt` | `camera_detr_verified.pt` |
| col2 **auto@verified** | `detectors_verified_auto.pt` | `camera_detr_verified_auto.pt` |
| col3 **L2-full** | `../detectors_l2.pt` (flat default) | `../camera_detr.pt` (flat, production) |
| col4 **L2-day** | `detectors_l2day.pt` | `camera_detr_l2day.pt` |

Build: `train_detectors.py --dataset data_verified{,_auto}` / `... dayonly`;
`camera_detector.py mixed --dataset data_verified{,_auto}` / `... dayonly`.

### superseded / unused (kept, safe to delete)
- `camera_detr_fullmix.pt` — old all-condition camera variant (fullmix mode); not in the current table, no reader.
- `lidar_fullday_feat32.pt` — one-off lidar feat-32 capacity probe; referenced nowhere.
