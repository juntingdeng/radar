# Multi-Sensor 3D Perception Pipeline

**Robust multi-sensor 3D perception via propagated spatial memory**, end to end on a mobile
sensing rig: TI AWR2944 + DCA1000 radar · Ouster OS-0-128 lidar · Intel RealSense D435 camera.
From raw captures to time-synchronized pairs, extrinsic calibration, auto-generated 3D labels,
three pretrained detectors, late fusion with cost-aware sensor selection, and a world-frame
temporal memory whose beliefs are small enough to transmit between agents over lossy channels.

```mermaid
flowchart LR
  subgraph RAW[0 · capture]
    R[radar .h5]
    L[lidar .pcap]
    C[camera .bag]
  end
  SYNC[1 · time sync]
  CAL[2 · calibration]
  LAB[3 · labeling + benchmark]
  DET[4 · three frozen detectors]
  FUSE[5 · late fusion + sensor selection]
  MEM[6 · temporal spatial memory]
  COMM[7 · communication]

  R --> SYNC
  L --> SYNC
  C --> SYNC
  SYNC --> CAL --> LAB --> DET --> FUSE
  DET --> MEM --> COMM
  CAL --> MEM
```

<!-- (Static copy: `pipeline_diagram.svg`.) -->

---

## The pipeline, shown

### The sensor platform

The mobile rig carrying all three sensors (TI AWR2944 radar · Ouster OS-0-128 lidar · Intel
RealSense D435 camera), side and front views:

<p align="center">
  <img src="docs/img/platform_side.jpg" height="360" alt="sensor platform, side view">
  &nbsp;&nbsp;&nbsp;
  <img src="docs/img/platform_front.jpg" height="360" alt="sensor platform, front view">
</p>

### Labeling on synchronized, calibrated frames (verifies stages 1–3)

A minute of the labeling run: YOLO detections on the camera (left), the same objects
frustum-raised to oriented 3D boxes on the lidar BEV, and radar returns collected inside those
boxes (right). The raised boxes land on the correct lidar clusters and radar returns only if
time-sync *and* both extrinsics are right, so the labeling video doubles as a continuous
end-to-end check of stages 1–3:

<p align="center">
  <img src="docs/img/labeling_clip.gif" height="200" alt="labeling run, 1-min clip">
</p>

<!-- (Full video: `res/2026.05.08/17-34-27/label_video_prop_cam_s1.mp4`; single-frame example with
prediction overlays: `docs/img/labeling_2d.jpg`.) -->

### Gaussian-splat reconstruction

A Gaussian-splat reconstruction initialized from the survey lidar, fit to the camera images,
re-renders the scene from the camera's pose, supplying depth at test time without a live lidar.
Panels: real camera · gsplat RGB render · camera (D435) depth · gsplat depth.

<p align="center">
  <img src="docs/img/gs_twin.gif" height="200" alt="gaussian-splat twin: real | gsplat RGB | D435 depth | gsplat depth">
</p>

### Fused BEV detection (stages 4–5)

Each row is a condition (day, then glare); left to right: the **camera**, the **lidar
BEV**, and the **radar BEV** (each sensor's own points in grey). Same key throughout: **green = GT,
red = that modality's predictions** (confident operating point). The camera goes **blind under
glare** (0 boxes); lidar and radar still fire, though the voxel/CFAR detectors over-propose on
clutter, the precision gap the fusion stage then closes.

<p align="center">
  <img src="docs/img/combined_day.png" height="180" alt="day — camera · lidar BEV · radar BEV">
<!-- </p>
<p align="center"> -->
&nbsp;&nbsp;
  <img src="docs/img/combined_glare.png" height="180" alt="glare — camera · lidar BEV · radar BEV">
</p>

<!-- <p align="center">
  <img src="docs/img/fusion_bev.gif" height="235" alt="fused BEV scenes, cycling">
  &nbsp;&nbsp;<em>…and cycling through the benchmark.</em>
</p> -->

### Temporal spatial memory on a moving window (stage 6)

Per-window lidar odometry (point-to-line ICP + deskew through a 138° turn; landmark drift
0.13 m) anchors a world-frame belief bank: detections are written in, and read back where the
camera cannot see. The full window below: warm-up writes during the turn, then the camera
wedge (orange) swings away while green memory diamonds hold the road it used to face, green
rings mark blind GT recovered from memory up to 22 s after last sight. Two limited-FOV sensors
+ memory reach WORLD recall 0.74 vs 0.64 for a continuous 360° lidar:

<p align="center">
<img src="docs/img/temp_mem_illus_polished.png" height="230" alt="temparal window">
  &nbsp;&nbsp;
  <img src="docs/img/temp_mem.gif" height="230" alt="memory window, full clip">
</p>

<!-- Source clips and stills: `win_*/odometry_viz/` (V7 odometry flipbook, M7/M8 memory flipbooks). -->

### Communication (stage 7)

<!-- Bank entries serialize to **16 bits per object** with no metric loss; under noisy channels,
latent codes trained with the channel in the loop hold flat (BLIND 0.69–0.77) where
explicit + Hamming cliffs (0.15–0.63) — tables and the full ablation in
[src/fusion/late_fusion/README.md](src/fusion/late_fusion/README.md). -->

**Agent A** encodes each object-memory entry (position, size, class, confidence, age) to a compact
code `z` and sends it over a **lossy link** (Wi-Fi/QAM, or simulated bit-flips/AWGN); **Agent B**
decodes and **merges it into its own memory, gaining objects outside its current field of view**,
then fuses those beliefs with its live camera/radar for detection:

<p align="center">
  <img src="docs/img/comm.png" height="230" alt="belief communication: Agent A encodes object memory → lossy channel → Agent B decodes, merges, and fuses with live sensors">
</p>

---

<!-- ## Gotchas that cost real debugging time

- **Lidar pcap dropouts are hidden by the sequential scan index** — only timestamps reveal them
  (1.25–2.84 s gaps observed, truncated scans). Anything kinematic must use real Δt.
- `radar_idx` in `sync_pairs.csv` is a sync-time block index, not the ADC frame index — map via
  `radar_t` (details in [src/README.md](src/README.md)).
- Radar range scale: bandwidth must use the ADC sampling window (`range_res ≈ 0.0489 m`,
  max range 25 m); polar→BEV convention is self-calibrated per sequence.
- Camera `.bag` streaming from cloud-synced folders stalls — extract frames to local disk first.
- cv2/GStreamer cannot write MP4 here — render JPGs, assemble with `ffmpeg`, write locally. -->


| stage | what it does | details |
|---|---|---|
| 1 · time sync | nearest-neighbor radar↔lidar frame matching, camera attached by timestamp | [src/README.md](src/README.md) |
| 2 · calibration | camera↔lidar (range-view picks → PnP → ICP refine) and radar↔lidar extrinsics, with validation tools | [src/calibration/README.md](src/calibration/README.md) |
| 3 · labeling + benchmark | YOLO 2D → lidar frustum-raised 3D boxes, manual editor, benchmark splits + standalone packs | [src/camera_projection/README.md](src/camera_projection/README.md) |
| 4 · detectors | camera (frozen DETR + trained heads), lidar & radar (voxel center-heads), condition-balanced training | [src/fusion/late_fusion/README.md](src/fusion/late_fusion/README.md) |
| 5 · fusion + selection | single/equal/learned-fusion ladder; cost-aware sensor-subset selection | [src/fusion/late_fusion/README.md](src/fusion/late_fusion/README.md), [src/fusion/rl_modality/README.md](src/fusion/rl_modality/README.md) |
| 6 · spatial memory | per-window lidar odometry (deskew, keyframes), world-frame belief bank, radar-certified camera writes | [src/fusion/late_fusion/README.md](src/fusion/late_fusion/README.md) |
| 7 · communication | encode object-memory beliefs to compact codes (16-bit explicit / learned channel codes), transmit over a lossy link, decode + merge at the receiver | [src/fusion/late_fusion/README.md](src/fusion/late_fusion/README.md) |

Raw data lives in `data/` (never deleted), per-capture derived outputs in `res/`,
dataset profiles in `datasets.json`, diagnostics and one-off builders in `dev/`.
