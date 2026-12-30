# Technical Write-Up: Multi-Object Tracking & Counting From Video

**Project 05 — Smart India Hackathon (AI/ML Capstone)** | **Domain:** Computer Vision (Multi-Object Tracking) | **Stack:** Python, YOLOv8n, ByteTrack / SORT / BoT-SORT, OpenCV, PyAV, Streamlit

## 1. Executive Summary & System Architecture

Counting moving people or vehicles in video cannot be solved by frame-level object detection alone, because the same physical object appears in dozens of consecutive frames. On our 21.52-second highway benchmark (`vehicles_720p.mp4`, 538 frames), naive per-frame YOLOv8n detection emitted **1,406 detections** for only **10 actual vehicles** — a **140.6× over-count**.

To solve this reliably with free, open-source tools and CPU-friendly inference, we built a modular **detect → track → deduplicated tripwire count → visualize** pipeline wrapped in an interactive Streamlit dashboard. Every object is detected per frame, assigned a persistent track ID across time, and counted **at most once** when its ground-plane anchor crosses a configurable virtual counting line.

```text
Input Video (OpenCV) -> YOLOv8n Detector (conf floor 0.10, COCO classes)
                     -> Multi-Object Tracker (ByteTrack | SORT | BoT-SORT)
                     -> Virtual Tripwire Counter (signed distance + hysteresis + ID set)
                     -> Annotated H.264 Video (OpenCV + PyAV) + CSV/JSON Logs + Streamlit UI
```

## 2. Detector Choice: YOLOv8n (Pretrained on COCO)

We evaluated open-source detector families (Faster R-CNN, SSD, DETR, YOLOv8) against the project constraints: zero paid APIs, strong accuracy on vehicles and pedestrians, real-time-friendly CPU execution, and clean Python integration.

- **Why YOLOv8n:** As a single-stage, anchor-free CNN detector pretrained on COCO-80 (including `person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`), YOLOv8n weighs only **6.2 MB** and delivers high recall on mid-to-near-field traffic on a standard CPU without requiring a GPU.
- **Extensibility:** The detector wrapper (`src/detector.py`) accepts any Ultralytics checkpoint (`yolov8s.pt`, `yolov8m.pt`, `yolo11n.pt`) and arbitrary COCO class subsets via `configs/default.yaml` or the Streamlit sidebar — enabling instant switching between **traffic counting** and **retail people counting**.
- **Low Confidence Floor for Tracking:** Instead of filtering aggressively at detection time, we pass detections down to `conf = 0.10` into ByteTrack/BoT-SORT so the tracker's second-stage association can recover partially occluded or motion-blurred objects.

## 3. Tracking Algorithm Choice: ByteTrack vs SORT vs BoT-SORT

To defend our tracker choice empirically rather than theoretically, we implemented **three** tracking backends on the same detector:

| Tracker | Association Strategy | Appearance / Motion | Strengths | Trade-offs |
| :--- | :--- | :--- | :--- | :--- |
| **SORT** (`src/sort_tracker.py`) | Single-stage IoU + Hungarian matching | 7-state Kalman filter | Very fast, minimal code, strong baseline | Drops low-confidence occluded detections; prone to missed/broken tracks |
| **ByteTrack** *(Default)* | **Two-stage BYTE association** (high-conf first, low-conf second) | Kalman filter + score fusion | Recovers occluded objects without heavy ReID CNN overhead; ideal CPU balance | No visual appearance embedding; extreme long occlusion can swap IDs |
| **BoT-SORT** | Two-stage association + camera motion compensation | Kalman + sparse optical flow | Strong on moving/panning cameras and occlusion | Slightly higher complexity; ReID requires extra compute |

**Why ByteTrack is our default:** On static retail/traffic cameras, BoT-SORT's global motion compensation (GMC) offers limited extra benefit, whereas ByteTrack's two-stage low-confidence matching directly solves the #1 failure mode of SORT (brief occlusion) with minimal compute. Notice our pipeline also enforces **anti-double-counting** in `src/counter.py`:

1. **Ground-plane anchor (`bottom_center`)** reduces perspective parallax relative to the counting line.
2. **Signed perpendicular distance + hysteresis deadband (`6 px`)** blocks jitter near the tripwire from triggering oscillating side flips.
3. **Segment projection check (`-0.05 ≤ t ≤ 1.05`)** ignores objects passing outside the configured line endpoints.
4. **Minimum track age (`3 frames`) + permanent `counted_ids` set** ensures transient flickers are ignored and each confirmed ID can be counted **strictly once**.

## 4. Quantitative Evaluation vs Manual Ground Truth

We evaluated the full **538-frame** clip (`data/sample/vehicles_720p.mp4`, 1280×720, 25 FPS, tripwire `y = 0.62`). Manual ground truth was verified via 6 full-video contact sheets (`outputs/audit_frames/sheet_01..06.jpg`) plus zoomed boundary-frame checks (`edge_check.jpg`): **10 vehicles total — 7 IN/DOWN (5 cars, 2 trucks) and 3 OUT/UP (3 cars)**.

| Method | IN | OUT | Total | Manual GT | Error | Count Accuracy | Confirmed IDs | Raw IDs | Avg FPS (CPU)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8n + ByteTrack** | **7** | **3** | **10** | 10 | **0** | **100.0%** | 21 | 23 | 7.00* |
| **YOLOv8n + BoT-SORT** | **7** | **3** | **10** | 10 | **0** | **100.0%** | 19 | 23 | 10.62 |
| **YOLOv8n + SORT** | **6** | **3** | **9** | 10 | **-1** | **90.0%** | 17 | 17 | 10.72 |
| **Naive Detection Only** | 1,406 | 0 | **1,406** | 10 | +1,396 | **0.0%** | 1,406 | 1,406 | 7.00* |

*\*ByteTrack included full H.264 MP4 encoding via PyAV (`libx264`); SORT and BoT-SORT ran headless without video export, explaining the FPS gap.*

![System vs Manual Count Comparison](../reports/figures/count_comparison.png)

![Cumulative Line Crossings Over Video Timeline](../reports/figures/cumulative_counts.png)

**Empirical takeaway:** On the cumulative timeline above, both **ByteTrack** and **BoT-SORT** jump from `3 → 4` at `t = 0.92s` (Frame 23), capturing the **white car trailing closely behind the black sedan** (partially occluded at frames 0–12). **SORT misses this vehicle completely**, finishing at `9/10` (`90.0%`). Meanwhile, our tripwire counter prevents naive detection's **140.6×** inflation down to exact ground truth (**10/10**, 0 error).

## 5. Observed Failure Cases & Limitations

Visual inspection of the annotated output frames revealed four real, concrete failure modes that matter in production:

![Frame 23 — Occlusion Recovery & Overlapping Bus/Truck Box](../reports/figures/demo_frame_occlusion.jpg)

1. **Class-Specific NMS Duplicate Boxes (`#2 truck` vs `#18 bus`, Frame 23):** Because standard YOLO applies per-class NMS, box-shaped commercial trucks can simultaneously trigger a `truck` box and a `bus` box. Our anti-double-counting logic ensured the truck was counted only once (`#2 truck` at Frame 8), but the secondary `#18 bus` box briefly appeared downstream after crossing — if spawned *before* crossing, it could double-count a single truck.
2. **Distant-Field ID Inflation (`21` Confirmed IDs vs `10` Crossings):** Small vehicles beneath the overhead gantry (top ~35% of frame) flicker near the detection threshold, creating extra track IDs before ever reaching the foreground. This confirms why **tripwire crossing** beats raw unique-ID counting for traffic/retail throughput.
3. **Startup-Boundary Edge Case (`#1 car`, OUT, Frame 14):** The dark grey car in the right lane starts just below `y = 0.62` at Frame 0. A stricter `min_track_age` (e.g., 10+ frames) would have missed it before it cleared the line; setting `min_track_age = 3` caught it cleanly without admitting 1-frame flickers.
4. **Heavy Occlusion & No ReID Embedding:** Under extended (>2 s) full occlusion (e.g., a small car hidden behind a bus or dense retail crowd), pure motion-based ByteTrack can assign a new ID upon re-appearance.

## 6. Future Improvements

- **Class-agnostic NMS (`agnostic_nms=True`)** to eliminate overlapping `truck`/`bus` duplicate detections on commercial vehicles.
- **Lightweight ReID appearance embeddings** (BoT-SORT with `with_reid=True` or OSNet) for dense retail crowds and long occlusions.
- **Multi-video / MOT17 validation** including crowded pedestrian sequences (`people-walking.mp4` / MOT17) to report HOTA, MOTA, and IDF1 alongside count error.
- **Edge acceleration** via ONNX Runtime / TensorRT INT8 quantization to exceed 30+ FPS on CPU/edge hardware.
