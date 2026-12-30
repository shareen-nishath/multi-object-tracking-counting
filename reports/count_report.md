# System vs Manual Count Evaluation Report

- **Test Video:** `vehicles_720p.mp4` (Multi-lane highway traffic clip (21.52 s, 538 frames, 1280x720, 25 FPS))
- **Frames Evaluated:** `538` frames (21.52s @ 25.00 FPS, 1280x720)
- **Detector:** `yolov8n.pt` (conf ≥ 0.3, IoU = 0.5)
- **Target Classes:** `[2, 3, 5, 7]`
- **Counting Line (normalized):** `[0.05, 0.62]` → `[0.95, 0.62]`
- **Manual Audit Method:** Manual visual inspection of 6 full-video contact sheets (every 12th frame across F0000-F0528) plus boundary-frame zoom checks (F0000, F0003, F0006, F0009, F0040, F0044, F0400, F0406).

## 1. Ground-Truth vs System Count Comparison

| Method | IN | OUT | Total Count | Manual GT | Error | Abs Error | Count Accuracy | Confirmed IDs | Raw IDs | Avg FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLOv8n + BYTETRACK | 7 | 3 | **10** | 10 | +0 | 0 | **100.0%** | 21 | 23 | 7.00 |
| YOLOv8n + SORT | 6 | 3 | **9** | 10 | -1 | 1 | **90.0%** | 17 | 17 | 10.72 |
| YOLOv8n + BOTSORT | 7 | 3 | **10** | 10 | +0 | 0 | **100.0%** | 19 | 23 | 10.62 |
| Naive Detection Only | 1406 | 0 | **1406** | 10 | +1396 | 1396 | **0.0%** | 1406 | 1406 | 7.00 |

> **Key Finding:** Naive per-frame object detection produced **1,406** raw detections (**140.6×** over-counting vs manual GT = **10**), proving why tracking + tripwire deduplication is essential. **YOLOv8n + ByteTrack** achieved **100.0%** counting accuracy (error: `+0`).

## 2. Directional Breakdown (Manual GT vs ByteTrack)

| Direction | Manual GT | ByteTrack | Error |
| :--- | :---: | :---: | :---: |
| IN / DOWN | 7 | 7 | +0 |
| OUT / UP | 3 | 3 | +0 |
| **TOTAL** | **10** | **10** | **+0** |

## 3. Per-Class Crossing Breakdown (ByteTrack)

| Class | Crossed Count |
| :--- | :---: |
| car | 8 |
| truck | 2 |

## 4. Manual Audit Notes

- Event #1 (dark grey car, OUT) starts right below y=0.62 at frame 0, making it a realistic startup-boundary edge case for trackers requiring minimum track age before counting.
- Event #4 (white car, IN) is heavily occluded behind Event #3 (black car) in frames F0000-F0012 before separating cleanly above the counting line.
- Distant vehicles moving beneath the overhead gantry (top ~35% of frame) do not reach the y=0.62 counting line before the clip ends and are excluded from the crossing GT.

## 5. Generated Visual Evidence

![Count Comparison](figures/count_comparison.png)

![Cumulative Crossings](figures/cumulative_counts.png)

![Class and ID Stability](figures/class_and_stability.png)
