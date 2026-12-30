# Multi-Object Tracking & Counting From Video (SIH Project 05)

> **Detect, track, and count moving objects across a video without double-counting.**

A complete, modular Computer Vision pipeline built for **Smart India Hackathon — Project 05** using **YOLOv8n**, **ByteTrack / SORT / BoT-SORT**, **OpenCV**, **PyAV (H.264)**, and an interactive **Streamlit** dashboard.

![Bidirectional Tracking Demo](reports/figures/demo_frame_bidirectional.jpg)

---

## Key Features

- **Flexible Open-Source Detection:** Pretrained **YOLOv8n** (configurable to `yolov8s/m`, `yolo11n`) supporting vehicles (`car`, `motorcycle`, `bus`, `truck`), people (`person`), or custom COCO class subsets.
- **Three Pluggable Trackers:**
  - **ByteTrack** *(default)* — two-stage high + low confidence association for strong occlusion recovery on CPU.
  - **SORT** (`src/sort_tracker.py`) — self-contained pure-NumPy/SciPy Kalman filter + Hungarian matching baseline.
  - **BoT-SORT** — optional Ultralytics tracker with global motion compensation (`sparseOptFlow`).
- **Strict Anti-Double-Counting Engine (`src/counter.py`):**
  - Ground-plane anchor (`bottom_center`) to reduce perspective jitter.
  - Signed cross-product side test with configurable **hysteresis deadband** (`min_line_offset_px`).
  - Segment projection bounds (`-0.05 ≤ t ≤ 1.05`) to ignore objects outside partial tripwires.
  - Minimum track persistence (`min_track_age`) + permanent `counted_ids` set so each ID counts **at most once**.
- **Interactive Streamlit Dashboard (`app.py`):**
  - Live annotated video stream, live KPI cards (`Total Crossed`, `IN`, `OUT`, `Active`, `FPS`), and live cumulative count chart.
  - Browser-playable **H.264 MP4** output clip (`PyAV / libx264`) with downloadable CSV event logs and JSON summary.
  - Built-in **Evaluation Report** tab displaying ground-truth comparison tables and benchmark charts.

---

## Benchmark Results (538 Frames, Full Video)

Tested on `vehicles_720p.mp4` (1280×720, 25 FPS, 21.52 s — Roboflow Supervision public traffic asset downscaled from 4K) against a manually audited ground truth of **10 vehicles** (**7 IN**, **3 OUT**; **8 cars**, **2 trucks**):

| Method | IN | OUT | Total Count | Manual GT | Error | Count Accuracy | Confirmed IDs | Avg FPS (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8n + ByteTrack** | **7** | **3** | **10** | 10 | **0** | **100.0%** | 21 | 7.00 *(incl. H.264 export)* |
| **YOLOv8n + BoT-SORT** | **7** | **3** | **10** | 10 | **0** | **100.0%** | 19 | 10.62 |
| **YOLOv8n + SORT** | **6** | **3** | **9** | 10 | **-1** | **90.0%** | 17 | 10.72 |
| **Naive Detection Only** | 1,406 | 0 | **1,406** | 10 | +1,396 | **0.0%** | 1,406 | 7.00 |

- Naive frame-level detection over-counted by **140.6×** (`1,406` vs `10`).
- **ByteTrack** and **BoT-SORT** both recovered the partially occluded white car trailing behind the black sedan (`t = 0.92s`), while **SORT** missed it (`9/10`).

![Count Comparison](reports/figures/count_comparison.png)

See the full report in [`reports/count_report.md`](reports/count_report.md) and the technical write-up in [`docs/technical_writeup.md`](docs/technical_writeup.md) ([DOCX version](docs/Technical_Writeup.docx)).

---

## Project Structure

```text
AIML_PS5_shareen/
├── app.py                        # Streamlit live tracking & evaluation dashboard
├── run_pipeline.py               # CLI entry point for batch video processing
├── requirements.txt              # Free, open-source Python dependencies
├── configs/
│   └── default.yaml              # Detector, tracker, tripwire, and overlay config
├── src/
│   ├── config.py                 # Dataclass configs & YAML loader
│   ├── detector.py               # YOLOv8 wrapper + tracker YAML builder
│   ├── sort_tracker.py           # Pure NumPy/SciPy Kalman + Hungarian SORT tracker
│   ├── tracker.py                # Unified tracker interface
│   ├── counter.py                # Anti-double-counting tripwire & unique-ID engine
│   ├── visualizer.py             # OpenCV annotator (boxes, IDs, trails, HUD)
│   ├── video_io.py               # Video metadata reader & PyAV H.264 MP4 writer
│   ├── pipeline.py               # End-to-end orchestration pipeline
│   └── evaluate.py               # Multi-tracker benchmark & report/chart generator
├── scripts/
│   ├── download_sample.py        # Downloads public demo video(s)
│   ├── extract_audit_frames.py   # Contact-sheet generator for manual GT audit
│   └── build_writeup_docx.py     # Builds formatted Technical_Writeup.docx
├── data/
│   └── ground_truth/
│       └── vehicles_720p_gt.json # Frame-verified manual count annotations
├── reports/
│   ├── count_report.md           # Deliverable: System vs Manual Count Report
│   ├── count_comparison.csv      # Benchmark summary table
│   ├── benchmark_results.json    # Complete machine-readable results
│   ├── events_*.csv              # Per-crossing event logs
│   └── figures/                  # Comparison charts & demo frames
├── docs/
│   ├── technical_writeup.md      # Deliverable: 2-3 page technical write-up
│   └── Technical_Writeup.docx    # Formatted DOCX copy for submission
└── tests/
    └── test_pipeline_units.py    # Unit tests (anti-double-count, SORT, config)
```

---

## Quickstart

### 1. Install Dependencies
```bash
git clone https://github.com/shareen-nishath/multi-object-tracking-counting.git
cd multi-object-tracking-counting
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Download Sample Video
```bash
python scripts/download_sample.py --dataset vehicles
# Or download people walking for retail/pedestrian counting:
# python scripts/download_sample.py --dataset people
```

### 3. Launch Streamlit Dashboard
```bash
streamlit run app.py
```

### 4. Run CLI Pipeline
```bash
python run_pipeline.py \
  --video data/sample/vehicles.mp4 \
  --tracker bytetrack \
  --weights yolov8n.pt \
  --line-y 0.62 \
  --output outputs/annotated_bytetrack.mp4
```

For people counting (retail analytics), pass `--classes 0` (COCO `person`).

### 5. Run Evaluation Benchmark & Unit Tests
```bash
python -m unittest discover -s tests -v

python -m src.evaluate \
  --video data/sample/vehicles_720p.mp4 \
  --gt data/ground_truth/vehicles_720p_gt.json \
  --trackers bytetrack sort botsort
```

---

## Deliverables Checklist

- [x] Working detect-and-track pipeline tested on full 538-frame highway video (`run_pipeline.py`, `src/`)
- [x] Anti-double-counting virtual tripwire with bidirectional IN/OUT counting & unit tests (`tests/`)
- [x] Interactive Streamlit dashboard with live counts, annotated H.264 clip, and exports (`app.py`)
- [x] Count report comparing system counts against manual frame-verified ground truth (`reports/count_report.md`)
- [x] 2–3 page technical write-up defending detector/tracker choices & real failure cases (`docs/technical_writeup.md`, `docs/Technical_Writeup.docx`)
- [x] Clean GitHub-ready repository with modular code and README

---

## License & Credits

Built with free open-source libraries: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), [Supervision](https://github.com/roboflow/supervision), [OpenCV](https://opencv.org/), [PyAV](https://github.com/PyAV-Org/PyAV), and [Streamlit](https://streamlit.io/). Sample traffic footage provided by Roboflow Supervision's public example assets.
