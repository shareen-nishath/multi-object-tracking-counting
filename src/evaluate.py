"""Benchmark trackers against manual ground-truth counts and generate reports & charts."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PipelineConfig
from .detector import YOLODetector
from .pipeline import TrackingPipeline


def _accuracy_pct(pred: int, gt: int) -> float:
    if gt <= 0:
        return 100.0 if pred == 0 else 0.0
    return max(0.0, (1.0 - abs(pred - gt) / float(gt)) * 100.0)


def _generate_charts(
    rows: List[dict],
    gt_total: int,
    timelines: Dict[str, pd.DataFrame],
    bytetrack_classes: Dict[str, int],
    figures_dir: Path,
) -> List[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.size": 10,
        }
    )
    saved: List[Path] = []

    # 1. Naive detection vs Trackers vs Manual Ground Truth
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    labels = [r["method"] for r in rows]
    totals = [r["total_crossed"] for r in rows]
    colors = ["#EF4444" if "naive" in l.lower() else "#2563EB" if "bytetrack" in l.lower() else "#64748B" for l in labels]

    # Left: Trackers + GT (excluding naive so scale isn't crushed)
    trk_rows = [r for r in rows if "naive" not in r["method"].lower()]
    trk_labels = ["Manual GT"] + [r["method"] for r in trk_rows]
    trk_vals = [gt_total] + [r["total_crossed"] for r in trk_rows]
    trk_colors = ["#10B981"] + ["#2563EB" if "bytetrack" in r["method"].lower() else "#0EA5E9" if "bot" in r["method"].lower() else "#F59E0B" for r in trk_rows]

    bars = axes[0].bar(trk_labels, trk_vals, color=trk_colors, edgecolor="#1E293B", linewidth=0.6, width=0.58)
    axes[0].axhline(gt_total, color="#10B981", linestyle="--", linewidth=1.3, label=f"Manual GT ({gt_total})")
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + max(0.3, gt_total * 0.02),
                     f"{int(b.get_height())}", ha="center", va="bottom", fontweight="bold")
    axes[0].set_title("Line-Crossing Count vs Manual Ground Truth", fontweight="bold", pad=10)
    axes[0].set_ylabel("Object Count")
    axes[0].grid(axis="y")
    axes[0].tick_params(axis="x", rotation=12)

    # Right: Why naive detection fails (log-friendly bar chart)
    naive_bars = axes[1].bar(labels, totals, color=colors, edgecolor="#1E293B", linewidth=0.6, width=0.58)
    axes[1].set_yscale("log")
    for b in naive_bars:
        val = int(b.get_height())
        axes[1].text(b.get_x() + b.get_width() / 2, val * 1.15, f"{val:,}", ha="center", va="bottom", fontweight="bold", fontsize=9)
    axes[1].set_title("Double-Counting Impact (Log Scale)", fontweight="bold", pad=10)
    axes[1].set_ylabel("Reported Count (log scale)")
    axes[1].grid(axis="y")
    axes[1].tick_params(axis="x", rotation=12)

    fig.tight_layout()
    p1 = figures_dir / "count_comparison.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Cumulative crossing curve over time
    if timelines:
        fig, ax = plt.subplots(figsize=(10.5, 4.6))
        palette = {"bytetrack": "#2563EB", "sort": "#F59E0B", "botsort": "#0EA5E9"}
        for name, df in timelines.items():
            if not df.empty:
                ax.plot(df["timestamp_sec"], df["total_crossed"], label=name.upper(), linewidth=2.3, color=palette.get(name, "#475569"))
        ax.axhline(gt_total, color="#10B981", linestyle="--", linewidth=1.6, label=f"Manual Ground Truth ({gt_total})")
        ax.set_title("Cumulative Line Crossings Over Video Timeline", fontweight="bold", pad=10)
        ax.set_xlabel("Video Time (seconds)")
        ax.set_ylabel("Cumulative Unique Objects Crossed")
        ax.grid(True)
        ax.legend(frameon=True, facecolor="white")
        fig.tight_layout()
        p2 = figures_dir / "cumulative_counts.png"
        fig.savefig(p2, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved.append(p2)

    # 3. ByteTrack class breakdown & ID stability
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    if bytetrack_classes:
        cls_names = list(bytetrack_classes.keys())
        cls_vals = list(bytetrack_classes.values())
        bars = axes[0].bar(cls_names, cls_vals, color="#3B82F6", edgecolor="#1E293B", linewidth=0.6, width=0.55)
        for b in bars:
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{int(b.get_height())}",
                         ha="center", va="bottom", fontweight="bold")
        axes[0].set_title("ByteTrack Count by Object Class", fontweight="bold", pad=10)
        axes[0].set_ylabel("Objects Crossed")
        axes[0].grid(axis="y")
    else:
        axes[0].text(0.5, 0.5, "No crossings recorded", ha="center", va="center")

    # ID fragmentation comparison (raw IDs vs confirmed IDs)
    trk_names = [r["method"] for r in trk_rows]
    raw_ids = [r["raw_seen_ids"] for r in trk_rows]
    conf_ids = [r["unique_confirmed_ids"] for r in trk_rows]
    x = np.arange(len(trk_names))
    w = 0.34
    axes[1].bar(x - w / 2, raw_ids, width=w, label="Raw Seen IDs (incl. flickers)", color="#94A3B8", edgecolor="#1E293B", linewidth=0.6)
    axes[1].bar(x + w / 2, conf_ids, width=w, label="Confirmed Unique IDs", color="#2563EB", edgecolor="#1E293B", linewidth=0.6)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(trk_names, rotation=10)
    axes[1].set_title("Track ID Fragmentation (Lower Is More Stable)", fontweight="bold", pad=10)
    axes[1].set_ylabel("Number of Track IDs")
    axes[1].grid(axis="y")
    axes[1].legend(frameon=True, facecolor="white", fontsize=8.5)

    fig.tight_layout()
    p3 = figures_dir / "class_and_stability.png"
    fig.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    return saved


def run_evaluation(
    video_path: Path,
    ground_truth_path: Path,
    config_path: Path,
    reports_dir: Path,
    trackers: List[str],
    save_bytetrack_video: Path | None = None,
) -> dict:
    gt = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    gt_total = int(gt["manual_total_crossed"])
    gt_in = int(gt.get("manual_in", 0))
    gt_out = int(gt.get("manual_out", 0))

    base_cfg = PipelineConfig.from_yaml(config_path)
    # Apply any evaluation-specific settings stored in GT JSON
    if "line_start" in gt:
        base_cfg.counter.line_start = tuple(gt["line_start"])
    if "line_end" in gt:
        base_cfg.counter.line_end = tuple(gt["line_end"])
    if "classes" in gt:
        base_cfg.model.classes = list(gt["classes"])
    if "max_frames" in gt:
        base_cfg.video.max_frames = int(gt["max_frames"])

    # Share loaded YOLO detector across trackers for fair & fast benchmarking
    detector = YOLODetector(base_cfg.model)

    rows: List[dict] = []
    timelines: Dict[str, pd.DataFrame] = {}
    summaries: Dict[str, dict] = {}
    naive_sum = 0
    bytetrack_classes: Dict[str, int] = {}

    for trk_name in trackers:
        cfg = copy.deepcopy(base_cfg)
        cfg.tracker.type = trk_name
        pipe = TrackingPipeline(cfg, detector=detector)
        out_vid = save_bytetrack_video if trk_name == "bytetrack" else None
        out_json = reports_dir / f"summary_{trk_name}.json"
        out_csv = reports_dir / f"events_{trk_name}.csv"

        print(f"\n--- Running tracker: {trk_name.upper()} ---")
        res = pipe.run(
            video_path=video_path,
            output_video_path=out_vid,
            output_json_path=out_json,
            output_events_csv=out_csv,
            save_video=out_vid is not None,
        )
        s = res.summary
        c = s["counts"]
        summaries[trk_name] = s
        timelines[trk_name] = res.timeline_df
        if trk_name == "bytetrack":
            bytetrack_classes = c["class_counts_crossed"]
        naive_sum = max(naive_sum, int(s["naive_detection_sum"]))

        pred_total = int(c["total_crossed"])
        err = pred_total - gt_total
        rows.append(
            {
                "method": f"YOLOv8n + {trk_name.upper()}",
                "tracker": trk_name,
                "count_in": int(c["count_in"]),
                "count_out": int(c["count_out"]),
                "total_crossed": pred_total,
                "manual_gt": gt_total,
                "error": err,
                "abs_error": abs(err),
                "accuracy_pct": round(_accuracy_pct(pred_total, gt_total), 2),
                "unique_confirmed_ids": int(c["unique_confirmed_ids"]),
                "raw_seen_ids": int(c["raw_seen_ids"]),
                "avg_fps": float(s["avg_processing_fps"]),
                "elapsed_sec": float(s["elapsed_sec"]),
            }
        )

    # Prepend naive per-frame detection baseline
    naive_err = naive_sum - gt_total
    rows.append(
        {
            "method": "Naive Detection Only",
            "tracker": "none",
            "count_in": naive_sum,
            "count_out": 0,
            "total_crossed": naive_sum,
            "manual_gt": gt_total,
            "error": naive_err,
            "abs_error": abs(naive_err),
            "accuracy_pct": round(_accuracy_pct(naive_sum, gt_total), 2),
            "unique_confirmed_ids": naive_sum,
            "raw_seen_ids": naive_sum,
            "avg_fps": rows[0]["avg_fps"] if rows else 0.0,
            "elapsed_sec": rows[0]["elapsed_sec"] if rows else 0.0,
        }
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    comp_df = pd.DataFrame(rows)
    comp_csv = reports_dir / "count_comparison.csv"
    comp_df.to_csv(comp_csv, index=False)

    figures = _generate_charts(
        rows=rows,
        gt_total=gt_total,
        timelines=timelines,
        bytetrack_classes=bytetrack_classes,
        figures_dir=reports_dir / "figures",
    )

    # Build Markdown Count Report
    bt = next((r for r in rows if r["tracker"] == "bytetrack"), rows[0])
    overcount_factor = naive_sum / max(1, gt_total)
    md_lines = [
        "# System vs Manual Count Evaluation Report",
        "",
        f"- **Test Video:** `{video_path.name}` ({gt.get('description', 'Public benchmark clip')})",
        f"- **Frames Evaluated:** `{summaries['bytetrack']['processed_frames']}` frames "
        f"({summaries['bytetrack']['video']['duration_sec']}s @ {summaries['bytetrack']['video']['fps']:.2f} FPS, "
        f"{summaries['bytetrack']['video']['width']}x{summaries['bytetrack']['video']['height']})",
        f"- **Detector:** `{base_cfg.model.weights}` (conf ≥ {base_cfg.model.confidence}, IoU = {base_cfg.model.iou})",
        f"- **Target Classes:** `{base_cfg.model.classes}`",
        f"- **Counting Line (normalized):** `{list(base_cfg.counter.line_start)}` → `{list(base_cfg.counter.line_end)}`",
        f"- **Manual Audit Method:** {gt.get('audit_method', 'Frame-by-frame visual inspection of sampled contact sheets')}",
        "",
        "## 1. Ground-Truth vs System Count Comparison",
        "",
        "| Method | IN | OUT | Total Count | Manual GT | Error | Abs Error | Count Accuracy | Confirmed IDs | Raw IDs | Avg FPS |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['method']} | {r['count_in']} | {r['count_out']} | **{r['total_crossed']}** | "
            f"{r['manual_gt']} | {r['error']:+d} | {r['abs_error']} | **{r['accuracy_pct']:.1f}%** | "
            f"{r['unique_confirmed_ids']} | {r['raw_seen_ids']} | {r['avg_fps']:.2f} |"
        )

    md_lines += [
        "",
        f"> **Key Finding:** Naive per-frame object detection produced **{naive_sum:,}** raw detections "
        f"(**{overcount_factor:.1f}×** over-counting vs manual GT = **{gt_total}**), proving why tracking + "
        f"tripwire deduplication is essential. **YOLOv8n + ByteTrack** achieved **{bt['accuracy_pct']:.1f}%** "
        f"counting accuracy (error: `{bt['error']:+d}`).",
        "",
        "## 2. Directional Breakdown (Manual GT vs ByteTrack)",
        "",
        "| Direction | Manual GT | ByteTrack | Error |",
        "| :--- | :---: | :---: | :---: |",
        f"| IN / DOWN | {gt_in} | {bt['count_in']} | {bt['count_in'] - gt_in:+d} |",
        f"| OUT / UP | {gt_out} | {bt['count_out']} | {bt['count_out'] - gt_out:+d} |",
        f"| **TOTAL** | **{gt_total}** | **{bt['total_crossed']}** | **{bt['error']:+d}** |",
        "",
        "## 3. Per-Class Crossing Breakdown (ByteTrack)",
        "",
        "| Class | Crossed Count |",
        "| :--- | :---: |",
    ]
    for cname, cnt in sorted(bytetrack_classes.items()):
        md_lines.append(f"| {cname} | {cnt} |")

    if gt.get("notes"):
        md_lines += ["", "## 4. Manual Audit Notes", ""]
        for note in gt["notes"]:
            md_lines.append(f"- {note}")

    md_lines += [
        "",
        "## 5. Generated Visual Evidence",
        "",
        "![Count Comparison](figures/count_comparison.png)",
        "",
        "![Cumulative Crossings](figures/cumulative_counts.png)",
        "",
        "![Class and ID Stability](figures/class_and_stability.png)",
        "",
    ]

    report_md = reports_dir / "count_report.md"
    report_md.write_text("\n".join(md_lines), encoding="utf-8")

    payload = {
        "video": str(video_path),
        "ground_truth": gt,
        "comparison": rows,
        "bytetrack_class_counts": bytetrack_classes,
        "figures": [str(p) for p in figures],
    }
    (reports_dir / "benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved count report: {report_md}")
    print(f"Saved comparison CSV: {comp_csv}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate tracking pipeline against manual ground truth.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--gt", required=True, help="Path to manual ground-truth JSON.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--trackers", nargs="+", default=["bytetrack", "sort"])
    parser.add_argument("--save-video", default="outputs/annotated_bytetrack.mp4")
    args = parser.parse_args()

    run_evaluation(
        video_path=Path(args.video),
        ground_truth_path=Path(args.gt),
        config_path=Path(args.config),
        reports_dir=Path(args.reports_dir),
        trackers=args.trackers,
        save_bytetrack_video=Path(args.save_video) if args.save_video else None,
    )


if __name__ == "__main__":
    main()
