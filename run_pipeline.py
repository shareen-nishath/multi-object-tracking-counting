"""CLI entry point to run the Multi-Object Tracking & Counting pipeline on a video."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import PipelineConfig
from src.pipeline import TrackingPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect, track, and count moving objects across a video without double-counting."
    )
    parser.add_argument("--video", type=str, required=True, help="Path to input video file.")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Path to YAML config file."
    )
    parser.add_argument(
        "--output", type=str, default="outputs/annotated_output.mp4", help="Output annotated MP4."
    )
    parser.add_argument(
        "--summary-json", type=str, default="outputs/summary.json", help="Output summary JSON."
    )
    parser.add_argument(
        "--events-csv", type=str, default="outputs/events.csv", help="Output crossing events CSV."
    )
    parser.add_argument(
        "--tracker", type=str, choices=["bytetrack", "sort", "botsort"], default=None
    )
    parser.add_argument("--weights", type=str, default=None, help="YOLO weights (e.g. yolov8n.pt).")
    parser.add_argument("--conf", type=float, default=None, help="Detection confidence threshold.")
    parser.add_argument(
        "--classes",
        type=int,
        nargs="+",
        default=None,
        help="COCO class IDs to track (e.g. 0 for person; 2 3 5 7 for vehicles).",
    )
    parser.add_argument("--line-y", type=float, default=None, help="Horizontal line Y (0.0-1.0).")
    parser.add_argument("--max-frames", type=int, default=None, help="Cap frames (0 = full video).")
    parser.add_argument("--stride", type=int, default=None, help="Process every N-th frame.")
    parser.add_argument("--no-video", action="store_true", help="Skip writing annotated output video.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PipelineConfig.from_yaml(args.config) if Path(args.config).exists() else PipelineConfig()

    if args.tracker:
        cfg.tracker.type = args.tracker
    if args.weights:
        cfg.model.weights = args.weights
    if args.conf is not None:
        cfg.model.confidence = args.conf
    if args.classes is not None:
        cfg.model.classes = args.classes
    if args.line_y is not None:
        cfg.counter.line_start = (cfg.counter.line_start[0], args.line_y)
        cfg.counter.line_end = (cfg.counter.line_end[0], args.line_y)
    if args.max_frames is not None:
        cfg.video.max_frames = args.max_frames
    if args.stride is not None:
        cfg.video.frame_stride = args.stride

    pipeline = TrackingPipeline(cfg)

    def _cli_progress(frame_num: int, total: int, _frame, stats: dict) -> None:
        pct = 100.0 * frame_num / max(1, total)
        print(
            f"[{pct:5.1f}%] Frame {frame_num}/{total} | "
            f"Crossed={stats['total_crossed']} (IN={stats['count_in']}, OUT={stats['count_out']}) | "
            f"Unique={stats['unique_confirmed']} | {stats['proc_fps']:.1f} FPS"
        )

    result = pipeline.run(
        video_path=args.video,
        output_video_path=None if args.no_video else args.output,
        output_json_path=args.summary_json,
        output_events_csv=args.events_csv,
        save_video=not args.no_video,
        progress_callback=_cli_progress,
        callback_every=30,
    )

    print("\n=== PIPELINE SUMMARY ===")
    print(json.dumps(result.summary, indent=2))
    if result.output_video_path:
        print(f"\nAnnotated video saved to: {result.output_video_path}")
    print(f"Summary JSON saved to:    {args.summary_json}")
    print(f"Events CSV saved to:      {args.events_csv}")


if __name__ == "__main__":
    main()
