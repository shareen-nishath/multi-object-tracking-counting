"""End-to-end detect -> track -> count -> annotate video pipeline."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import pandas as pd

from .config import PipelineConfig
from .counter import ObjectCounter
from .detector import YOLODetector
from .tracker import ObjectTracker
from .video_io import VideoMetadata, VideoWriter, get_video_metadata
from .visualizer import FrameVisualizer

ProgressCallback = Callable[[int, int, np.ndarray, dict], None]


@dataclass
class PipelineResult:
    summary: dict
    events_df: pd.DataFrame
    timeline_df: pd.DataFrame
    output_video_path: Optional[str]
    metadata: VideoMetadata


class TrackingPipeline:
    """Runs YOLOv8 detection, multi-object tracking, anti-double-count tripwire, and annotation."""

    def __init__(self, config: PipelineConfig, detector: Optional[YOLODetector] = None) -> None:
        self.config = config
        self.detector = detector or YOLODetector(config.model)

    def run(
        self,
        video_path: str | Path,
        output_video_path: Optional[str | Path] = None,
        output_json_path: Optional[str | Path] = None,
        output_events_csv: Optional[str | Path] = None,
        save_video: bool = True,
        progress_callback: Optional[ProgressCallback] = None,
        callback_every: int = 5,
    ) -> PipelineResult:
        meta = get_video_metadata(video_path)
        effective_fps = meta.fps / max(1, self.config.video.frame_stride)

        tracker = ObjectTracker(self.config.tracker, frame_rate=effective_fps)
        counter = ObjectCounter(
            self.config.counter,
            frame_width=meta.width,
            frame_height=meta.height,
            fps=meta.fps,
        )
        visualizer = FrameVisualizer(self.config.video, self.config.counter)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        writer: Optional[VideoWriter] = None
        if save_video and output_video_path is not None:
            writer = VideoWriter(
                output_video_path,
                width=meta.width,
                height=meta.height,
                fps=effective_fps,
                codec=self.config.video.codec,
            )

        total_target = meta.total_frames
        if self.config.video.max_frames > 0:
            total_target = min(total_target, self.config.video.max_frames)

        stride = max(1, self.config.video.frame_stride)
        use_ultra_tracker = tracker.uses_ultralytics_tracker
        tracker_yaml = None
        if use_ultra_tracker:
            self.detector.reset_tracker()
            tracker_yaml = self.detector.write_tracker_yaml(self.config.tracker)

        frame_idx = 0
        processed_frames = 0
        total_raw_detections = 0
        start_time = time.perf_counter()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if self.config.video.max_frames > 0 and frame_idx >= self.config.video.max_frames:
                    break

                if frame_idx % stride == 0:
                    if use_ultra_tracker and tracker_yaml is not None:
                        tracked, raw_n = self.detector.detect_and_track_ultralytics(
                            frame, tracker_yaml
                        )
                        total_raw_detections += raw_n
                    else:
                        detections = self.detector.detect(frame)
                        total_raw_detections += len(detections)
                        tracked = tracker.update(detections)

                    if len(tracked) > 0 and tracked.tracker_id is not None:
                        xyxy = tracked.xyxy
                        tracker_ids = tracked.tracker_id.astype(np.int32)
                        class_ids = (
                            tracked.class_id.astype(np.int32)
                            if tracked.class_id is not None
                            else np.zeros(len(tracked), dtype=np.int32)
                        )
                        confs = (
                            tracked.confidence.astype(np.float32)
                            if tracked.confidence is not None
                            else np.ones(len(tracked), dtype=np.float32)
                        )
                    else:
                        xyxy = np.empty((0, 4), dtype=np.float32)
                        tracker_ids = np.empty((0,), dtype=np.int32)
                        class_ids = np.empty((0,), dtype=np.int32)
                        confs = np.empty((0,), dtype=np.float32)

                    new_events = counter.update(frame_idx, xyxy, tracker_ids, class_ids, confs)
                    processed_frames += 1
                    elapsed = max(1e-6, time.perf_counter() - start_time)
                    proc_fps = processed_frames / elapsed

                    need_frame = (writer is not None) or (
                        progress_callback is not None
                        and (processed_frames % max(1, callback_every) == 0 or processed_frames == 1)
                    )
                    if need_frame:
                        annotated = visualizer.annotate(
                            frame_bgr=frame,
                            xyxy=xyxy,
                            tracker_ids=tracker_ids,
                            class_ids=class_ids,
                            confidences=confs,
                            counter=counter,
                            frame_idx=frame_idx,
                            proc_fps=proc_fps,
                            tracker_name=self.config.tracker.type,
                            just_crossed=bool(new_events),
                        )
                        if writer is not None:
                            writer.write(annotated)
                        if progress_callback is not None and (
                            processed_frames % max(1, callback_every) == 0
                            or processed_frames == 1
                        ):
                            progress_callback(
                                frame_idx + 1,
                                max(1, total_target),
                                annotated,
                                {
                                    "total_crossed": counter.total_line_crossings,
                                    "count_in": counter.total_in,
                                    "count_out": counter.total_out,
                                    "active_objects": len(tracker_ids),
                                    "unique_confirmed": counter.total_unique_confirmed,
                                    "proc_fps": round(proc_fps, 2),
                                },
                            )

                frame_idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.close()

        elapsed_total = max(1e-6, time.perf_counter() - start_time)
        events_df = pd.DataFrame([asdict(e) for e in counter.events])
        timeline_df = pd.DataFrame(counter.timeline)

        summary = {
            "video": asdict(meta),
            "model": self.config.model.weights,
            "tracker": self.config.tracker.type,
            "confidence_threshold": self.config.model.confidence,
            "classes_filter": list(self.config.model.classes),
            "processed_frames": processed_frames,
            "frame_stride": stride,
            "elapsed_sec": round(elapsed_total, 2),
            "avg_processing_fps": round(processed_frames / elapsed_total, 2),
            "naive_detection_sum": total_raw_detections,
            "video_codec_backend": writer.backend if writer is not None else None,
            "counts": counter.summary(),
        }

        if output_json_path is not None:
            out_json = Path(output_json_path)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if output_events_csv is not None:
            out_csv = Path(output_events_csv)
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            events_df.to_csv(out_csv, index=False)

        return PipelineResult(
            summary=summary,
            events_df=events_df,
            timeline_df=timeline_df,
            output_video_path=str(output_video_path) if (save_video and output_video_path) else None,
            metadata=meta,
        )
