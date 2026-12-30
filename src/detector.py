"""YOLOv8 object detector wrapper returning Supervision Detections."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np
import supervision as sv
import yaml

from .config import ModelConfig, TrackerConfig


def _configure_ultralytics_dir() -> None:
    """Point Ultralytics config cache to a writable local directory."""
    if "YOLO_CONFIG_DIR" not in os.environ:
        local_cfg = Path(__file__).resolve().parent.parent / ".ultralytics"
        try:
            local_cfg.mkdir(parents=True, exist_ok=True)
            os.environ["YOLO_CONFIG_DIR"] = str(local_cfg)
        except OSError:
            pass


class YOLODetector:
    """Thin wrapper around Ultralytics YOLO for per-frame detection and optional BoT-SORT tracking."""

    def __init__(self, config: ModelConfig) -> None:
        _configure_ultralytics_dir()
        import torch
        from ultralytics import YOLO

        self.config = config
        if config.device == "auto":
            self.device = "0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = config.device

        self.model = YOLO(config.weights)
        self.classes: Optional[List[int]] = list(config.classes) if config.classes else None

    def detect(self, frame_bgr: np.ndarray) -> sv.Detections:
        """Run object detection on a single BGR frame."""
        results = self.model.predict(
            source=frame_bgr,
            conf=self.config.confidence,
            iou=self.config.iou,
            imgsz=self.config.imgsz,
            classes=self.classes,
            device=self.device,
            verbose=False,
        )
        return sv.Detections.from_ultralytics(results[0])

    def reset_tracker(self) -> None:
        """Reset Ultralytics internal tracker state between videos/runs."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None:
            if hasattr(predictor, "trackers"):
                predictor.trackers = []
            if hasattr(predictor, "_track_id_reset"):
                predictor._track_id_reset = True
            # Force clean predictor rebuild on next track() call
            self.model.predictor = None

    def write_tracker_yaml(self, tracker_cfg: TrackerConfig) -> str:
        """Materialize a temporary Ultralytics tracker YAML from TrackerConfig."""
        ttype = tracker_cfg.type.lower().strip()
        payload = {
            "tracker_type": ttype,
            "track_high_thresh": float(tracker_cfg.track_activation_threshold),
            "track_low_thresh": 0.10,
            "new_track_thresh": float(tracker_cfg.track_activation_threshold),
            "track_buffer": int(tracker_cfg.lost_track_buffer),
            "match_thresh": float(tracker_cfg.minimum_matching_threshold),
            "fuse_score": True,
        }
        if ttype == "botsort":
            payload.update(
                {
                    "gmc_method": "sparseOptFlow",
                    "proximity_thresh": 0.5,
                    "appearance_thresh": 0.8,
                    "with_reid": False,
                    "model": "auto",
                }
            )
        tmp_dir = Path(tempfile.gettempdir()) / "mot_counter_trackers"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        yaml_path = tmp_dir / f"{ttype}_config.yaml"
        yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        return str(yaml_path)

    def detect_and_track_ultralytics(
        self, frame_bgr: np.ndarray, tracker_yaml: str = "bytetrack.yaml"
    ) -> tuple[sv.Detections, int]:
        """Run Ultralytics fused detect+track (ByteTrack or BoT-SORT).

        Uses a low detector floor (0.10) so ByteTrack's second-stage BYTE association
        can genuinely recover partially occluded objects.

        Returns:
            (tracked_detections, raw_count_above_model_conf)
        """
        det_floor = min(0.10, float(self.config.confidence))
        results = self.model.track(
            source=frame_bgr,
            conf=det_floor,
            iou=self.config.iou,
            imgsz=self.config.imgsz,
            classes=self.classes,
            device=self.device,
            tracker=tracker_yaml,
            persist=True,
            verbose=False,
        )
        res = results[0]
        raw_above_conf = 0
        if res.boxes is not None and res.boxes.conf is not None:
            raw_above_conf = int((res.boxes.conf >= float(self.config.confidence)).sum().item())

        dets = sv.Detections.from_ultralytics(res)
        if dets.tracker_id is None:
            return sv.Detections.empty(), raw_above_conf
        return dets, raw_above_conf
