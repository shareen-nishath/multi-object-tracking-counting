"""Unified multi-object tracker wrapper.

- SORT uses our self-contained Kalman + Hungarian implementation (`src/sort_tracker.py`).
- ByteTrack and BoT-SORT use Ultralytics' native trackers via `YOLODetector.detect_and_track_ultralytics`.
"""

from __future__ import annotations

import numpy as np
import supervision as sv

from .config import TrackerConfig
from .sort_tracker import SortTracker

SUPPORTED_TRACKERS = {"bytetrack", "sort", "botsort"}


class ObjectTracker:
    """Wraps standalone SORT behind a uniform `update()` interface."""

    def __init__(self, config: TrackerConfig, frame_rate: float = 30.0) -> None:
        self.config = config
        self.tracker_type = config.type.lower().strip()
        self.frame_rate = max(1, int(round(frame_rate)))
        self._sort: SortTracker | None = None

        if self.tracker_type not in SUPPORTED_TRACKERS:
            raise ValueError(
                f"Unsupported tracker type '{config.type}'. Choose from {sorted(SUPPORTED_TRACKERS)}."
            )

        if self.tracker_type == "sort":
            self._sort = SortTracker(
                max_age=config.sort_max_age,
                min_hits=config.sort_min_hits,
                iou_threshold=config.sort_iou_threshold,
            )

    @property
    def uses_ultralytics_tracker(self) -> bool:
        return self.tracker_type in {"bytetrack", "botsort"}

    def reset(self) -> None:
        if self._sort is not None:
            self._sort.reset()

    def update(self, detections: sv.Detections) -> sv.Detections:
        """Assign persistent tracker IDs to per-frame detections (used for SORT)."""
        if self.tracker_type != "sort":
            return detections

        assert self._sort is not None
        if len(detections) == 0:
            xyxy, tids, cids, confs = self._sort.update(
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.int32),
                np.empty((0,), dtype=np.float32),
            )
        else:
            class_ids = (
                detections.class_id
                if detections.class_id is not None
                else np.zeros(len(detections), dtype=np.int32)
            )
            confs = (
                detections.confidence
                if detections.confidence is not None
                else np.ones(len(detections), dtype=np.float32)
            )
            xyxy, tids, cids, confs = self._sort.update(
                detections.xyxy, class_ids, confs
            )

        if len(xyxy) == 0:
            return sv.Detections.empty()

        return sv.Detections(
            xyxy=xyxy,
            confidence=confs,
            class_id=cids,
            tracker_id=tids,
        )
