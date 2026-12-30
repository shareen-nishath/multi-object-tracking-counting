"""Self-contained SORT (Simple Online and Realtime Tracking) implementation.

Based on Bewley et al., "Simple Online and Realtime Tracking" (ICIP 2016):
- 7-state constant-velocity Kalman filter: [cx, cy, s, r, vx, vy, vs]
- Single-stage IoU association using the Hungarian algorithm (linear_sum_assignment)

Included so the project can quantitatively benchmark single-stage SORT against
two-stage ByteTrack on the exact same YOLO detections.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def _iou_batch(bb_test: np.ndarray, bb_gt: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two sets of [x1, y1, x2, y2] boxes."""
    if len(bb_test) == 0 or len(bb_gt) == 0:
        return np.empty((len(bb_test), len(bb_gt)), dtype=np.float32)

    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    inter = w * h

    area_test = np.maximum(0.0, bb_test[..., 2] - bb_test[..., 0]) * np.maximum(
        0.0, bb_test[..., 3] - bb_test[..., 1]
    )
    area_gt = np.maximum(0.0, bb_gt[..., 2] - bb_gt[..., 0]) * np.maximum(
        0.0, bb_gt[..., 3] - bb_gt[..., 1]
    )
    union = area_test + area_gt - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def _bbox_to_z(bbox: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to [cx, cy, area, aspect_ratio]."""
    w = max(1e-6, float(bbox[2] - bbox[0]))
    h = max(1e-6, float(bbox[3] - bbox[1]))
    cx = float(bbox[0]) + w / 2.0
    cy = float(bbox[1]) + h / 2.0
    s = w * h
    r = w / h
    return np.array([[cx], [cy], [s], [r]], dtype=np.float64)


def _x_to_bbox(x: np.ndarray) -> np.ndarray:
    """Convert Kalman state [cx, cy, area, aspect_ratio, ...] to [x1, y1, x2, y2]."""
    s = max(1e-6, float(x[2, 0]))
    r = max(1e-6, float(x[3, 0]))
    w = np.sqrt(s * r)
    h = s / max(1e-6, w)
    cx = float(x[0, 0])
    cy = float(x[1, 0])
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dtype=np.float32)


class _KalmanBoxTrack:
    """Tracks a single object bounding box with a linear constant-velocity Kalman filter."""

    _next_id = 1

    def __init__(self, bbox: np.ndarray, class_id: int, confidence: float) -> None:
        self.id = _KalmanBoxTrack._next_id
        _KalmanBoxTrack._next_id += 1

        # State transition matrix F (7x7)
        self.F = np.eye(7, dtype=np.float64)
        self.F[0, 4] = 1.0
        self.F[1, 5] = 1.0
        self.F[2, 6] = 1.0

        # Measurement matrix H (4x7)
        self.H = np.zeros((4, 7), dtype=np.float64)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self.H[3, 3] = 1.0

        # Measurement noise R, process noise Q, state covariance P
        self.R = np.diag([1.0, 1.0, 10.0, 10.0]).astype(np.float64)
        self.Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.01, 0.01, 0.0001]).astype(np.float64)
        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 1e4, 1e4, 1e4]).astype(np.float64)

        self.x = np.zeros((7, 1), dtype=np.float64)
        self.x[:4] = _bbox_to_z(bbox)

        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.age = 0
        self.class_id = int(class_id)
        self.confidence = float(confidence)

    @classmethod
    def reset_ids(cls) -> None:
        cls._next_id = 1

    def predict(self) -> np.ndarray:
        if (self.x[6, 0] + self.x[2, 0]) <= 0.0:
            self.x[6, 0] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return _x_to_bbox(self.x)

    def update(self, bbox: np.ndarray, class_id: int, confidence: float) -> None:
        z = _bbox_to_z(bbox)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        I = np.eye(7, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P

        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.class_id = int(class_id)
        self.confidence = float(confidence)

    def get_state(self) -> np.ndarray:
        return _x_to_bbox(self.x)


class SortTracker:
    """Minimal SORT multi-object tracker."""

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.25,
    ) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks: List[_KalmanBoxTrack] = []
        self.frame_count = 0
        _KalmanBoxTrack.reset_ids()

    def reset(self) -> None:
        self.tracks = []
        self.frame_count = 0
        _KalmanBoxTrack.reset_ids()

    def _associate(
        self, detections: np.ndarray, predictions: np.ndarray
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if len(predictions) == 0:
            return [], list(range(len(detections))), []
        if len(detections) == 0:
            return [], [], list(range(len(predictions)))

        iou_matrix = _iou_batch(detections, predictions)
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)

        matched: List[Tuple[int, int]] = []
        unmatched_dets = set(range(len(detections)))
        unmatched_trks = set(range(len(predictions)))

        for d, t in zip(row_ind, col_ind):
            if iou_matrix[d, t] < self.iou_threshold:
                continue
            matched.append((d, t))
            unmatched_dets.discard(d)
            unmatched_trks.discard(t)

        return matched, sorted(unmatched_dets), sorted(unmatched_trks)

    def update(
        self,
        xyxy: np.ndarray,
        class_ids: np.ndarray,
        confidences: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance tracks by one frame.

        Returns:
            Tuple of (xyxy, tracker_ids, class_ids, confidences) for active confirmed tracks.
        """
        self.frame_count += 1

        # Predict new locations of existing tracks
        preds: List[np.ndarray] = []
        to_remove: List[int] = []
        for idx, trk in enumerate(self.tracks):
            pos = trk.predict()
            if np.any(np.isnan(pos)):
                to_remove.append(idx)
            else:
                preds.append(pos)
        for idx in reversed(to_remove):
            self.tracks.pop(idx)

        pred_arr = np.vstack(preds) if preds else np.empty((0, 4), dtype=np.float32)
        det_arr = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)

        matched, unmatched_dets, _ = self._associate(det_arr, pred_arr)

        for d_idx, t_idx in matched:
            self.tracks[t_idx].update(
                det_arr[d_idx], int(class_ids[d_idx]), float(confidences[d_idx])
            )

        for d_idx in unmatched_dets:
            self.tracks.append(
                _KalmanBoxTrack(det_arr[d_idx], int(class_ids[d_idx]), float(confidences[d_idx]))
            )

        out_boxes: List[np.ndarray] = []
        out_ids: List[int] = []
        out_classes: List[int] = []
        out_confs: List[float] = []

        alive_tracks: List[_KalmanBoxTrack] = []
        for trk in self.tracks:
            if trk.time_since_update > self.max_age:
                continue
            alive_tracks.append(trk)
            if trk.time_since_update == 0 and (
                trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits
            ):
                out_boxes.append(trk.get_state())
                out_ids.append(trk.id)
                out_classes.append(trk.class_id)
                out_confs.append(trk.confidence)

        self.tracks = alive_tracks

        if not out_boxes:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.int32),
                np.empty((0,), dtype=np.int32),
                np.empty((0,), dtype=np.float32),
            )

        return (
            np.vstack(out_boxes).astype(np.float32),
            np.asarray(out_ids, dtype=np.int32),
            np.asarray(out_classes, dtype=np.int32),
            np.asarray(out_confs, dtype=np.float32),
        )
