"""Anti-double-counting virtual tripwire and unique-object counter."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .config import COCO_CLASSES, CounterConfig


@dataclass
class CrossingEvent:
    frame_idx: int
    timestamp_sec: float
    track_id: int
    class_id: int
    class_name: str
    direction: str  # "in" (positive side transition) or "out" (negative)
    anchor_x: float
    anchor_y: float
    confidence: float


class ObjectCounter:
    """Counts tracked objects strictly once using tripwire crossing and/or unique IDs.

    Anti-double-counting guarantees:
    1. Each track must be observed for at least `min_track_age` frames before counting.
    2. Signed perpendicular distance to the tripwire applies a hysteresis deadband
       (`min_line_offset_px`) so bounding-box jitter along the line cannot oscillate sides.
    3. Segment projection (`-0.05 <= t <= 1.05`) ensures objects passing outside a
       partial tripwire are ignored.
    4. Each `track_id` is stored in `counted_ids` so it can be counted AT MOST ONCE across
       the entire video (never double-counted on oscillation or reverse jitter).
    """

    def __init__(
        self,
        config: CounterConfig,
        frame_width: int,
        frame_height: int,
        fps: float,
    ) -> None:
        self.config = config
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.fps = fps if fps > 0 else 30.0

        self.line_p1 = (
            float(config.line_start[0] * frame_width),
            float(config.line_start[1] * frame_height),
        )
        self.line_p2 = (
            float(config.line_end[0] * frame_width),
            float(config.line_end[1] * frame_height),
        )
        dx = self.line_p2[0] - self.line_p1[0]
        dy = self.line_p2[1] - self.line_p1[1]
        self._line_len = float(np.hypot(dx, dy))
        if self._line_len < 1e-6:
            raise ValueError("Tripwire line_start and line_end must be distinct points.")
        self._line_ux = dx / self._line_len
        self._line_uy = dy / self._line_len

        # Track state
        self.track_ages: Dict[int, int] = defaultdict(int)
        self.track_classes: Dict[int, int] = {}
        self.last_stable_side: Dict[int, int] = {}  # -1 or +1
        self.last_anchor: Dict[int, Tuple[float, float]] = {}

        # Deduplicated counting sets
        self.counted_ids: Set[int] = set()
        self.counted_in_ids: Set[int] = set()
        self.counted_out_ids: Set[int] = set()
        self.confirmed_unique_ids: Set[int] = set()
        self.all_seen_ids: Set[int] = set()

        # Breakdowns and logs
        self.class_counts_in: Dict[str, int] = defaultdict(int)
        self.class_counts_out: Dict[str, int] = defaultdict(int)
        self.class_counts_unique: Dict[str, int] = defaultdict(int)
        self.events: List[CrossingEvent] = []
        self.timeline: List[dict] = []
        self.recently_counted: Dict[int, int] = {}  # track_id -> frame_idx

    def _compute_anchor(self, xyxy: np.ndarray) -> Tuple[float, float]:
        x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
        cx = 0.5 * (x1 + x2)
        if self.config.anchor == "bottom_center":
            return (cx, y2)
        return (cx, 0.5 * (y1 + y2))

    def _signed_distance_and_proj(self, px: float, py: float) -> Tuple[float, float]:
        """Return signed perpendicular distance (px) and normalized projection t along line."""
        vx = px - self.line_p1[0]
        vy = py - self.line_p1[1]
        # 2D cross product gives signed perpendicular distance (positive on one side)
        signed_dist = self._line_ux * vy - self._line_uy * vx
        proj_t = (vx * self._line_ux + vy * self._line_uy) / self._line_len
        return signed_dist, proj_t

    @property
    def total_in(self) -> int:
        return len(self.counted_in_ids)

    @property
    def total_out(self) -> int:
        return len(self.counted_out_ids)

    @property
    def total_line_crossings(self) -> int:
        return len(self.counted_ids)

    @property
    def total_unique_confirmed(self) -> int:
        return len(self.confirmed_unique_ids)

    @property
    def primary_count(self) -> int:
        return self.total_unique_confirmed if self.config.mode == "unique" else self.total_line_crossings

    def update(
        self,
        frame_idx: int,
        xyxy: np.ndarray,
        tracker_ids: np.ndarray,
        class_ids: np.ndarray,
        confidences: Optional[np.ndarray] = None,
    ) -> List[CrossingEvent]:
        """Update counter state for one frame and return newly triggered crossing events."""
        new_events: List[CrossingEvent] = []
        timestamp_sec = frame_idx / self.fps
        confs = (
            confidences
            if confidences is not None and len(confidences) == len(tracker_ids)
            else np.ones(len(tracker_ids), dtype=np.float32)
        )

        active_count = len(tracker_ids)
        for i in range(active_count):
            tid = int(tracker_ids[i])
            cid = int(class_ids[i])
            conf = float(confs[i])
            cname = COCO_CLASSES.get(cid, f"class_{cid}")

            self.all_seen_ids.add(tid)
            self.track_ages[tid] += 1
            self.track_classes[tid] = cid

            if (
                self.track_ages[tid] >= self.config.min_track_age
                and tid not in self.confirmed_unique_ids
            ):
                self.confirmed_unique_ids.add(tid)
                self.class_counts_unique[cname] += 1

            anchor = self._compute_anchor(xyxy[i])
            signed_dist, proj_t = self._signed_distance_and_proj(anchor[0], anchor[1])
            self.last_anchor[tid] = anchor

            # Only assign stable side when clearly outside the hysteresis deadband
            stable_side: Optional[int] = None
            if signed_dist >= self.config.min_line_offset_px:
                stable_side = 1
            elif signed_dist <= -self.config.min_line_offset_px:
                stable_side = -1

            if stable_side is None:
                continue

            prev_side = self.last_stable_side.get(tid)
            self.last_stable_side[tid] = stable_side

            if (
                prev_side is not None
                and prev_side != stable_side
                and -0.05 <= proj_t <= 1.05
                and self.track_ages[tid] >= self.config.min_track_age
                and tid not in self.counted_ids
            ):
                direction = "in" if (prev_side == -1 and stable_side == 1) else "out"
                self.counted_ids.add(tid)
                self.recently_counted[tid] = frame_idx
                if direction == "in":
                    self.counted_in_ids.add(tid)
                    self.class_counts_in[cname] += 1
                else:
                    self.counted_out_ids.add(tid)
                    self.class_counts_out[cname] += 1

                ev = CrossingEvent(
                    frame_idx=frame_idx,
                    timestamp_sec=round(timestamp_sec, 3),
                    track_id=tid,
                    class_id=cid,
                    class_name=cname,
                    direction=direction,
                    anchor_x=round(anchor[0], 1),
                    anchor_y=round(anchor[1], 1),
                    confidence=round(conf, 3),
                )
                self.events.append(ev)
                new_events.append(ev)

        self.timeline.append(
            {
                "frame": frame_idx,
                "timestamp_sec": round(timestamp_sec, 3),
                "active_objects": active_count,
                "count_in": self.total_in,
                "count_out": self.total_out,
                "total_crossed": self.total_line_crossings,
                "unique_confirmed": self.total_unique_confirmed,
            }
        )
        return new_events

    def summary(self) -> dict:
        class_total_crossed: Dict[str, int] = defaultdict(int)
        for k, v in self.class_counts_in.items():
            class_total_crossed[k] += v
        for k, v in self.class_counts_out.items():
            class_total_crossed[k] += v

        return {
            "mode": self.config.mode,
            "total_crossed": self.total_line_crossings,
            "count_in": self.total_in,
            "count_out": self.total_out,
            "unique_confirmed_ids": self.total_unique_confirmed,
            "raw_seen_ids": len(self.all_seen_ids),
            "class_counts_crossed": dict(sorted(class_total_crossed.items())),
            "class_counts_in": dict(sorted(self.class_counts_in.items())),
            "class_counts_out": dict(sorted(self.class_counts_out.items())),
            "class_counts_unique": dict(sorted(self.class_counts_unique.items())),
            "line_start_px": [round(self.line_p1[0], 1), round(self.line_p1[1], 1)],
            "line_end_px": [round(self.line_p2[0], 1), round(self.line_p2[1], 1)],
            "events_count": len(self.events),
        }
