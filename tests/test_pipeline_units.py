"""Unit tests for counter anti-double-counting logic, SORT tracker, and config loading."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from src.config import CounterConfig, PipelineConfig
from src.counter import ObjectCounter
from src.sort_tracker import SortTracker


class TestObjectCounter(unittest.TestCase):
    def _make_counter(self) -> ObjectCounter:
        cfg = CounterConfig(
            mode="line",
            line_start=(0.1, 0.5),
            line_end=(0.9, 0.5),
            anchor="bottom_center",
            min_track_age=3,
            min_line_offset_px=5.0,
        )
        return ObjectCounter(cfg, frame_width=1000, frame_height=600, fps=30.0)

    def test_single_crossing_counted_once(self) -> None:
        counter = self._make_counter()
        # Move track #1 downwards across y=300
        ys = [200, 230, 260, 290, 315, 340, 370]
        for idx, y2 in enumerate(ys):
            box = np.array([[450, y2 - 60, 510, y2]], dtype=np.float32)
            counter.update(idx, box, np.array([1]), np.array([2]), np.array([0.9]))
        self.assertEqual(counter.total_in, 1)
        self.assertEqual(counter.total_out, 0)
        self.assertEqual(counter.total_line_crossings, 1)

    def test_jitter_and_reversal_never_double_counted(self) -> None:
        counter = self._make_counter()
        # Cross down, then oscillate repeatedly across the line y=300
        ys = [220, 240, 260, 320, 280, 325, 275, 330, 270, 340]
        for idx, y2 in enumerate(ys):
            box = np.array([[450, y2 - 50, 510, y2]], dtype=np.float32)
            counter.update(idx, box, np.array([7]), np.array([2]), np.array([0.85]))
        self.assertEqual(counter.total_line_crossings, 1)
        self.assertEqual(len(counter.events), 1)

    def test_outside_segment_ignored(self) -> None:
        counter = self._make_counter()
        # Line spans x in [100, 900]; move object at x=20 (outside segment)
        ys = [220, 240, 260, 330, 360]
        for idx, y2 in enumerate(ys):
            box = np.array([[5, y2 - 50, 35, y2]], dtype=np.float32)
            counter.update(idx, box, np.array([3]), np.array([2]), np.array([0.8]))
        self.assertEqual(counter.total_line_crossings, 0)

    def test_bidirectional_counting(self) -> None:
        counter = self._make_counter()
        # Track 1 goes down (IN), Track 2 goes up (OUT)
        for idx, (y1, y2) in enumerate([(220, 380), (240, 360), (270, 330), (330, 260), (360, 220)]):
            boxes = np.array([[300, y1 - 40, 360, y1], [600, y2 - 40, 660, y2]], dtype=np.float32)
            counter.update(idx, boxes, np.array([10, 20]), np.array([2, 7]), np.array([0.9, 0.88]))
        self.assertEqual(counter.total_in, 1)
        self.assertEqual(counter.total_out, 1)
        self.assertEqual(counter.total_line_crossings, 2)


class TestSortTracker(unittest.TestCase):
    def test_preserves_id_across_linear_motion(self) -> None:
        trk = SortTracker(max_age=10, min_hits=2, iou_threshold=0.25)
        ids_seen = set()
        for step in range(10):
            x1 = 100.0 + step * 8.0
            box = np.array([[x1, 100.0, x1 + 60.0, 180.0]], dtype=np.float32)
            _, tids, _, _ = trk.update(box, np.array([2]), np.array([0.9]))
            for tid in tids:
                ids_seen.add(int(tid))
        self.assertEqual(len(ids_seen), 1)


class TestConfig(unittest.TestCase):
    def test_default_yaml_loads(self) -> None:
        cfg_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
        cfg = PipelineConfig.from_yaml(cfg_path)
        self.assertEqual(cfg.tracker.type, "bytetrack")
        self.assertIn(2, cfg.model.classes)


if __name__ == "__main__":
    unittest.main()
