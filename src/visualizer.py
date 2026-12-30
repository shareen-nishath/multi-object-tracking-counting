"""OpenCV visual overlay renderer for tracked objects, trails, tripwire, and live HUD."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Deque, Dict, Tuple

import cv2
import numpy as np

from .config import COCO_CLASSES, CounterConfig, VideoConfig
from .counter import ObjectCounter

# Distinct high-contrast BGR palette for track IDs
_PALETTE_BGR = [
    (255, 191, 0),    # Sky blue
    (80, 200, 120),   # Emerald
    (60, 120, 255),   # Coral orange
    (220, 100, 240),  # Magenta pink
    (50, 220, 245),   # Amber gold
    (245, 140, 80),   # Cornflower
    (130, 230, 80),   # Lime
    (180, 110, 255),  # Rose violet
    (240, 210, 70),   # Aqua cyan
    (90, 175, 255),   # Tangerine
]


def _color_for_id(track_id: int) -> Tuple[int, int, int]:
    return _PALETTE_BGR[int(track_id) % len(_PALETTE_BGR)]


class FrameVisualizer:
    """Draws clean, presentation-ready tracking annotations on video frames."""

    def __init__(self, video_cfg: VideoConfig, counter_cfg: CounterConfig) -> None:
        self.video_cfg = video_cfg
        self.counter_cfg = counter_cfg
        self._trails: Dict[int, Deque[Tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=max(2, video_cfg.trail_length))
        )

    def reset(self) -> None:
        self._trails.clear()

    def _draw_tripwire(
        self,
        frame: np.ndarray,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        flash: bool,
    ) -> None:
        pt1 = (int(round(p1[0])), int(round(p1[1])))
        pt2 = (int(round(p2[0])), int(round(p2[1])))
        line_color = (90, 255, 140) if flash else (0, 215, 255)

        # Soft glow behind line
        overlay = frame.copy()
        cv2.line(overlay, pt1, pt2, line_color, 10 if flash else 7, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

        # Crisp foreground line + endpoints
        cv2.line(frame, pt1, pt2, line_color, 3, cv2.LINE_AA)
        cv2.circle(frame, pt1, 7, line_color, -1, cv2.LINE_AA)
        cv2.circle(frame, pt2, 7, line_color, -1, cv2.LINE_AA)
        cv2.circle(frame, pt1, 7, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.circle(frame, pt2, 7, (20, 20, 20), 2, cv2.LINE_AA)

        # Perpendicular direction indicator arrow near center
        mx = int(round(0.5 * (pt1[0] + pt2[0])))
        my = int(round(0.5 * (pt1[1] + pt2[1])))
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = max(1e-6, float(np.hypot(dx, dy)))
        # Normal matching counter's positive side (ux * vy - uy * vx > 0 -> (-uy, ux))
        nx, ny = -dy / length, dx / length
        arrow_end = (int(round(mx + nx * 28)), int(round(my + ny * 28)))
        cv2.arrowedLine(frame, (mx, my), arrow_end, (90, 255, 140), 2, cv2.LINE_AA, tipLength=0.35)

        label = "COUNTING LINE"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        lx = max(10, pt1[0] + 10)
        ly = max(th + 10, pt1[1] - 10)
        cv2.rectangle(frame, (lx - 5, ly - th - 5), (lx + tw + 5, ly + 5), (20, 24, 30), -1)
        cv2.putText(frame, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.52, line_color, 1, cv2.LINE_AA)

    def _draw_hud(
        self,
        frame: np.ndarray,
        counter: ObjectCounter,
        active_count: int,
        fps: float,
        frame_idx: int,
        tracker_name: str,
    ) -> None:
        h, w = frame.shape[:2]
        panel_w = min(315, max(240, int(w * 0.28)))
        panel_h = 150
        x0, y0 = 16, 16

        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (18, 22, 28), -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
        cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), (65, 80, 100), 1)

        # Header accent bar
        cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + 28), (35, 130, 246), -1)
        cv2.putText(
            frame,
            f"MOT COUNTER  |  {tracker_name.upper()}",
            (x0 + 10, y0 + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # Main KPIs
        cv2.putText(
            frame,
            f"TOTAL CROSSED: {counter.total_line_crossings}",
            (x0 + 12, y0 + 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            (90, 255, 150),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"IN: {counter.total_in}    OUT: {counter.total_out}",
            (x0 + 12, y0 + 84),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Active: {active_count}   Unique IDs: {counter.total_unique_confirmed}",
            (x0 + 12, y0 + 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (190, 200, 212),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Frame: {frame_idx}   Proc FPS: {fps:.1f}",
            (x0 + 12, y0 + 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (150, 165, 182),
            1,
            cv2.LINE_AA,
        )

    def annotate(
        self,
        frame_bgr: np.ndarray,
        xyxy: np.ndarray,
        tracker_ids: np.ndarray,
        class_ids: np.ndarray,
        confidences: np.ndarray,
        counter: ObjectCounter,
        frame_idx: int,
        proc_fps: float,
        tracker_name: str,
        just_crossed: bool = False,
    ) -> np.ndarray:
        canvas = frame_bgr.copy()

        # Tripwire line first so boxes draw cleanly above it
        if self.counter_cfg.mode == "line":
            self._draw_tripwire(canvas, counter.line_p1, counter.line_p2, flash=just_crossed)

        for i in range(len(tracker_ids)):
            tid = int(tracker_ids[i])
            cid = int(class_ids[i])
            conf = float(confidences[i]) if i < len(confidences) else 1.0
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy[i]]

            is_counted = tid in counter.counted_ids
            recently_flash = (
                tid in counter.recently_counted
                and (frame_idx - counter.recently_counted[tid]) <= 10
            )
            color = (90, 255, 140) if recently_flash else _color_for_id(tid)
            thickness = 3 if recently_flash else 2

            # Compute anchor point for trail
            cx = int(round(0.5 * (x1 + x2)))
            ay = y2 if self.counter_cfg.anchor == "bottom_center" else int(round(0.5 * (y1 + y2)))
            self._trails[tid].append((cx, ay))

            # Motion trail
            if self.video_cfg.show_trails and len(self._trails[tid]) > 1:
                pts = list(self._trails[tid])
                for j in range(1, len(pts)):
                    alpha = j / len(pts)
                    trail_thick = max(1, int(round(1 + 2.5 * alpha)))
                    cv2.line(canvas, pts[j - 1], pts[j], color, trail_thick, cv2.LINE_AA)

            # Bounding box & anchor dot
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
            cv2.circle(canvas, (cx, ay), 4, color, -1, cv2.LINE_AA)

            # Label pill
            cname = COCO_CLASSES.get(cid, f"id{cid}")
            mark = " [OK]" if is_counted else ""
            if self.video_cfg.show_confidence:
                label = f"#{tid} {cname} {conf:.2f}{mark}"
            else:
                label = f"#{tid} {cname}{mark}"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ly_top = max(0, y1 - th - 10)
            cv2.rectangle(canvas, (x1, ly_top), (x1 + tw + 10, ly_top + th + 8), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 5, ly_top + th + 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (15, 18, 22),
                1,
                cv2.LINE_AA,
            )

        if self.video_cfg.show_hud:
            self._draw_hud(
                canvas,
                counter=counter,
                active_count=len(tracker_ids),
                fps=proc_fps,
                frame_idx=frame_idx,
                tracker_name=tracker_name,
            )

        return canvas
