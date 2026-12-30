"""Generate labeled contact-sheet frames with the tripwire line for manual counting audit."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def make_contact_sheets(
    video_path: Path,
    out_dir: Path,
    line_y: float = 0.62,
    line_x_start: float = 0.05,
    line_x_end: float = 0.95,
    step_frames: int = 15,
    max_frames: int = 0,
    cols: int = 3,
    rows: int = 3,
    tile_width: int = 480,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = min(total, max_frames) if max_frames > 0 else total

    tiles: list[np.ndarray] = []
    frame_idx = 0
    while frame_idx < limit:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step_frames == 0:
            h, w = frame.shape[:2]
            p1 = (int(line_x_start * w), int(line_y * h))
            p2 = (int(line_x_end * w), int(line_y * h))
            cv2.line(frame, p1, p2, (0, 220, 255), 5)

            scale = tile_width / float(w)
            tile_h = int(round(h * scale))
            tile = cv2.resize(frame, (tile_width, tile_h))
            label = f"F{frame_idx:04d} ({frame_idx / fps:.2f}s)"
            cv2.rectangle(tile, (6, 6), (175, 34), (15, 18, 22), -1)
            cv2.putText(tile, label, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 180), 2)
            tiles.append(tile)
        frame_idx += 1
    cap.release()

    per_sheet = cols * rows
    saved: list[Path] = []
    for s_idx in range(0, len(tiles), per_sheet):
        chunk = tiles[s_idx : s_idx + per_sheet]
        th, tw = chunk[0].shape[:2]
        sheet = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
        for i, tile in enumerate(chunk):
            r = i // cols
            c = i % cols
            sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
        out_path = out_dir / f"sheet_{s_idx // per_sheet + 1:02d}.jpg"
        cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        saved.append(out_path)
        print(f"Saved contact sheet: {out_path} ({len(chunk)} frames)")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract contact sheets for manual ground-truth audit.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--out-dir", default="outputs/audit_frames")
    parser.add_argument("--line-y", type=float, default=0.62)
    parser.add_argument("--line-x-start", type=float, default=0.05)
    parser.add_argument("--line-x-end", type=float, default=0.95)
    parser.add_argument("--step", type=int, default=15)
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    make_contact_sheets(
        Path(args.video),
        Path(args.out_dir),
        line_y=args.line_y,
        line_x_start=args.line_x_start,
        line_x_end=args.line_x_end,
        step_frames=args.step,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
