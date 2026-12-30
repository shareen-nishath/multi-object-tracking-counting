"""Video metadata reader and browser-compatible H.264 MP4 writer."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass
class VideoMetadata:
    path: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float


def get_video_metadata(video_path: str | Path) -> VideoMetadata:
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    duration = total_frames / fps if fps > 0 else 0.0
    return VideoMetadata(
        path=str(path),
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        duration_sec=round(duration, 2),
    )


class VideoWriter:
    """Writes annotated BGR frames to MP4 using PyAV H.264 (preferred) or OpenCV mp4v."""

    def __init__(
        self,
        output_path: str | Path,
        width: int,
        height: int,
        fps: float,
        codec: str = "h264",
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        # Ensure even dimensions for YUV420p H.264 encoders
        self.width = width - (width % 2)
        self.height = height - (height % 2)
        self.fps = fps if fps > 0 else 30.0
        self.backend = "opencv_mp4v"

        self._av_container = None
        self._av_stream = None
        self._cv_writer: Optional[cv2.VideoWriter] = None

        if codec.lower() == "h264":
            try:
                import av

                container = av.open(str(self.output_path), mode="w")
                stream = container.add_stream("libx264", rate=Fraction(round(self.fps * 1000), 1000))
                stream.width = self.width
                stream.height = self.height
                stream.pix_fmt = "yuv420p"
                stream.options = {"crf": "23", "preset": "fast", "movflags": "+faststart"}
                self._av_container = container
                self._av_stream = stream
                self.backend = "pyav_libx264"
            except Exception:
                self._av_container = None
                self._av_stream = None

        if self._av_container is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(
                str(self.output_path), fourcc, self.fps, (self.width, self.height)
            )
            if not self._cv_writer.isOpened():
                raise RuntimeError(f"Could not open video writer for {self.output_path}")

    def write(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        if w != self.width or h != self.height:
            frame_bgr = frame_bgr[: self.height, : self.width]

        if self._av_container is not None and self._av_stream is not None:
            import av

            av_frame = av.VideoFrame.from_ndarray(frame_bgr, format="bgr24")
            for packet in self._av_stream.encode(av_frame):
                self._av_container.mux(packet)
        elif self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)

    def close(self) -> None:
        if self._av_container is not None and self._av_stream is not None:
            for packet in self._av_stream.encode():
                self._av_container.mux(packet)
            self._av_container.close()
            self._av_container = None
            self._av_stream = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
