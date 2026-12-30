"""Configuration dataclasses and YAML loader for the tracking pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

COCO_CLASSES: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

CLASS_PRESETS: Dict[str, List[int]] = {
    "Vehicles (Car, Motorcycle, Bus, Truck)": [2, 3, 5, 7],
    "People (Person)": [0],
    "People & Vehicles": [0, 1, 2, 3, 5, 7],
}


@dataclass
class ModelConfig:
    weights: str = "yolov8n.pt"
    confidence: float = 0.30
    iou: float = 0.50
    imgsz: int = 640
    device: str = "auto"
    classes: List[int] = field(default_factory=lambda: [2, 3, 5, 7])


@dataclass
class TrackerConfig:
    type: str = "bytetrack"  # "bytetrack", "sort", "botsort"
    track_activation_threshold: float = 0.25
    lost_track_buffer: int = 45
    minimum_matching_threshold: float = 0.80
    minimum_consecutive_frames: int = 2
    sort_max_age: int = 30
    sort_min_hits: int = 3
    sort_iou_threshold: float = 0.25


@dataclass
class CounterConfig:
    mode: str = "line"  # "line" or "unique"
    line_start: Tuple[float, float] = (0.05, 0.62)
    line_end: Tuple[float, float] = (0.95, 0.62)
    anchor: str = "bottom_center"  # "bottom_center" or "center"
    min_track_age: int = 3
    min_line_offset_px: float = 6.0
    positive_label: str = "IN / DOWN"
    negative_label: str = "OUT / UP"


@dataclass
class VideoConfig:
    max_frames: int = 0
    frame_stride: int = 1
    trail_length: int = 25
    show_trails: bool = True
    show_confidence: bool = True
    show_hud: bool = True
    codec: str = "h264"


@dataclass
class PipelineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    counter: CounterConfig = field(default_factory=CounterConfig)
    video: VideoConfig = field(default_factory=VideoConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        model_raw = raw.get("model", {})
        tracker_raw = raw.get("tracker", {})
        counter_raw = raw.get("counter", {})
        video_raw = raw.get("video", {})

        labels = counter_raw.get("count_direction_labels", {})
        counter = CounterConfig(
            mode=counter_raw.get("mode", "line"),
            line_start=tuple(counter_raw.get("line_start", [0.05, 0.62])),
            line_end=tuple(counter_raw.get("line_end", [0.95, 0.62])),
            anchor=counter_raw.get("anchor", "bottom_center"),
            min_track_age=int(counter_raw.get("min_track_age", 3)),
            min_line_offset_px=float(counter_raw.get("min_line_offset_px", 6.0)),
            positive_label=labels.get("positive", "IN / DOWN"),
            negative_label=labels.get("negative", "OUT / UP"),
        )
        return cls(
            model=ModelConfig(**model_raw),
            tracker=TrackerConfig(**tracker_raw),
            counter=counter,
            video=VideoConfig(**video_raw),
        )

    def save_yaml(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")
