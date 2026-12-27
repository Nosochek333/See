from __future__ import annotations

import configparser
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VisionConfig:
    # Screen capture cadence; recognition runs through a bounded three-stage pipeline.
    capture_interval_ms: int = 16
    processing_width: int = 1100
    min_card_area: int = 1800
    max_candidates: int = 32
    min_confidence: float = 0.60
    # Full card/rank/suit recognition cadence; contour tracking runs on each captured frame.
    recognition_interval_ms: int = 200
    # Worker groups run prepare -> geometry -> recognition concurrently.
    pipeline_workers_per_stage: int = 2
    pipeline_queue_size: int = 2
    # Shared pool for parallel contour extraction and OCR feature jobs.
    recognition_workers: int = 4
    show_confidence: bool = True
    show_boxes: bool = True
    debug_directory: str = "debug"
    advisor_enabled: bool = False


def load_config(path: Path) -> VisionConfig:
    parser = configparser.ConfigParser()
    if path.exists():
        parser.read(path, encoding="utf-8")

    screen = parser["screen"] if parser.has_section("screen") else {}
    overlay = parser["overlay"] if parser.has_section("overlay") else {}
    advisor = parser["advisor"] if parser.has_section("advisor") else {}

    def get_int(section, key: str, default: int, low: int, high: int) -> int:
        try:
            value = int(section.get(key, default))
        except (TypeError, ValueError):
            value = default
        return max(low, min(high, value))

    def get_float(section, key: str, default: float, low: float, high: float) -> float:
        try:
            value = float(section.get(key, default))
        except (TypeError, ValueError):
            value = default
        return max(low, min(high, value))

    def get_bool(section, key: str, default: bool) -> bool:
        value = str(section.get(key, str(default))).strip().lower()
        return value in {"1", "true", "yes", "on"}

    return VisionConfig(
        capture_interval_ms=get_int(screen, "capture_interval_ms", 16, 5, 2000),
        processing_width=get_int(screen, "processing_width", 1100, 480, 1920),
        min_card_area=get_int(screen, "min_card_area", 1800, 150, 100000),
        max_candidates=get_int(screen, "max_candidates", 32, 1, 100),
        min_confidence=get_float(screen, "min_confidence", 0.60, 0.05, 0.95),
        recognition_interval_ms=get_int(screen, "recognition_interval_ms", 200, 50, 1000),
        pipeline_workers_per_stage=get_int(
            screen, "pipeline_workers_per_stage", 2, 1, 4
        ),
        pipeline_queue_size=get_int(screen, "pipeline_queue_size", 2, 1, 4),
        recognition_workers=get_int(screen, "recognition_workers", 4, 1, 8),
        show_confidence=get_bool(overlay, "show_confidence", True),
        show_boxes=get_bool(overlay, "show_boxes", True),
        debug_directory=str(overlay.get("debug_directory", "debug")),
        advisor_enabled=get_bool(advisor, "enabled", False),
    )
