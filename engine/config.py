from __future__ import annotations

import configparser
import os
from dataclasses import dataclass
from pathlib import Path


def _default_recognition_workers() -> int:
    # Ryzen 5 5500 has 6 physical cores / 12 logical threads. Prefer physical
    # cores by default and cap the pool to avoid excessive context switching.
    logical = os.cpu_count() or 8
    return max(1, min(16, logical))


@dataclass(frozen=True)
class VisionConfig:
    # Capture cadence; capture and recognition now run on separate threads.
    capture_interval_ms: int = 16
    processing_width: int = 1100
    min_card_area: int = 1800
    max_candidates: int = 32
    min_confidence: float = 0.60
    recognition_workers: int = _default_recognition_workers()
    show_confidence: bool = True
    show_boxes: bool = True
    debug_directory: str = "debug"


def load_config(path: Path) -> VisionConfig:
    parser = configparser.ConfigParser()
    if path.exists():
        parser.read(path, encoding="utf-8")

    screen = parser["screen"] if parser.has_section("screen") else {}
    overlay = parser["overlay"] if parser.has_section("overlay") else {}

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
        recognition_workers=get_int(
            screen, "recognition_workers", _default_recognition_workers(), 1, 16
        ),
        show_confidence=get_bool(overlay, "show_confidence", True),
        show_boxes=get_bool(overlay, "show_boxes", True),
        debug_directory=str(overlay.get("debug_directory", "debug")),
    )
