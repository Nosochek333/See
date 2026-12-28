from __future__ import annotations

import configparser
import json
import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_TRUMP_ROI = (0.03, 0.224, 0.08, 0.392)


@dataclass(frozen=True)
class VisionConfig:
    # Screen capture cadence; recognition runs through a bounded three-stage pipeline.
    capture_interval_ms: int = 16
    processing_width: int = 1100
    min_card_area: int = 1800
    max_candidates: int = 32
    min_confidence: float = 0.60
    # Worker groups run prepare -> geometry -> recognition concurrently.
    pipeline_workers_per_stage: int = 2
    pipeline_queue_size: int = 2
    # Shared pool for parallel contour extraction and OCR feature jobs.
    recognition_workers: int = 4
    show_confidence: bool = True
    show_boxes: bool = True
    debug_directory: str = "debug"
    advisor_enabled: bool = True
    # Normalized rectangles: x1, y1, x2, y2 in the captured frame.
    hand_zone: tuple[float, float, float, float] = (0.08, 0.68, 0.92, 0.95)
    table_zone: tuple[float, float, float, float] = (0.08, 0.28, 0.92, 0.68)
    zones_custom: bool = False
    zones_path: str = "zones.json"
    # Normalized search rectangle for the exposed trump card: x1, y1, x2, y2.
    trump_roi: tuple[float, float, float, float] = DEFAULT_TRUMP_ROI
    trump_roi_legacy_fallback: bool = False


DEFAULT_HAND_ZONE = (0.08, 0.68, 0.92, 0.95)
DEFAULT_TABLE_ZONE = (0.08, 0.28, 0.92, 0.68)


def _normalize_trump_roi(value, default=DEFAULT_TRUMP_ROI):
    """Normalize user-entered corners; accept reversed vertical coordinates."""
    try:
        if len(value) != 4:
            return default
        x1, y1, x2, y2 = (float(item) for item in value)
        if not all(0.0 <= item <= 1.0 for item in (x1, y1, x2, y2)):
            return default
        left, right = sorted((x1, x2))
        top, bottom = sorted((y1, y2))
        if right - left < 0.005 or bottom - top < 0.005:
            return default
        return (left, top, right, bottom)
    except (TypeError, ValueError):
        return default


def _normalize_zone(value, default):
    try:
        if len(value) != 4:
            return default
        x1, y1, x2, y2 = (float(item) for item in value)
        x1 = max(0.0, min(0.95, x1))
        y1 = max(0.0, min(0.95, y1))
        x2 = max(x1 + 0.05, min(1.0, x2))
        y2 = max(y1 + 0.05, min(1.0, y2))
        return (x1, y1, x2, y2)
    except (TypeError, ValueError):
        return default


def save_zones(path: Path | str, hand_zone, table_zone) -> None:
    """Atomically persist the editable hand/table rectangles as normalized coordinates."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "hand": list(_normalize_zone(hand_zone, DEFAULT_HAND_ZONE)),
        "table": list(_normalize_zone(table_zone, DEFAULT_TABLE_ZONE)),
    }
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, destination)


def load_config(path: Path) -> VisionConfig:
    parser = configparser.ConfigParser()
    if path.exists():
        parser.read(path, encoding="utf-8")

    screen = parser["screen"] if parser.has_section("screen") else {}
    overlay = parser["overlay"] if parser.has_section("overlay") else {}
    advisor = parser["advisor"] if parser.has_section("advisor") else {}
    trump_detection = (
        parser["trump_detection"] if parser.has_section("trump_detection") else {}
    )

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

    # Keep raw config corner order flexible: the user may write y1 > y2.
    trump_roi = _normalize_trump_roi((
        get_float(trump_detection, "roi_x1", DEFAULT_TRUMP_ROI[0], 0.0, 1.0),
        get_float(trump_detection, "roi_y1", 0.392, 0.0, 1.0),
        get_float(trump_detection, "roi_x2", DEFAULT_TRUMP_ROI[2], 0.0, 1.0),
        get_float(trump_detection, "roi_y2", 0.224, 0.0, 1.0),
    ), DEFAULT_TRUMP_ROI)

    zones_path = path.with_name("zones.json")
    hand_zone = DEFAULT_HAND_ZONE
    table_zone = DEFAULT_TABLE_ZONE
    zones_custom = False
    if zones_path.is_file():
        try:
            zone_data = json.loads(zones_path.read_text(encoding="utf-8"))
            hand_zone = _normalize_zone(zone_data.get("hand"), DEFAULT_HAND_ZONE)
            table_zone = _normalize_zone(zone_data.get("table"), DEFAULT_TABLE_ZONE)
            zones_custom = True
        except (OSError, ValueError, TypeError, AttributeError):
            hand_zone, table_zone, zones_custom = DEFAULT_HAND_ZONE, DEFAULT_TABLE_ZONE, False

    return VisionConfig(
        capture_interval_ms=get_int(screen, "capture_interval_ms", 16, 5, 2000),
        processing_width=get_int(screen, "processing_width", 1100, 480, 1920),
        min_card_area=get_int(screen, "min_card_area", 1800, 150, 100000),
        max_candidates=get_int(screen, "max_candidates", 32, 1, 100),
        min_confidence=get_float(screen, "min_confidence", 0.60, 0.05, 0.95),
        pipeline_workers_per_stage=get_int(
            screen, "pipeline_workers_per_stage", 2, 1, 4
        ),
        pipeline_queue_size=get_int(screen, "pipeline_queue_size", 2, 1, 4),
        recognition_workers=get_int(screen, "recognition_workers", 4, 1, 8),
        show_confidence=get_bool(overlay, "show_confidence", True),
        show_boxes=get_bool(overlay, "show_boxes", True),
        debug_directory=str(overlay.get("debug_directory", "debug")),
        advisor_enabled=get_bool(advisor, "enabled", True),
        hand_zone=hand_zone,
        table_zone=table_zone,
        zones_custom=zones_custom,
        zones_path=str(zones_path),
        trump_roi=trump_roi,
        trump_roi_legacy_fallback=get_bool(
            trump_detection, "legacy_fallback", False
        ),
    )
