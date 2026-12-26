from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .detector import CardDetection, ScreenCardDetector
from .screen_capture import ScreenFrame, capture_screen


logger = logging.getLogger("card_screen_vision.worker")


@dataclass
class WorkerResult:
    detections: list[CardDetection]
    frame: object
    origin_x: int
    origin_y: int
    fps: float
    error: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    debug_masks: dict[str, np.ndarray] = field(default_factory=dict)


class CaptureWorker(threading.Thread):
    def __init__(self, detector: ScreenCardDetector, interval_ms: int, output: queue.Queue, stop_event: threading.Event) -> None:
        super().__init__(name="CardScreenCapture", daemon=True)
        self.detector = detector
        self.interval = max(0.08, interval_ms / 1000.0)
        self.output = output
        self.stop_event = stop_event
        self.last_frame = None
        self.paused = False
        self._last_log_at = 0.0
        self._last_error = ""

    def _publish(self, result: WorkerResult) -> None:
        try:
            while True:
                self.output.get_nowait()
        except queue.Empty:
            pass
        try:
            self.output.put_nowait(result)
        except queue.Full:
            pass

    def _log_diagnostics(self, result: WorkerResult, elapsed: float) -> None:
        now = time.monotonic()
        if now - self._last_log_at < 2.0:
            return
        self._last_log_at = now
        diag = result.diagnostics
        mask_parts = []
        for name, stats in diag.get("masks", {}).items():
            mask_parts.append(
                f"{name}: контуров={stats.get('contours_total', 0)} "
                f"проверено={stats.get('contours_examined', 0)} "
                f"геометрия={stats.get('passed_geometry', 0)} "
                f"отказ_пропорции={stats.get('reject_aspect_ratio', 0)} "
                f"отказ_размер={stats.get('reject_rect_too_small', 0)}"
            )
        shape = diag.get("frame_shape", "неизвестно")
        logger.info(
            "Кадр=%s; анализ=%.1f мс; частота=%.2f кадр/с; распознано=%d карт; "
            "геометрических кандидатов=%d; отобрано=%d; сцена=%s; границы стола=%s; "
            "вне стола=%s; не-карта=%s; масштаб=%s; мин.площадь=%s | %s",
            shape,
            elapsed * 1000.0,
            result.fps,
            len(result.detections),
            diag.get("candidates_before_dedup", 0),
            diag.get("candidates_after_dedup", 0),
            diag.get("scene_profile", "?"),
            diag.get("green_table_bounds_full_px"),
            diag.get("filtered_outside_table", 0),
            diag.get("filtered_non_card_surface", 0),
            diag.get("scale", "?"),
            diag.get("min_card_area_working_px", "?"),
            " ; ".join(mask_parts) or "нет статистики масок",
        )
        fan = diag.get("fan_index", {})
        if fan:
            logger.info(
                "Поиск веера карт: компонентов=%s; возможных пар=%s; найдено=%s; отброшено=%s; область=%s",
                fan.get("components", 0), fan.get("pair_candidates", 0),
                fan.get("accepted", 0), fan.get("rejected", 0), fan.get("search_region", "неизвестно"),
            )
            if fan.get("candidates"):
                logger.info(
                    "Кандидаты карт в руке: %s",
                    [
                        {"карта": f"{item.get('rank', '?')}{item.get('suit', '?')}",
                         "уверенность": item.get("confidence"),
                         "угол": item.get("angle_degrees"),
                         "статус": item.get("status"),
                         "рамка": item.get("bbox")}
                        for item in fan.get("candidates", [])
                    ],
                )
        candidates = diag.get("candidates", [])
        if candidates:
            top = candidates[:8]
            compact = [
                {
                    "маска": item.get("mask"),
                    "рамка": item.get("bbox"),
                    "пропорция": item.get("ratio"),
                    "заполненность": item.get("fill"),
                    "статус": {
                        "recognized": "распознано",
                        "below_min_confidence": "низкая уверенность",
                        "unknown_rank_or_suit": "неизвестный ранг/масть",
                        "not_white_card_surface": "не игровая карта",
                        "outside_detected_green_table": "за границами стола",
                        "duplicate_overlap": "повторный контур",
                        "replaced_weaker_full_card": "уверенность улучшена по индексу",
                        "replaced_mismatched_full_card": "исправлено по индексу",
                        "duplicate_full_card": "уже найдено целиком",
                    }.get(item.get("recognition_status", item.get("status")), "кандидат"),
                    "карта": (
                        f"{item.get('recognized_rank', '?')}{item.get('recognized_suit', '?')}"
                        if item.get("recognized_rank") or item.get("recognized_suit") else None
                    ),
                    "уверенность": item.get("confidence"),
                    "белая_поверхность": item.get("white_surface_ratio"),
                }
                for item in top
            ]
            logger.info("Лучшие прямоугольные кандидаты: %s", compact)

    def run(self) -> None:
        logger.info("Поток захвата экрана запущен; интервал=%d мс", int(self.interval * 1000))
        while not self.stop_event.is_set():
            if self.paused:
                self.stop_event.wait(0.10)
                continue
            started = time.perf_counter()
            try:
                shot: ScreenFrame = capture_screen()
                self.last_frame = shot.bgr
                if hasattr(self.detector, "analyze"):
                    detections, diagnostics, debug_masks = self.detector.analyze(shot.bgr)
                else:  # compatibility with small external detectors and unit-test doubles
                    detections = self.detector.detect(shot.bgr)
                    diagnostics, debug_masks = {}, {}
                elapsed = max(0.001, time.perf_counter() - started)
                result = WorkerResult(
                    detections=detections,
                    frame=shot.bgr,
                    origin_x=shot.origin_x,
                    origin_y=shot.origin_y,
                    fps=1.0 / elapsed,
                    diagnostics=diagnostics,
                    debug_masks=debug_masks,
                )
                self._publish(result)
                self._log_diagnostics(result, elapsed)
                self._last_error = ""
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                self._publish(WorkerResult([], None, 0, 0, 0.0, error=message))
                if message != self._last_error:
                    logger.exception("Ошибка захвата экрана или распознавания")
                    self._last_error = message
            elapsed = time.perf_counter() - started
            self.stop_event.wait(max(0.0, self.interval - elapsed))
        logger.info("Поток захвата экрана остановлен")
