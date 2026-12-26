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
    capture_fps: float = 0.0
    hand_fps: float = 0.0
    full_fps: float = 0.0
    frame_sequence: int = 0


class CaptureWorker(threading.Thread):
    """Latest-frame capture with independent hand and full-card recognition loops.

    Capturing never waits for recognition. Slow recognition workers always drop
    obsolete frames and process the newest available image instead of building
    a latency queue.
    """

    def __init__(
        self,
        detector: ScreenCardDetector,
        interval_ms: int,
        output: queue.Queue,
        stop_event: threading.Event,
        *,
        hand_interval_ms: int = 33,
        full_scan_interval_ms: int = 120,
    ) -> None:
        super().__init__(name="CardScreenCoordinator", daemon=True)
        self.detector = detector
        self.interval = max(0.004, interval_ms / 1000.0)
        self.hand_interval = max(0.008, hand_interval_ms / 1000.0)
        self.full_scan_interval = max(0.05, full_scan_interval_ms / 1000.0)
        self.output = output
        self.stop_event = stop_event
        self.last_frame = None
        self.paused = False

        self._legacy = not callable(getattr(detector, "analyze_hand", None))
        self._frame_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._latest_frame: ScreenFrame | None = None
        self._frame_sequence = 0
        self._capture_fps = 0.0
        self._hand_fps = 0.0
        self._full_fps = 0.0
        self._hand_result: tuple[list[CardDetection], dict[str, Any], dict[str, np.ndarray], int] | None = None
        self._full_result: tuple[list[CardDetection], dict[str, Any], dict[str, np.ndarray], int] | None = None
        self._last_log_at = 0.0
        self._last_error = ""
        self._threads: list[threading.Thread] = []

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

    @staticmethod
    def _point_inside(detection: CardDetection, point: tuple[float, float]) -> bool:
        polygon = np.asarray(detection.quad, dtype=np.float32).reshape((-1, 1, 2))
        try:
            import cv2
            return cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False) >= 0
        except Exception:
            x1, y1, x2, y2 = detection.bbox
            return x1 <= point[0] <= x2 and y1 <= point[1] <= y2

    @staticmethod
    def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        x1, y1, x2, y2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        inter = (x2 - x1) * (y2 - y1)
        area_a = max(1, ax2 - ax1) * max(1, ay2 - ay1)
        area_b = max(1, bx2 - bx1) * max(1, by2 - by1)
        return inter / max(1.0, area_a + area_b - inter)

    def _combine_detections(
        self,
        full: list[CardDetection],
        hand: list[CardDetection],
    ) -> list[CardDetection]:
        combined = list(full)
        consumed_hand: set[int] = set()
        for full_index, full_item in enumerate(combined):
            matches: list[tuple[int, float]] = []
            for hand_index, hand_item in enumerate(hand):
                if hand_index in consumed_hand:
                    continue
                cx = (hand_item.bbox[0] + hand_item.bbox[2]) / 2.0
                cy = (hand_item.bbox[1] + hand_item.bbox[3]) / 2.0
                overlap = self._iou(full_item.bbox, hand_item.bbox)
                if self._point_inside(full_item, (cx, cy)) or overlap > 0.12:
                    matches.append((hand_index, overlap))
            if not matches:
                continue
            hand_index, _overlap = max(
                matches,
                key=lambda pair: (hand[pair[0]].confidence, pair[1]),
            )
            hand_item = hand[hand_index]
            consumed_hand.add(hand_index)
            if hand_item.rank != full_item.rank or hand_item.suit != full_item.suit:
                # The fan reader sees the original exposed index directly. Prefer
                # it when confidence is comparable; keep the full-card geometry.
                if hand_item.confidence >= full_item.confidence - 0.04:
                    combined[full_index] = CardDetection(
                        rank=hand_item.rank,
                        suit=hand_item.suit,
                        confidence=hand_item.confidence,
                        rank_confidence=hand_item.rank_confidence,
                        suit_confidence=hand_item.suit_confidence,
                        quad=full_item.quad,
                        bbox=full_item.bbox,
                    )
            elif hand_item.confidence > full_item.confidence:
                combined[full_index] = CardDetection(
                    rank=full_item.rank,
                    suit=full_item.suit,
                    confidence=hand_item.confidence,
                    rank_confidence=hand_item.rank_confidence,
                    suit_confidence=hand_item.suit_confidence,
                    quad=full_item.quad,
                    bbox=full_item.bbox,
                )

        for index, detection in enumerate(hand):
            if index not in consumed_hand:
                combined.append(detection)
        combined.sort(key=lambda item: (item.bbox[0], item.bbox[1]))
        return combined

    def _build_result(self, *, source: str) -> WorkerResult | None:
        with self._frame_lock:
            shot = self._latest_frame
            sequence = self._frame_sequence
        if shot is None:
            return None

        with self._state_lock:
            hand_state = self._hand_result
            full_state = self._full_result
            capture_fps = self._capture_fps
            hand_fps = self._hand_fps
            full_fps = self._full_fps

        hand = hand_state[0] if hand_state else []
        full = full_state[0] if full_state else []
        detections = self._combine_detections(full, hand)

        diagnostics: dict[str, Any] = {
            "frame_shape": list(shot.bgr.shape),
            "pipeline": {
                "capture_fps": round(capture_fps, 2),
                "hand_fps": round(hand_fps, 2),
                "full_scan_fps": round(full_fps, 2),
                "capture_interval_ms": round(self.interval * 1000.0, 2),
                "hand_interval_ms": round(self.hand_interval * 1000.0, 2),
                "full_scan_interval_ms": round(self.full_scan_interval * 1000.0, 2),
                "capture_sequence": sequence,
                "hand_sequence": hand_state[3] if hand_state else None,
                "full_sequence": full_state[3] if full_state else None,
            },
            "detections": len(detections),
            "candidates": [],
            "masks": {},
        }
        debug_masks: dict[str, np.ndarray] = {}

        if hand_state and hand_state[3] >= (full_state[3] if full_state else -1):
            diagnostics.update(hand_state[1])
            diagnostics["pipeline"] = {
                **diagnostics["pipeline"],
                "capture_fps": round(capture_fps, 2),
                "hand_fps": round(hand_fps, 2),
                "full_scan_fps": round(full_fps, 2),
            }
            debug_masks.update(hand_state[2])
        elif full_state:
            diagnostics.update(full_state[1])
            diagnostics["pipeline"] = {
                **diagnostics["pipeline"],
                "capture_fps": round(capture_fps, 2),
                "hand_fps": round(hand_fps, 2),
                "full_scan_fps": round(full_fps, 2),
            }
            debug_masks.update(full_state[2])

        if hand_state:
            diagnostics["hand_detections"] = [
                {"rank": item.rank, "suit": item.suit, "confidence": round(item.confidence, 4), "bbox": list(item.bbox)}
                for item in hand_state[0]
            ]
            diagnostics["fan_index"] = hand_state[1].get("fan_index", {})
        if full_state:
            diagnostics["full_detections"] = [
                {"rank": item.rank, "suit": item.suit, "confidence": round(item.confidence, 4), "bbox": list(item.bbox)}
                for item in full_state[0]
            ]

        elapsed = 1.0 / max(1.0, hand_fps, full_fps)
        return WorkerResult(
            detections=detections,
            frame=shot.bgr,
            origin_x=shot.origin_x,
            origin_y=shot.origin_y,
            fps=max(capture_fps, hand_fps, full_fps),
            diagnostics=diagnostics,
            debug_masks=debug_masks,
            capture_fps=capture_fps,
            hand_fps=hand_fps,
            full_fps=full_fps,
            frame_sequence=sequence,
        )

    def _log_diagnostics(self, result: WorkerResult, elapsed: float) -> None:
        now = time.monotonic()
        if now - self._last_log_at < 2.0:
            return
        self._last_log_at = now
        diag = result.diagnostics
        pipeline = diag.get("pipeline", {})
        fan = diag.get("fan_index", {})
        logger.info(
            "Конвейер: захват=%.1f кадр/с; распознавание руки=%.1f кадр/с; "
            "полный поиск=%.1f кадр/с; обнаружено=%d; последовательность=%d",
            result.capture_fps,
            result.hand_fps,
            result.full_fps,
            len(result.detections),
            result.frame_sequence,
        )
        if fan:
            logger.info(
                "Рука: область=%s; компонентов=%s; пар=%s; карт=%s; отклонено=%s",
                fan.get("search_region"),
                fan.get("components", 0),
                fan.get("pair_candidates", 0),
                fan.get("accepted", 0),
                fan.get("rejected", 0),
            )

    def _set_rate(self, attr: str, started_at: float, count: int) -> None:
        elapsed = time.monotonic() - started_at
        if elapsed >= 1.0:
            rate = count / elapsed
            with self._state_lock:
                setattr(self, attr, rate)

    def _capture_loop(self) -> None:
        logger.info("Поток быстрого захвата запущен; целевой интервал=%.1f мс", self.interval * 1000.0)
        period_start = time.monotonic()
        count = 0
        next_tick = time.perf_counter()
        while not self.stop_event.is_set():
            if self.paused:
                self.stop_event.wait(0.05)
                next_tick = time.perf_counter()
                continue
            started = time.perf_counter()
            try:
                shot = capture_screen()
                self.last_frame = shot.bgr
                with self._frame_lock:
                    self._latest_frame = shot
                    self._frame_sequence += 1
                count += 1
                self._set_rate("_capture_fps", period_start, count)
                if time.monotonic() - period_start >= 1.0:
                    period_start = time.monotonic()
                    count = 0
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                if message != self._last_error:
                    logger.exception("Ошибка быстрого захвата рабочего стола")
                    self._last_error = message

            next_tick += self.interval
            delay = next_tick - time.perf_counter()
            if delay > 0:
                self.stop_event.wait(delay)
            else:
                # Do not try to catch up with missed deadlines.
                next_tick = time.perf_counter()
        logger.info("Поток быстрого захвата остановлен")

    def _hand_loop(self) -> None:
        logger.info("Поток распознавания руки запущен; целевой интервал=%.1f мс", self.hand_interval * 1000.0)
        last_sequence = 0
        period_start = time.monotonic()
        count = 0
        next_tick = time.perf_counter()
        while not self.stop_event.is_set():
            if self.paused:
                self.stop_event.wait(0.05)
                next_tick = time.perf_counter()
                continue
            next_tick += self.hand_interval
            delay = next_tick - time.perf_counter()
            if delay > 0 and self.stop_event.wait(delay):
                break

            with self._frame_lock:
                shot = self._latest_frame
                sequence = self._frame_sequence
            if shot is None or sequence == last_sequence:
                continue
            started = time.perf_counter()
            try:
                detections, diagnostics, masks = self.detector.analyze_hand(shot.bgr)
                last_sequence = sequence
                elapsed = max(0.0001, time.perf_counter() - started)
                count += 1
                with self._state_lock:
                    self._hand_result = (detections, diagnostics, masks, sequence)
                    self._hand_fps = 1.0 / elapsed if count == 1 else self._hand_fps * 0.75 + (1.0 / elapsed) * 0.25
                if time.monotonic() - period_start >= 1.0:
                    with self._state_lock:
                        self._hand_fps = count / max(0.001, time.monotonic() - period_start)
                    period_start = time.monotonic()
                    count = 0
                result = self._build_result(source="hand")
                if result is not None:
                    self._publish(result)
                    self._log_diagnostics(result, elapsed)
            except Exception as exc:
                logger.exception("Ошибка распознавания карт в руке")
                self._last_error = f"{type(exc).__name__}: {exc}"
        logger.info("Поток распознавания руки остановлен")

    def _full_loop(self) -> None:
        logger.info("Поток полного распознавания запущен; целевой интервал=%.1f мс", self.full_scan_interval * 1000.0)
        last_sequence = 0
        period_start = time.monotonic()
        count = 0
        next_tick = time.perf_counter()
        while not self.stop_event.is_set():
            if self.paused:
                self.stop_event.wait(0.05)
                next_tick = time.perf_counter()
                continue
            next_tick += self.full_scan_interval
            delay = next_tick - time.perf_counter()
            if delay > 0 and self.stop_event.wait(delay):
                break

            with self._frame_lock:
                shot = self._latest_frame
                sequence = self._frame_sequence
            if shot is None or sequence == last_sequence:
                continue
            started = time.perf_counter()
            try:
                detections, diagnostics, masks = self.detector.analyze(shot.bgr, include_fan=False)
                last_sequence = sequence
                elapsed = max(0.0001, time.perf_counter() - started)
                count += 1
                with self._state_lock:
                    self._full_result = (detections, diagnostics, masks, sequence)
                    self._full_fps = count / max(0.001, time.monotonic() - period_start)
                if time.monotonic() - period_start >= 1.0:
                    period_start = time.monotonic()
                    count = 0
                result = self._build_result(source="full")
                if result is not None:
                    self._publish(result)
            except Exception:
                logger.exception("Ошибка полного распознавания карт на столе")
        logger.info("Поток полного распознавания остановлен")

    def _run_legacy(self) -> None:
        """Synchronous compatibility path for older detector integrations and tests."""
        logger.info("Запущен совместимый однопоточный режим; интервал=%d мс", int(self.interval * 1000))
        last_log_at = 0.0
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
                else:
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
                if time.monotonic() - last_log_at >= 2.0:
                    last_log_at = time.monotonic()
                    logger.info(
                        "Совместимый режим: кадр=%s; анализ=%.1f мс; скорость=%.2f кадр/с; распознано=%d",
                        list(shot.bgr.shape), elapsed * 1000.0, result.fps, len(detections),
                    )
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                self._publish(WorkerResult([], None, 0, 0, 0.0, error=message))
                if message != self._last_error:
                    logger.exception("Ошибка захвата экрана или распознавания")
                    self._last_error = message
            elapsed = time.perf_counter() - started
            self.stop_event.wait(max(0.0, self.interval - elapsed))
        logger.info("Совместимый поток захвата остановлен")

    def run(self) -> None:
        if self._legacy:
            self._run_legacy()
            return

        self._threads = [
            threading.Thread(target=self._capture_loop, name="ScreenCaptureFast", daemon=True),
            threading.Thread(target=self._hand_loop, name="HandRecognizer30Hz", daemon=True),
            threading.Thread(target=self._full_loop, name="FullCardRecognizer", daemon=True),
        ]
        for thread in self._threads:
            thread.start()
        logger.info(
            "Многопоточный конвейер запущен: захват %.1f Гц, рука %.1f Гц, полный поиск %.1f Гц",
            1.0 / self.interval,
            1.0 / self.hand_interval,
            1.0 / self.full_scan_interval,
        )
        try:
            while not self.stop_event.wait(0.1):
                pass
        finally:
            self.stop_event.set()
            for thread in self._threads:
                thread.join(timeout=3.0)
            logger.info("Многопоточный конвейер остановлен")
