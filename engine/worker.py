from __future__ import annotations

import inspect
import logging
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .detector import CardDetection, ScreenCardDetector
from .screen_capture import ScreenFrame, capture_screen


logger = logging.getLogger("card_screen_vision.worker")


def _accepts_keyword(function, keyword: str) -> bool:
    try:
        parameters = inspect.signature(function).parameters.values()
        return any(
            item.name == keyword or item.kind == inspect.Parameter.VAR_KEYWORD
            for item in parameters
        )
    except (TypeError, ValueError):
        return False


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
    processing_ms: float = 0.0
    frame_sequence: int = 0


class CaptureWorker(threading.Thread):
    """Three independent stages: fast capture, exposed hand-index scan and full-card scan.

    Every recognition loop pulls the newest available frame. Old frames are
    dropped, so a slow full-card scan never blocks the live hand recognizer.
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

        configured_workers = getattr(getattr(detector, "config", None), "recognition_workers", None)
        logical_cpus = os.cpu_count() or 8
        self.recognition_workers = max(2, min(12, int(configured_workers or min(6, logical_cpus))))
        hand_workers = max(1, min(4, self.recognition_workers // 2))
        full_workers = max(1, self.recognition_workers - hand_workers)
        self._hand_executor = ThreadPoolExecutor(
            max_workers=hand_workers, thread_name_prefix="HandGlyphCPU"
        )
        self._full_executor = ThreadPoolExecutor(
            max_workers=full_workers, thread_name_prefix="FullCardCPU"
        )

        self._has_hand_detector = callable(getattr(detector, "analyze_hand", None))
        analyze = getattr(detector, "analyze", None)
        analyze_hand = getattr(detector, "analyze_hand", None)
        self._analyze_accepts_include_fan = callable(analyze) and _accepts_keyword(analyze, "include_fan")
        self._analyze_accepts_executor = callable(analyze) and _accepts_keyword(analyze, "executor")
        self._hand_accepts_executor = callable(analyze_hand) and _accepts_keyword(analyze_hand, "executor")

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
                matches, key=lambda pair: (hand[pair[0]].confidence, pair[1])
            )
            hand_item = hand[hand_index]
            consumed_hand.add(hand_index)
            if hand_item.rank != full_item.rank or hand_item.suit != full_item.suit:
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

    def _build_result(self, processing_ms: float = 0.0) -> WorkerResult | None:
        with self._frame_lock:
            shot = self._latest_frame
            sequence = self._frame_sequence
            capture_fps = self._capture_fps
        if shot is None:
            return None

        with self._state_lock:
            hand_state = self._hand_result
            full_state = self._full_result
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
            debug_masks.update(hand_state[2])
        elif full_state:
            diagnostics.update(full_state[1])
            debug_masks.update(full_state[2])

        diagnostics["pipeline"] = {
            **diagnostics.get("pipeline", {}),
            "capture_fps": round(capture_fps, 2),
            "hand_fps": round(hand_fps, 2),
            "full_scan_fps": round(full_fps, 2),
        }
        diagnostics["detections"] = len(detections)
        if hand_state:
            diagnostics["hand_detections"] = [
                {
                    "rank": item.rank,
                    "suit": item.suit,
                    "confidence": round(float(item.confidence), 4),
                    "bbox": list(item.bbox),
                }
                for item in hand_state[0]
            ]
            diagnostics["fan_index"] = hand_state[1].get("fan_index", {})
        if full_state:
            diagnostics["full_detections"] = [
                {
                    "rank": item.rank,
                    "suit": item.suit,
                    "confidence": round(float(item.confidence), 4),
                    "bbox": list(item.bbox),
                }
                for item in full_state[0]
            ]

        return WorkerResult(
            detections=detections,
            frame=shot.bgr,
            origin_x=shot.origin_x,
            origin_y=shot.origin_y,
            fps=max(hand_fps, full_fps),
            diagnostics=diagnostics,
            debug_masks=debug_masks,
            capture_fps=capture_fps,
            hand_fps=hand_fps,
            full_fps=full_fps,
            processing_ms=processing_ms,
            frame_sequence=sequence,
        )

    @staticmethod
    def _smooth_rate(previous: float, last_at: float | None, now: float) -> tuple[float, float]:
        if last_at is None:
            return previous, now
        instant = 1.0 / max(0.0001, now - last_at)
        updated = instant if previous <= 0.0 else previous * 0.70 + instant * 0.30
        return updated, now

    def _capture_loop(self) -> None:
        logger.info(
            "Поток быстрого захвата запущен; целевой интервал=%.1f мс",
            self.interval * 1000.0,
        )
        last_capture_at: float | None = None
        next_tick = time.perf_counter()
        while not self.stop_event.is_set():
            if self.paused:
                self.stop_event.wait(0.02)
                next_tick = time.perf_counter()
                continue
            cycle_started = time.perf_counter()
            try:
                shot: ScreenFrame = capture_screen()
                captured_at = time.perf_counter()
                with self._frame_lock:
                    self._capture_fps, last_capture_at = self._smooth_rate(
                        self._capture_fps, last_capture_at, captured_at
                    )
                    self._latest_frame = shot
                    self._frame_sequence += 1
                    self.last_frame = shot.bgr
                self._last_error = ""
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                if message != self._last_error:
                    logger.exception("Ошибка быстрого захвата экрана")
                    self._last_error = message
                self._publish(
                    WorkerResult(
                        detections=[],
                        frame=None,
                        origin_x=0,
                        origin_y=0,
                        fps=0.0,
                        error=message,
                    )
                )
            next_tick += self.interval
            delay = next_tick - time.perf_counter()
            if delay > 0:
                self.stop_event.wait(delay)
            else:
                next_tick = time.perf_counter()
        logger.info("Поток быстрого захвата остановлен")

    def _hand_loop(self) -> None:
        logger.info(
            "Поток распознавания руки запущен; целевой интервал=%.1f мс; CPU-потоков=%d",
            self.hand_interval * 1000.0,
            getattr(self._hand_executor, "_max_workers", 1),
        )
        last_sequence = 0
        last_finished_at: float | None = None
        next_tick = time.perf_counter() - self.hand_interval
        while not self.stop_event.is_set():
            if self.paused:
                self.stop_event.wait(0.02)
                next_tick = time.perf_counter() - self.hand_interval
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
                if self._hand_accepts_executor:
                    detections, diagnostics, masks = self.detector.analyze_hand(
                        shot.bgr, executor=self._hand_executor
                    )
                else:
                    detections, diagnostics, masks = self.detector.analyze_hand(shot.bgr)
                last_sequence = sequence
                finished_at = time.perf_counter()
                elapsed_ms = (finished_at - started) * 1000.0
                with self._state_lock:
                    self._hand_fps, last_finished_at = self._smooth_rate(
                        self._hand_fps, last_finished_at, finished_at
                    )
                    self._hand_result = (detections, diagnostics, masks, sequence)
                result = self._build_result(elapsed_ms)
                if result is not None:
                    self._publish(result)
                    self._log_result(result, elapsed_ms)
            except Exception:
                logger.exception("Ошибка распознавания карт в руке")
        logger.info("Поток распознавания руки остановлен")

    def _full_loop(self) -> None:
        logger.info(
            "Поток полного распознавания запущен; целевой интервал=%.1f мс; CPU-потоков=%d",
            self.full_scan_interval * 1000.0,
            getattr(self._full_executor, "_max_workers", 1),
        )
        last_sequence = 0
        last_finished_at: float | None = None
        next_tick = time.perf_counter() - self.full_scan_interval
        while not self.stop_event.is_set():
            if self.paused:
                self.stop_event.wait(0.02)
                next_tick = time.perf_counter() - self.full_scan_interval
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
                analyze = getattr(self.detector, "analyze", None)
                if callable(analyze):
                    kwargs: dict[str, Any] = {}
                    if self._analyze_accepts_include_fan:
                        kwargs["include_fan"] = False
                    if self._analyze_accepts_executor:
                        kwargs["executor"] = self._full_executor
                    detections, diagnostics, masks = analyze(shot.bgr, **kwargs)
                else:
                    detections = self.detector.detect(shot.bgr)
                    diagnostics, masks = {}, {}

                last_sequence = sequence
                finished_at = time.perf_counter()
                elapsed_ms = (finished_at - started) * 1000.0
                with self._state_lock:
                    self._full_fps, last_finished_at = self._smooth_rate(
                        self._full_fps, last_finished_at, finished_at
                    )
                    self._full_result = (detections, diagnostics, masks, sequence)
                result = self._build_result(elapsed_ms)
                if result is not None:
                    self._publish(result)
                    self._log_result(result, elapsed_ms)
            except Exception:
                logger.exception("Ошибка полного распознавания карт")
        logger.info("Поток полного распознавания остановлен")

    def _log_result(self, result: WorkerResult, elapsed_ms: float) -> None:
        now = time.monotonic()
        if now - self._last_log_at < 2.0:
            return
        self._last_log_at = now
        diag = result.diagnostics
        fan = diag.get("fan_index", {})
        logger.info(
            "Конвейер: захват=%.1f Гц; рука=%.1f Гц; стол=%.1f Гц; "
            "обработка=%.1f мс; карт=%d; кадр=%d",
            result.capture_fps,
            result.hand_fps,
            result.full_fps,
            elapsed_ms,
            len(result.detections),
            result.frame_sequence,
        )
        if fan:
            logger.info(
                "Рука: область=%s; компонентов=%s; пар=%s; найдено=%s; отброшено=%s",
                fan.get("search_region"),
                fan.get("components", 0),
                fan.get("pair_candidates", 0),
                fan.get("accepted", 0),
                fan.get("rejected", 0),
            )

    def run(self) -> None:
        capture_thread = threading.Thread(
            target=self._capture_loop, name="CardScreenCapture", daemon=True
        )
        full_thread = threading.Thread(
            target=self._full_loop, name="FullCardRecognizer", daemon=True
        )
        self._threads = [capture_thread, full_thread]
        if self._has_hand_detector:
            hand_thread = threading.Thread(
                target=self._hand_loop, name="HandRecognizer30Hz", daemon=True
            )
            self._threads.append(hand_thread)

        for thread in self._threads:
            thread.start()
        logger.info(
            "Конвейер запущен: захват цель %.1f Гц; рука цель %.1f Гц; полный поиск цель %.1f Гц",
            1.0 / self.interval,
            1.0 / self.hand_interval if self._has_hand_detector else 0.0,
            1.0 / self.full_scan_interval,
        )

        try:
            while not self.stop_event.wait(0.1):
                pass
        finally:
            self.stop_event.set()
            for thread in self._threads:
                thread.join(timeout=3.0)
            self._hand_executor.shutdown(wait=True, cancel_futures=True)
            self._full_executor.shutdown(wait=True, cancel_futures=True)
            logger.info("Конвейер распознавания остановлен")
