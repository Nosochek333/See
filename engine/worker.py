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
from .screen_capture import ScreenFrame, capture_screen, shutdown_screen_capture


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
    processing_ms: float = 0.0
    frame_sequence: int = 0


class CaptureWorker(threading.Thread):
    """Two-stage pipeline: a capture thread and a recognition thread.

    Only the newest captured frame is retained. If recognition is slower than
    capture, intermediate frames are intentionally dropped instead of building
    latency in an ever-growing queue.
    """

    def __init__(
        self,
        detector: ScreenCardDetector,
        interval_ms: int,
        output: queue.Queue,
        stop_event: threading.Event,
    ) -> None:
        super().__init__(name="CardScreenAnalyzer", daemon=True)
        self.detector = detector
        self.interval = max(0.005, interval_ms / 1000.0)
        self.output = output
        self.stop_event = stop_event

        configured_workers = getattr(
            getattr(detector, "config", None), "recognition_workers", None
        )
        logical_cpus = os.cpu_count() or 8
        default_workers = max(1, min(16, logical_cpus))
        self.recognition_workers = max(
            1, min(16, int(configured_workers or default_workers))
        )
        self._executor = ThreadPoolExecutor(
            max_workers=self.recognition_workers,
            thread_name_prefix="CardVisionCPU",
        )

        analyze = getattr(detector, "analyze", None)
        self._analyze_accepts_executor = False
        if callable(analyze):
            try:
                parameters = inspect.signature(analyze).parameters.values()
                self._analyze_accepts_executor = any(
                    item.name == "executor"
                    or item.kind == inspect.Parameter.VAR_KEYWORD
                    for item in parameters
                )
            except (TypeError, ValueError):
                self._analyze_accepts_executor = False

        self.last_frame = None
        self.paused = False
        self._last_log_at = 0.0
        self._last_error = ""

        self._frame_lock = threading.Lock()
        self._frame_ready = threading.Event()
        self._latest_shot: ScreenFrame | None = None
        self._frame_sequence = 0
        self._capture_fps = 0.0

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

    def _capture_loop(self) -> None:
        logger.info(
            "Поток захвата экрана запущен; целевой интервал=%.1f мс",
            self.interval * 1000.0,
        )
        previous_capture_at: float | None = None

        while not self.stop_event.is_set():
            if self.paused:
                self.stop_event.wait(min(0.02, self.interval))
                continue

            cycle_started = time.perf_counter()
            try:
                shot: ScreenFrame | None = capture_screen()
                captured_at = time.perf_counter()
                if shot is None:
                    # DXcam returns None when no newly rendered frame is available.
                    self.stop_event.wait(min(0.005, self.interval))
                    continue

                with self._frame_lock:
                    if previous_capture_at is not None:
                        elapsed = max(0.0001, captured_at - previous_capture_at)
                        instant_fps = 1.0 / elapsed
                        self._capture_fps = (
                            instant_fps if self._capture_fps <= 0.0
                            else 0.75 * self._capture_fps + 0.25 * instant_fps
                        )
                    previous_capture_at = captured_at
                    self._latest_shot = shot
                    self.last_frame = shot.bgr
                    self._frame_sequence += 1
                    self._frame_ready.set()

                self._last_error = ""
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                if message != self._last_error:
                    logger.exception("Ошибка захвата экрана")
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

            elapsed = time.perf_counter() - cycle_started
            self.stop_event.wait(max(0.0, self.interval - elapsed))

        shutdown_screen_capture()
        logger.info("Поток захвата экрана остановлен")

    def _log_diagnostics(self, result: WorkerResult) -> None:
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
                f"геометрия={stats.get('passed_geometry', 0)}"
            )

        logger.info(
            "Кадр=%s; захват=%.2f кадр/с; распознавание=%.2f кадр/с; "
            "обработка=%.1f мс; карт=%d; кандидатов=%d/%d; сцена=%s | %s",
            diag.get("frame_shape", "неизвестно"),
            result.capture_fps,
            result.fps,
            result.processing_ms,
            len(result.detections),
            diag.get("candidates_after_dedup", 0),
            diag.get("candidates_before_dedup", 0),
            diag.get("scene_profile", "?"),
            " ; ".join(mask_parts) or "нет статистики масок",
        )

        timings = diag.get("timings_ms", {})
        if timings:
            logger.info(
                "Время этапов анализа [мс]: %s",
                ", ".join(f"{name}={value:.1f}" for name, value in timings.items()),
            )

        fan = diag.get("fan_index", {})
        if fan:
            logger.info(
                "Веер: компонентов=%s; роли ранг/масть/двойная=%s/%s/%s; "
                "пар=%s; найдено=%s; отброшено=%s; поворотов=%s; классификация=%.1f мс",
                fan.get("components", 0),
                fan.get("rank_role_components", 0),
                fan.get("suit_role_components", 0),
                fan.get("dual_role_components", 0),
                fan.get("pair_candidates", 0),
                fan.get("accepted", 0),
                fan.get("rejected", 0),
                fan.get("rotation_retries", 0),
                float(fan.get("classification_ms", 0.0)),
            )

    def run(self) -> None:
        capture_thread = threading.Thread(
            target=self._capture_loop,
            name="CardScreenCapture",
            daemon=True,
        )
        capture_thread.start()
        logger.info(
            "Конвейер распознавания запущен; потоков распознавания=%d",
            self.recognition_workers,
        )

        last_sequence = 0
        last_analysis_at: float | None = None
        analysis_fps = 0.0

        try:
            while not self.stop_event.is_set():
                self._frame_ready.wait(timeout=0.10)
                if self.stop_event.is_set():
                    break

                # Clear the event while holding the same lock used by capture.
                # This prevents losing a notification for a newly captured frame.
                with self._frame_lock:
                    self._frame_ready.clear()
                    shot = self._latest_shot
                    sequence = self._frame_sequence
                    capture_fps = self._capture_fps

                if shot is None or sequence == last_sequence:
                    continue
                last_sequence = sequence

                if self.paused:
                    continue

                started = time.perf_counter()
                try:
                    analyze = getattr(self.detector, "analyze", None)
                    if callable(analyze):
                        if self._analyze_accepts_executor:
                            detections, diagnostics, debug_masks = analyze(
                                shot.bgr, executor=self._executor
                            )
                        else:
                            detections, diagnostics, debug_masks = analyze(shot.bgr)
                    else:
                        detections = self.detector.detect(shot.bgr)
                        diagnostics, debug_masks = {}, {}

                    elapsed = max(0.0001, time.perf_counter() - started)
                    finished_at = time.perf_counter()
                    if last_analysis_at is not None:
                        instant_fps = 1.0 / max(0.0001, finished_at - last_analysis_at)
                        analysis_fps = (
                            instant_fps if analysis_fps <= 0.0
                            else 0.75 * analysis_fps + 0.25 * instant_fps
                        )
                    else:
                        analysis_fps = 1.0 / elapsed
                    last_analysis_at = finished_at

                    result = WorkerResult(
                        detections=detections,
                        frame=shot.bgr,
                        origin_x=shot.origin_x,
                        origin_y=shot.origin_y,
                        fps=analysis_fps,
                        diagnostics=diagnostics,
                        debug_masks=debug_masks,
                        capture_fps=capture_fps,
                        processing_ms=elapsed * 1000.0,
                        frame_sequence=sequence,
                    )
                    self._publish(result)
                    self._log_diagnostics(result)
                    self._last_error = ""
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    self._publish(
                        WorkerResult(
                            detections=[],
                            frame=shot.bgr,
                            origin_x=shot.origin_x,
                            origin_y=shot.origin_y,
                            fps=analysis_fps,
                            error=message,
                            capture_fps=capture_fps,
                            frame_sequence=sequence,
                        )
                    )
                    if message != self._last_error:
                        logger.exception("Ошибка распознавания")
                        self._last_error = message
        finally:
            self.stop_event.set()
            capture_thread.join(timeout=1.5)
            self._executor.shutdown(wait=True, cancel_futures=True)
            logger.info("Конвейер распознавания остановлен")
