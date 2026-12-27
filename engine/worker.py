from __future__ import annotations

import inspect
import logging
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


@dataclass(frozen=True)
class CapturedFrame:
    shot: ScreenFrame
    sequence: int
    capture_fps: float
    captured_at: float


@dataclass
class PreparedStage:
    source: CapturedFrame
    prepared: Any
    prepare_ms: float


@dataclass
class CandidateStage:
    source: CapturedFrame
    candidate_frame: Any
    prepare_ms: float
    geometry_ms: float


class CaptureWorker(threading.Thread):
    """Bounded three-stage CPU pipeline with a dedicated capture thread.

    Each stage has its own small worker group. Frames flow through:
      1. resize, masks and scene metadata;
      2. contour geometry and candidate deduplication;
      3. card OCR, fan OCR and result merging.

    Queues deliberately keep only a few recent frames. If a stage falls behind,
    the oldest waiting frame is discarded so latency cannot grow without bound.
    """

    def __init__(
        self,
        detector: ScreenCardDetector,
        interval_ms: int,
        output: queue.Queue,
        stop_event: threading.Event,
    ) -> None:
        super().__init__(name="CardScreenPipeline", daemon=True)
        self.detector = detector
        self.interval = max(0.005, interval_ms / 1000.0)
        self.output = output
        self.stop_event = stop_event

        config = getattr(detector, "config", None)
        self.stage_workers = max(
            1, min(4, int(getattr(config, "pipeline_workers_per_stage", 2) or 2))
        )
        self.queue_size = max(
            1, min(4, int(getattr(config, "pipeline_queue_size", 2) or 2))
        )
        self.recognition_workers = max(
            1, min(8, int(getattr(config, "recognition_workers", 4) or 4))
        )
        # Shared inner pool for contour-mask scans and independent OCR crops.
        # It is kept separate from the three stage worker groups.
        self._executor = ThreadPoolExecutor(
            max_workers=self.recognition_workers,
            thread_name_prefix="CardVisionCompute",
        )

        self._prepare = getattr(detector, "prepare_frame", None)
        self._extract = getattr(detector, "extract_candidates", None)
        self._recognize = getattr(detector, "recognize_candidates", None)
        self._staged = all(callable(item) for item in (
            self._prepare, self._extract, self._recognize
        ))

        self._analyze = getattr(detector, "analyze", None)
        self._detect = getattr(detector, "detect", None)
        self._analyze_accepts_executor = self._accepts_executor(self._analyze)
        self._extract_accepts_executor = self._accepts_executor(self._extract)
        self._recognize_accepts_executor = self._accepts_executor(self._recognize)
        self.recognition_interval = max(
            0.05,
            min(1.0, int(getattr(config, "recognition_interval_ms", 200) or 200) / 1000.0),
        )
        self._recognition_queue: queue.Queue[CapturedFrame] = queue.Queue(maxsize=1)
        self._recognition_results: queue.Queue = queue.Queue(maxsize=1)
        self._recognition_busy = threading.Event()
        self._full_recognition_fps = 0.0
        self._last_full_recognition_finished: float | None = None

        self.last_frame = None
        self.paused = False
        self._last_log_at = 0.0
        self._last_error = ""

        self._frame_sequence = 0
        self._capture_fps = 0.0
        self._previous_capture_at: float | None = None

        self._frame_queue: queue.Queue[CapturedFrame] = queue.Queue(
            maxsize=self.queue_size
        )
        self._prepared_queue: queue.Queue[PreparedStage] = queue.Queue(
            maxsize=self.queue_size
        )
        self._candidate_queue: queue.Queue[CandidateStage] = queue.Queue(
            maxsize=self.queue_size
        )

        self._stats_lock = threading.Lock()
        self._publish_lock = threading.Lock()
        self._last_published_sequence = -1
        self._stage_fps = {"prepare": 0.0, "geometry": 0.0, "recognition": 0.0}
        self._stage_last_finished: dict[str, float | None] = {
            "prepare": None, "geometry": None, "recognition": None,
        }
        self._completed_fps = 0.0
        self._last_completed_at: float | None = None
        self._queue_drops = {
            "capture": 0, "prepare": 0, "geometry": 0, "recognition": 0,
        }
        self._threads: list[threading.Thread] = []

    @staticmethod
    def _accepts_executor(function: Any) -> bool:
        if not callable(function):
            return False
        try:
            parameters = inspect.signature(function).parameters.values()
            return any(
                item.name == "executor"
                or item.kind == inspect.Parameter.VAR_KEYWORD
                for item in parameters
            )
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _smooth_rate(previous: float, last_at: float | None, now: float) -> float:
        if last_at is None:
            return previous
        instant = 1.0 / max(0.0001, now - last_at)
        return instant if previous <= 0.0 else previous * 0.70 + instant * 0.30

    def _update_stage_rate(self, stage: str, finished_at: float) -> None:
        with self._stats_lock:
            self._stage_fps[stage] = self._smooth_rate(
                self._stage_fps[stage],
                self._stage_last_finished[stage],
                finished_at,
            )
            self._stage_last_finished[stage] = finished_at

    def _update_completed_rate(self, finished_at: float) -> float:
        with self._stats_lock:
            self._completed_fps = self._smooth_rate(
                self._completed_fps, self._last_completed_at, finished_at
            )
            self._last_completed_at = finished_at
            return self._completed_fps

    def _pipeline_stats(self) -> dict[str, Any]:
        with self._stats_lock:
            return {
                "stage_fps": dict(self._stage_fps),
                "queue_drops": dict(self._queue_drops),
                "capture_fps": round(self._capture_fps, 2),
            }

    def _offer_latest(self, target: queue.Queue, item: Any, drop_stage: str) -> None:
        """Insert without blocking; discard the oldest queued frame on overload."""
        try:
            target.put_nowait(item)
            return
        except queue.Full:
            pass

        try:
            target.get_nowait()
            target.task_done()
        except queue.Empty:
            pass
        else:
            with self._stats_lock:
                self._queue_drops[drop_stage] += 1

        try:
            target.put_nowait(item)
        except queue.Full:
            with self._stats_lock:
                self._queue_drops[drop_stage] += 1

    @staticmethod
    def _take(target: queue.Queue) -> Any | None:
        try:
            return target.get(timeout=0.05)
        except queue.Empty:
            return None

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

    def _publish_latest(self, result: WorkerResult) -> None:
        # Parallel stage workers may finish out of order. Never let an older
        # frame overwrite a result that was already produced from a newer one.
        with self._publish_lock:
            if result.frame_sequence < self._last_published_sequence:
                return
            self._last_published_sequence = result.frame_sequence
            self._publish(result)

    def _capture_loop(self) -> None:
        logger.info(
            "Поток захвата запущен; целевой интервал=%.1f мс; очередь кадров=%d",
            self.interval * 1000.0,
            self.queue_size,
        )
        try:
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

                    with self._stats_lock:
                        self._capture_fps = self._smooth_rate(
                            self._capture_fps,
                            self._previous_capture_at,
                            captured_at,
                        )
                        self._previous_capture_at = captured_at
                        capture_fps = self._capture_fps

                    self._frame_sequence += 1
                    self.last_frame = shot.bgr
                    item = CapturedFrame(
                        shot=shot,
                        sequence=self._frame_sequence,
                        capture_fps=capture_fps,
                        captured_at=captured_at,
                    )
                    self._offer_latest(self._frame_queue, item, "capture")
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
        finally:
            shutdown_screen_capture()
            logger.info("Поток захвата остановлен")

    def _prepare_loop(self, worker_index: int) -> None:
        logger.info("Подготовка кадров: рабочий поток %d запущен", worker_index + 1)
        while not self.stop_event.is_set():
            item = self._take(self._frame_queue)
            if item is None:
                continue
            try:
                if self.paused:
                    continue
                started = time.perf_counter()
                prepared = self._prepare(item.shot.bgr)
                finished = time.perf_counter()
                self._update_stage_rate("prepare", finished)
                self._offer_latest(
                    self._prepared_queue,
                    PreparedStage(
                        source=item,
                        prepared=prepared,
                        prepare_ms=(finished - started) * 1000.0,
                    ),
                    "prepare",
                )
            except Exception:
                logger.exception("Ошибка этапа подготовки кадра #%d", item.sequence)
            finally:
                self._frame_queue.task_done()
        logger.info("Подготовка кадров: рабочий поток %d остановлен", worker_index + 1)

    def _geometry_loop(self, worker_index: int) -> None:
        logger.info("Поиск геометрии: рабочий поток %d запущен", worker_index + 1)
        while not self.stop_event.is_set():
            item = self._take(self._prepared_queue)
            if item is None:
                continue
            try:
                if self.paused:
                    continue
                started = time.perf_counter()
                if self._extract_accepts_executor:
                    candidate_frame = self._extract(
                        item.prepared, executor=self._executor
                    )
                else:
                    candidate_frame = self._extract(item.prepared)
                finished = time.perf_counter()
                self._update_stage_rate("geometry", finished)
                self._offer_latest(
                    self._candidate_queue,
                    CandidateStage(
                        source=item.source,
                        candidate_frame=candidate_frame,
                        prepare_ms=item.prepare_ms,
                        geometry_ms=(finished - started) * 1000.0,
                    ),
                    "geometry",
                )
            except Exception:
                logger.exception(
                    "Ошибка этапа геометрии кадра #%d", item.source.sequence
                )
            finally:
                self._prepared_queue.task_done()
        logger.info("Поиск геометрии: рабочий поток %d остановлен", worker_index + 1)

    def _recognition_loop(self, worker_index: int) -> None:
        logger.info("Распознавание: рабочий поток %d запущен", worker_index + 1)
        while not self.stop_event.is_set():
            item = self._take(self._candidate_queue)
            if item is None:
                continue
            try:
                if self.paused:
                    continue
                started = time.perf_counter()
                if self._recognize_accepts_executor:
                    detections, diagnostics, debug_masks = self._recognize(
                        item.candidate_frame, executor=self._executor
                    )
                else:
                    detections, diagnostics, debug_masks = self._recognize(
                        item.candidate_frame
                    )
                finished = time.perf_counter()
                self._update_stage_rate("recognition", finished)
                completed_fps = self._update_completed_rate(finished)
                recognize_ms = (finished - started) * 1000.0

                stats = self._pipeline_stats()
                latency_ms = (finished - item.source.captured_at) * 1000.0
                stage_total_ms = item.prepare_ms + item.geometry_ms + recognize_ms
                diagnostics["pipeline"] = {
                    "capture_fps": round(item.source.capture_fps, 2),
                    "completed_fps": round(completed_fps, 2),
                    "prepare_fps": stats["stage_fps"]["prepare"],
                    "geometry_fps": stats["stage_fps"]["geometry"],
                    "recognition_fps": stats["stage_fps"]["recognition"],
                    "workers_per_stage": self.stage_workers,
                    "recognition_workers": self.recognition_workers,
                    "queue_depths": {
                        "capture": self._frame_queue.qsize(),
                        "prepare": self._prepared_queue.qsize(),
                        "geometry": self._candidate_queue.qsize(),
                    },
                    "queue_drops": stats["queue_drops"],
                    "frame_sequence": item.source.sequence,
                    "stage_ms": {
                        "prepare": round(item.prepare_ms, 2),
                        "geometry": round(item.geometry_ms, 2),
                        "recognition": round(recognize_ms, 2),
                    },
                    "pipeline_work_ms": round(stage_total_ms, 2),
                    "pipeline_latency_ms": round(latency_ms, 2),
                }
                result = WorkerResult(
                    detections=detections,
                    frame=item.source.shot.bgr,
                    origin_x=item.source.shot.origin_x,
                    origin_y=item.source.shot.origin_y,
                    fps=completed_fps,
                    diagnostics=diagnostics,
                    debug_masks=debug_masks,
                    capture_fps=item.source.capture_fps,
                    processing_ms=stage_total_ms,
                    frame_sequence=item.source.sequence,
                )
                self._publish_latest(result)
                self._log_diagnostics(result)
                self._last_error = ""
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                if message != self._last_error:
                    logger.exception(
                        "Ошибка распознавания кадра #%d", item.source.sequence
                    )
                    self._last_error = message
            finally:
                self._candidate_queue.task_done()
        logger.info("Распознавание: рабочий поток %d остановлен", worker_index + 1)


    def _hybrid_recognition_loop(self) -> None:
        """Run expensive OCR independently; the tracking loop never waits for it."""
        logger.info(
            "Полное распознавание запущено: интервал не менее %.0f мс",
            self.recognition_interval * 1000.0,
        )
        while not self.stop_event.is_set():
            item = self._take(self._recognition_queue)
            if item is None:
                continue
            started = time.perf_counter()
            try:
                if self._staged:
                    prepared = self._prepare(item.shot.bgr)
                    if self._extract_accepts_executor:
                        candidate_frame = self._extract(prepared, executor=self._executor)
                    else:
                        candidate_frame = self._extract(prepared)
                    if self._recognize_accepts_executor:
                        detections, diagnostics, debug_masks = self._recognize(
                            candidate_frame, executor=self._executor
                        )
                    else:
                        detections, diagnostics, debug_masks = self._recognize(candidate_frame)
                elif callable(self._analyze):
                    if self._analyze_accepts_executor:
                        detections, diagnostics, debug_masks = self._analyze(
                            item.shot.bgr, executor=self._executor
                        )
                    else:
                        detections, diagnostics, debug_masks = self._analyze(item.shot.bgr)
                elif callable(self._detect):
                    detections = self._detect(item.shot.bgr)
                    diagnostics, debug_masks = {}, {}
                else:
                    raise RuntimeError("У детектора нет analyze() или detect()")

                finished = time.perf_counter()
                processing_ms = (finished - started) * 1000.0
                with self._stats_lock:
                    self._full_recognition_fps = self._smooth_rate(
                        self._full_recognition_fps,
                        self._last_full_recognition_finished,
                        finished,
                    )
                    self._last_full_recognition_finished = finished
                    full_fps = self._full_recognition_fps

                self._offer_latest(
                    self._recognition_results,
                    (item, detections, diagnostics, debug_masks, processing_ms, full_fps),
                    "recognition",
                )
            except Exception:
                self._recognition_busy.clear()
                logger.exception("Ошибка полного распознавания кадра #%d", item.sequence)
            finally:
                self._recognition_queue.task_done()
        logger.info("Поток полного распознавания остановлен")

    def _hybrid_tracking_loop(self) -> None:
        """Publish a tracked contour overlay for every captured frame."""
        detections: list[CardDetection] = []
        latest_diagnostics: dict[str, Any] = {}
        latest_masks: dict[str, np.ndarray] = {}
        latest_full_sequence = -1
        latest_full_ms = 0.0
        latest_full_fps = 0.0
        last_full_started: float | None = None
        tracker_ready = False

        logger.info(
            "Контурное сопровождение активно; обновление кадров непрерывное, "
            "полное распознавание — до %.1f раз/с",
            1.0 / self.recognition_interval,
        )
        while not self.stop_event.is_set():
            item = self._take(self._frame_queue)
            if item is None:
                continue
            try:
                recognition_update = None
                new_full_result = False
                while True:
                    try:
                        recognition_update = self._recognition_results.get_nowait()
                    except queue.Empty:
                        break

                if recognition_update is not None:
                    new_full_result = True
                    (
                        source_item,
                        recognized,
                        recognized_diagnostics,
                        recognized_masks,
                        latest_full_ms,
                        latest_full_fps,
                    ) = recognition_update
                    if source_item.sequence >= latest_full_sequence:
                        detections = list(recognized)
                        latest_diagnostics = recognized_diagnostics
                        latest_masks = recognized_masks
                        latest_full_sequence = source_item.sequence
                        self.detector.reset_tracking(source_item.shot.bgr, detections)
                        tracker_ready = True
                    self._recognition_busy.clear()

                started = time.perf_counter()
                if not tracker_ready:
                    self.detector.reset_tracking(item.shot.bgr, detections)
                    tracker_ready = True
                    tracking_stats = {
                        "tracked_cards": 0, "lost_cards": 0,
                        "scene_changed": True, "scene_change_ratio": 1.0,
                        "tracking_reset": True,
                    }
                else:
                    detections, tracking_stats = self.detector.track_detections(
                        item.shot.bgr, detections
                    )

                now = time.monotonic()
                elapsed_since_full = (
                    float("inf") if last_full_started is None
                    else now - last_full_started
                )
                urgent = bool(
                    tracking_stats.get("scene_changed")
                    or tracking_stats.get("lost_cards", 0) > 0
                )
                due = (
                    last_full_started is None
                    or elapsed_since_full >= self.recognition_interval
                    or urgent
                )
                allowed = (
                    last_full_started is None
                    or elapsed_since_full >= self.recognition_interval
                )
                if due and allowed and not self._recognition_busy.is_set():
                    self._recognition_busy.set()
                    last_full_started = now
                    try:
                        self._recognition_queue.put_nowait(item)
                    except queue.Full:
                        self._recognition_busy.clear()

                finished = time.perf_counter()
                tracking_ms = (finished - started) * 1000.0
                tracking_fps = self._update_completed_rate(finished)
                stats = self._pipeline_stats()

                diagnostics = dict(latest_diagnostics)
                pipeline = dict(diagnostics.get("pipeline", {}))
                pipeline.update({
                    "mode": "contour_tracking",
                    "capture_fps": round(item.capture_fps, 2),
                    "tracking_fps": round(tracking_fps, 2),
                    "full_recognition_fps": round(latest_full_fps, 2),
                    "recognition_fps": round(latest_full_fps, 2),
                    "full_recognition_interval_ms": round(self.recognition_interval * 1000.0, 1),
                    "last_full_recognition_ms": round(latest_full_ms, 2),
                    "last_full_recognition_sequence": latest_full_sequence,
                    "recognition_busy": self._recognition_busy.is_set(),
                    "recognition_queue_depth": self._recognition_queue.qsize(),
                    "tracking_ms": round(tracking_ms, 3),
                    "workers_per_stage": 1,
                    "recognition_workers": self.recognition_workers,
                    "queue_depths": {
                        "capture": self._frame_queue.qsize(),
                        "recognition": self._recognition_queue.qsize(),
                    },
                    "queue_drops": stats["queue_drops"],
                    "frame_sequence": item.sequence,
                    "pipeline_latency_ms": round(
                        (finished - item.captured_at) * 1000.0, 2
                    ),
                })
                diagnostics["pipeline"] = pipeline
                diagnostics["tracking"] = dict(tracking_stats)

                result = WorkerResult(
                    detections=detections,
                    frame=item.shot.bgr,
                    origin_x=item.shot.origin_x,
                    origin_y=item.shot.origin_y,
                    fps=tracking_fps,
                    diagnostics=diagnostics,
                    debug_masks=latest_masks,
                    capture_fps=item.capture_fps,
                    processing_ms=tracking_ms,
                    frame_sequence=item.sequence,
                )
                self._publish_latest(result)
                if new_full_result:
                    self._log_diagnostics(result)
                self._last_error = ""
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                if message != self._last_error:
                    logger.exception("Ошибка контурного сопровождения кадра #%d", item.sequence)
                    self._last_error = message
            finally:
                self._frame_queue.task_done()

    def _legacy_loop(self, worker_index: int) -> None:
        """Compatibility path for small integrations that expose only analyze/detect."""
        logger.info("Совместимый обработчик кадров %d запущен", worker_index + 1)
        while not self.stop_event.is_set():
            item = self._take(self._frame_queue)
            if item is None:
                continue
            try:
                if self.paused:
                    continue
                started = time.perf_counter()
                if callable(self._analyze):
                    if self._accepts_executor(self._analyze):
                        detections, diagnostics, debug_masks = self._analyze(
                            item.shot.bgr, executor=self._executor
                        )
                    else:
                        detections, diagnostics, debug_masks = self._analyze(item.shot.bgr)
                elif callable(self._detect):
                    detections = self._detect(item.shot.bgr)
                    diagnostics, debug_masks = {}, {}
                else:
                    raise RuntimeError("У детектора нет analyze() или detect()")

                finished = time.perf_counter()
                completed_fps = self._update_completed_rate(finished)
                diagnostics["pipeline"] = {
                    "legacy_parallel_frame_workers": self.stage_workers,
                    "recognition_workers": self.recognition_workers,
                    "pipeline_latency_ms": round(
                        (finished - item.captured_at) * 1000.0, 2
                    ),
                }
                result = WorkerResult(
                    detections=detections,
                    frame=item.shot.bgr,
                    origin_x=item.shot.origin_x,
                    origin_y=item.shot.origin_y,
                    fps=completed_fps,
                    diagnostics=diagnostics,
                    debug_masks=debug_masks,
                    capture_fps=item.capture_fps,
                    processing_ms=(finished - started) * 1000.0,
                    frame_sequence=item.sequence,
                )
                self._publish_latest(result)
                self._log_diagnostics(result)
                self._last_error = ""
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                if message != self._last_error:
                    logger.exception("Ошибка распознавания")
                    self._last_error = message
            finally:
                self._frame_queue.task_done()
        logger.info("Совместимый обработчик кадров %d остановлен", worker_index + 1)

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
            "Кадр=%s; захват=%.2f кадр/с; готовые результаты=%.2f кадр/с; "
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
                "Время этапов детектора [мс]: %s",
                ", ".join(f"{name}={value:.1f}" for name, value in timings.items()),
            )

        pipeline = diag.get("pipeline", {})
        if pipeline:
            stages = pipeline.get("stage_ms", {})
            queues = pipeline.get("queue_depths", {})
            drops = pipeline.get("queue_drops", {})
            logger.info(
                "Конвейер: prepare/geometry/recognition=%s/%s/%s мс; "
                "очереди=%s; отброшено кадров=%s; задержка=%.1f мс; "
                "потоков на этап=%s; пул OCR/контуров=%s",
                stages.get("prepare", "-"),
                stages.get("geometry", "-"),
                stages.get("recognition", "-"),
                queues or "-",
                drops or "-",
                float(pipeline.get("pipeline_latency_ms", 0.0)),
                pipeline.get("workers_per_stage", "-"),
                pipeline.get("recognition_workers", "-"),
            )

        trump = diag.get("trump", {})
        if trump.get("detected"):
            logger.info(
                "КОЗЫРЬ: %s; уверенность=%.1f%%; угол символа=%s°; область=%s",
                trump.get("suit"),
                float(trump.get("confidence", 0.0)) * 100.0,
                trump.get("rotation_degrees"),
                trump.get("symbol_bbox"),
            )
        elif trump:
            logger.info(
                "КОЗЫРЬ не определён: %s",
                trump.get("status", "unknown"),
            )

        fan = diag.get("fan_index", {})
        if fan:
            logger.info(
                "Веер: компонентов=%s; гипотез=%s; выбранных пар=%s; "
                "найдено=%s; отклонено=%s; классификация=%.1f мс",
                fan.get("components", 0),
                fan.get("geometric_hypotheses", 0),
                fan.get("selected_pairs", fan.get("pair_candidates", 0)),
                fan.get("accepted", 0),
                fan.get("rejected", 0),
                float(fan.get("classification_ms", 0.0)),
            )

    def run(self) -> None:
        capture_thread = threading.Thread(
            target=self._capture_loop,
            name="CardScreenCapture",
            daemon=True,
        )
        threads: list[threading.Thread] = [capture_thread]

        if (
            callable(getattr(self.detector, "reset_tracking", None))
            and callable(getattr(self.detector, "track_detections", None))
        ):
            threads.append(threading.Thread(
                target=self._hybrid_tracking_loop,
                name="CardContourTracking",
                daemon=True,
            ))
            threads.append(threading.Thread(
                target=self._hybrid_recognition_loop,
                name="CardFullRecognition",
                daemon=True,
            ))
            logger.info(
                "Гибридный режим: контуры обновляются на каждом кадре; "
                "полное распознавание не чаще %.1f раз/с; OCR-пул=%d",
                1.0 / self.recognition_interval,
                self.recognition_workers,
            )
        elif self._staged:
            for index in range(self.stage_workers):
                threads.append(threading.Thread(
                    target=self._prepare_loop,
                    args=(index,),
                    name=f"PrepareStage-{index + 1}",
                    daemon=True,
                ))
                threads.append(threading.Thread(
                    target=self._geometry_loop,
                    args=(index,),
                    name=f"GeometryStage-{index + 1}",
                    daemon=True,
                ))
                threads.append(threading.Thread(
                    target=self._recognition_loop,
                    args=(index,),
                    name=f"RecognitionStage-{index + 1}",
                    daemon=True,
                ))
            logger.info(
                "Трёхэтапный конвейер: по %d потока на этап; "
                "пул OCR/контуров=%d; очередь каждого этапа=%d",
                self.stage_workers,
                self.recognition_workers,
                self.queue_size,
            )
        else:
            for index in range(self.stage_workers):
                threads.append(threading.Thread(
                    target=self._legacy_loop,
                    args=(index,),
                    name=f"LegacyFrameWorker-{index + 1}",
                    daemon=True,
                ))
            logger.info(
                "Совместимый конвейер: параллельная обработка кадров=%d; пул вычислений=%d",
                self.stage_workers,
                self.recognition_workers,
            )

        self._threads = threads
        for thread in threads:
            thread.start()

        try:
            while not self.stop_event.wait(0.1):
                pass
        finally:
            self.stop_event.set()
            for thread in self._threads:
                if thread is not threading.current_thread():
                    thread.join(timeout=3.0)
            self._executor.shutdown(wait=True, cancel_futures=True)
            logger.info("Конвейер распознавания остановлен")
