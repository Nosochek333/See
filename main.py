from __future__ import annotations

import logging
import queue
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def configure_logging() -> Path:
    logs_dir = ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "card_screen_vision.log"
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(threadName)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = RotatingFileHandler(log_path, maxBytes=3_000_000, backupCount=3, encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    return log_path


def main() -> int:
    import os
    os.chdir(ROOT)
    log_path = configure_logging()
    logger = logging.getLogger("card_screen_vision")
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    logger.info("Запуск программы; версия=%s; папка=%s", version, ROOT)
    logger.info("Постоянный журнал: %s", log_path)

    # Avoid nested BLAS/OpenMP thread pools. Parallelism is controlled by
    # three bounded stage groups and one shared compute pool.
    for variable in (
        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[variable] = "1"

    try:
        import cv2
        import numpy
        from PIL import ImageGrab
        from threadpoolctl import threadpool_info, threadpool_limits
    except Exception:
        logger.exception("Не удалось загрузить библиотеки компьютерного зрения")
        print("Не удалось загрузить библиотеки компьютерного зрения.")
        print("Подробности: logs/card_screen_vision.log")
        print("Установите зависимости: py -3.13 -m pip install -r requirements.txt")
        input("Нажмите Enter для выхода...")
        return 2

    from engine.card_recognizer import CardRecognizer
    from engine.config import load_config
    from engine.detector import ScreenCardDetector
    from engine.language import choose_language
    from engine.overlay import OverlayApp
    from engine.screen_capture import enable_dpi_awareness
    from engine.template_bank import GlyphTemplateBank
    from engine.worker import CaptureWorker

    enable_dpi_awareness()
    # Keep SIMD/IPP/OpenCV optimized kernels enabled; the outer Python pipeline
    # already owns CPU parallelism, so OpenCV's nested worker pool stays at one.
    cv2.setUseOptimized(True)
    cv2.setNumThreads(1)
    blas_controller = threadpool_limits(limits=1)
    logger.info("Версии библиотек: Python=%s OpenCV=%s NumPy=%s", sys.version.split()[0], cv2.__version__, numpy.__version__)
    logger.info("OpenCV: SIMD/optimized kernels=%s; внутренних потоков=%d; параллелизм распознавания вынесен во внешний пул CPU-потоков", cv2.useOptimized(), cv2.getNumThreads())
    logger.info("Пулы BLAS/OpenMP ограничены одним потоком: %s", threadpool_info())
    from engine.screen_capture import initialize_screen_capture, shutdown_screen_capture
    logger.info("Захват экрана: %s", initialize_screen_capture())
    logger.info("Pillow доступен как резервный захват: %s", ImageGrab.__name__)
    language = choose_language(version=version)
    config = load_config(ROOT / "config.ini")
    logger.info(
        "Настройки: захват=%d мс; ширина анализа=%d; порог=%.2f; "
        "потоков на этап=%d; очередь=%d; пул OCR/контуров=%d",
        config.capture_interval_ms,
        config.processing_width,
        config.min_confidence,
        config.pipeline_workers_per_stage,
        config.pipeline_queue_size,
        config.recognition_workers,
    )

    print("\nПодготовка локальных шаблонов рангов и мастей...")
    try:
        templates = GlyphTemplateBank(extra_font_dirs=[ROOT / "assets" / "fonts_custom"])
        diagnostics = templates.diagnostics()
    except Exception:
        logger.exception("Не удалось подготовить шаблоны символов")
        raise
    logger.info("Шаблоны готовы: %s", diagnostics)
    print(
        f"Шаблоны готовы: шрифтов — {diagnostics['font_count']}, "
        f"образцов рангов — {diagnostics['rank_templates']}, "
        f"образцов мастей — {diagnostics['suit_templates']}."
    )
    print("Изображения и данные экрана никуда не отправляются: распознавание выполняется локально.\n")

    recognizer = CardRecognizer(templates)
    detector = ScreenCardDetector(recognizer, config)
    results: queue.Queue = queue.Queue(maxsize=1)
    stop_event = threading.Event()
    worker = CaptureWorker(detector, config.capture_interval_ms, results, stop_event)
    try:
        advisor_enabled = config.advisor_enabled
        logger.info("Панель Durak AI: %s", "включена" if advisor_enabled else "выключена")
        app = OverlayApp(
            language, config, worker, results, stop_event,
            advisor_enabled=advisor_enabled,
            templates=templates,
        )
        worker.start()
        app.run()
    except Exception:
        stop_event.set()
        if worker.is_alive():
            worker.join(timeout=2.0)
        logger.exception("Не удалось запустить или выполнить экранный оверлей")
        print(f"Ошибка запуска оверлея. Подробности: {log_path}")
        print("Программа рассчитана на Windows 10/11 с поддержкой Tkinter.")
        input("Нажмите Enter для выхода...")
        return 3
    shutdown_screen_capture()
    logger.info("Работа программы завершена")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
