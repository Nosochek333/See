from __future__ import annotations

import logging
import os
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
    file_handler = RotatingFileHandler(
        log_path, maxBytes=3_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    return log_path


def main() -> int:
    os.chdir(ROOT)
    log_path = configure_logging()
    logger = logging.getLogger("card_screen_vision")
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    logger.info("Запуск программы; версия=%s; папка=%s", version, ROOT)
    logger.info("Постоянный журнал: %s", log_path)

    try:
        import cv2
        import numpy
        from PIL import ImageGrab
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
    from engine.screen_capture import enable_dpi_awareness, get_capture_backend_name
    from engine.template_bank import GlyphTemplateBank
    from engine.worker import CaptureWorker

    enable_dpi_awareness()
    logger.info(
        "Версии библиотек: Python=%s OpenCV=%s NumPy=%s",
        sys.version.split()[0], cv2.__version__, numpy.__version__,
    )
    logger.info("Pillow ImageGrab доступен как резервный захват: %s", ImageGrab.__name__)
    cv2.setUseOptimized(True)
    cv2.setNumThreads(max(1, min(3, os.cpu_count() or 2)))

    language = choose_language(version=version)
    config = load_config(ROOT / "config.ini")
    logger.info(
        "Настройки: захват=%d мс; рука=%d мс; полный поиск=%d мс; ширина анализа=%d; порог уверенности=%.2f",
        config.capture_interval_ms,
        config.hand_interval_ms,
        config.full_scan_interval_ms,
        config.processing_width,
        config.min_confidence,
    )

    print("\nПодготовка локальных шаблонов рангов и мастей...")
    try:
        templates = GlyphTemplateBank(extra_font_dirs=[ROOT / "fonts_custom"])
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
    print("Изображения экрана никуда не отправляются: анализ выполняется локально.\n")

    recognizer = CardRecognizer(templates)
    detector = ScreenCardDetector(recognizer, config)
    results: queue.Queue = queue.Queue(maxsize=1)
    stop_event = threading.Event()
    worker = CaptureWorker(
        detector,
        config.capture_interval_ms,
        results,
        stop_event,
        hand_interval_ms=config.hand_interval_ms,
        full_scan_interval_ms=config.full_scan_interval_ms,
    )

    try:
        app = OverlayApp(language, config, worker, results, stop_event)
        worker.start()
        logger.info(
            "Целевые частоты: захват %.1f Гц; рука %.1f Гц; полный поиск %.1f Гц; бэкенд=%s",
            1000.0 / config.capture_interval_ms,
            1000.0 / config.hand_interval_ms,
            1000.0 / config.full_scan_interval_ms,
            get_capture_backend_name(),
        )
        app.run()
    except Exception:
        stop_event.set()
        if worker.is_alive():
            worker.join(timeout=3.0)
        logger.exception("Не удалось запустить или выполнить экранный оверлей")
        print(f"Ошибка запуска оверлея. Подробности: {log_path}")
        print("Программа рассчитана на Windows 10/11 с поддержкой Tkinter.")
        input("Нажмите Enter для выхода...")
        return 3

    logger.info("Работа программы завершена")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
