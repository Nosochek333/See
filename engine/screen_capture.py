from __future__ import annotations

import sys
import threading
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScreenFrame:
    bgr: np.ndarray
    origin_x: int
    origin_y: int


_LOCAL = threading.local()
_BACKEND_NAME = "не определён"


def get_capture_backend_name() -> str:
    return _BACKEND_NAME


def virtual_screen_origin() -> tuple[int, int]:
    if sys.platform == "win32":
        try:
            import ctypes
            user32 = ctypes.windll.user32
            return int(user32.GetSystemMetrics(76)), int(user32.GetSystemMetrics(77))
        except Exception:
            return 0, 0
    return 0, 0


def enable_dpi_awareness() -> None:
    """Make screen pixels and Tk overlay coordinates use the same DPI space on Windows."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    try:
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def _capture_mss() -> ScreenFrame:
    global _BACKEND_NAME
    import mss

    session = getattr(_LOCAL, "mss_session", None)
    if session is None:
        session = mss.mss()
        _LOCAL.mss_session = session
        _LOCAL.mss_monitor = dict(session.monitors[0])
        _BACKEND_NAME = "MSS (быстрый захват рабочего стола)"

    monitor = _LOCAL.mss_monitor
    shot = session.grab(monitor)
    bgra = np.frombuffer(shot.raw, dtype=np.uint8).reshape((shot.height, shot.width, 4))
    # MSS returns BGRA; OpenCV consumes BGR. Keep one contiguous copy only.
    bgr = np.ascontiguousarray(bgra[:, :, :3])
    return ScreenFrame(
        bgr=bgr,
        origin_x=int(monitor["left"]),
        origin_y=int(monitor["top"]),
    )


def _capture_pillow() -> ScreenFrame:
    global _BACKEND_NAME
    from PIL import Image, ImageGrab

    try:
        try:
            image: Image.Image = ImageGrab.grab(all_screens=True)
        except TypeError:
            image = ImageGrab.grab()
    except OSError as exc:
        raise RuntimeError(
            "Не удалось получить изображение рабочего стола. "
            "Разблокируй Windows и проверь разрешения захвата экрана."
        ) from exc

    rgb = np.asarray(image.convert("RGB"))
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    origin_x, origin_y = virtual_screen_origin()
    _BACKEND_NAME = "Pillow ImageGrab (резервный режим)"
    return ScreenFrame(bgr=bgr, origin_x=origin_x, origin_y=origin_y)


def capture_screen() -> ScreenFrame:
    """Capture the latest virtual desktop frame using persistent MSS, then Pillow fallback."""
    try:
        return _capture_mss()
    except ImportError:
        return _capture_pillow()
    except Exception as exc:
        # A broken MSS backend should not terminate the application. Try Pillow once.
        try:
            _LOCAL.mss_session = None
        except Exception:
            pass
        try:
            return _capture_pillow()
        except Exception as fallback_exc:
            raise RuntimeError(
                f"Сбой MSS ({type(exc).__name__}: {exc}); "
                f"резервный захват тоже не сработал ({fallback_exc})."
            ) from fallback_exc
