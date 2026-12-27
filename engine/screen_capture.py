from __future__ import annotations

import logging
import sys
import threading
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageGrab


logger = logging.getLogger("card_screen_vision.screen_capture")
_DX_LOCK = threading.RLock()
_DX_CAMERA = None
_DXCAM_ATTEMPTED = False
_DXCAM_ERROR: str | None = None
_DX_ORIGIN: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class ScreenFrame:
    bgr: np.ndarray
    origin_x: int
    origin_y: int


def virtual_screen_origin() -> tuple[int, int]:
    if sys.platform == "win32":
        try:
            import ctypes
            user32 = ctypes.windll.user32
            return int(user32.GetSystemMetrics(76)), int(user32.GetSystemMetrics(77))
        except Exception:
            return 0, 0
    return 0, 0


def _primary_monitor_origin() -> tuple[int, int]:
    """Get the origin of the primary monitor captured by DXcam output 0."""
    if sys.platform != "win32":
        return 0, 0

    try:
        import ctypes

        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        class RECT(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long),
            ]

        class MONITORINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", ctypes.c_ulong),
                ("rcMonitor", RECT),
                ("rcWork", RECT),
                ("dwFlags", ctypes.c_ulong),
            ]

        user32 = ctypes.windll.user32
        monitor = user32.MonitorFromPoint(POINT(0, 0), 1)
        info = MONITORINFO()
        info.cbSize = ctypes.sizeof(MONITORINFO)
        if monitor and user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            return int(info.rcMonitor.left), int(info.rcMonitor.top)
    except Exception:
        logger.debug("Не удалось определить координаты главного монитора", exc_info=True)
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


def initialize_screen_capture() -> str:
    """Start DXcam's background Desktop Duplication capture when available."""
    global _DX_CAMERA, _DXCAM_ATTEMPTED, _DXCAM_ERROR, _DX_ORIGIN

    if sys.platform != "win32":
        return "Pillow/ImageGrab (non-Windows)"

    with _DX_LOCK:
        if _DXCAM_ATTEMPTED:
            if _DX_CAMERA is not None:
                return "DXcam / DXGI Desktop Duplication"
            return f"Pillow/ImageGrab fallback ({_DXCAM_ERROR or 'DXcam unavailable'})"

        _DXCAM_ATTEMPTED = True
        camera = None
        try:
            import dxcam

            camera = dxcam.create(output_idx=0, output_color="BGR")
            camera.start(target_fps=60, video_mode=False)
            # The captured output is fixed for the lifetime of this camera.
            # Resolve its desktop origin once instead of calling Win32 monitor APIs
            # on every frame (up to 60 times per second).
            _DX_ORIGIN = _primary_monitor_origin()
            _DX_CAMERA = camera
            logger.info("DXcam запущен: основной монитор, целевая частота захвата 60 FPS")
            return "DXcam / DXGI Desktop Duplication"
        except Exception as exc:
            _DXCAM_ERROR = f"{type(exc).__name__}: {exc}"
            logger.warning("DXcam не запустился, используется Pillow: %s", _DXCAM_ERROR)
            if camera is not None:
                try:
                    camera.release()
                except Exception:
                    pass
            _DX_CAMERA = None
            return f"Pillow/ImageGrab fallback ({_DXCAM_ERROR})"


def capture_backend_name() -> str:
    with _DX_LOCK:
        if _DX_CAMERA is not None:
            return "DXcam / DXGI Desktop Duplication"
        if sys.platform == "win32":
            return f"Pillow/ImageGrab fallback ({_DXCAM_ERROR or 'not initialized'})"
        return "Pillow/ImageGrab"


def shutdown_screen_capture() -> None:
    """Stop and release the optional DXcam instance. Safe to call more than once."""
    global _DX_CAMERA
    with _DX_LOCK:
        camera = _DX_CAMERA
        _DX_CAMERA = None

    if camera is None:
        return

    try:
        camera.stop()
    except Exception:
        pass
    try:
        release = getattr(camera, "release", None)
        if callable(release):
            release()
    except Exception:
        logger.debug("Ошибка при освобождении DXcam", exc_info=True)


def capture_screen() -> ScreenFrame | None:
    """Capture a new frame using DXcam, falling back to Pillow on failure.

    DXcam is polled in its own capture thread. If the desktop has not produced a
    new frame since the last read, None is returned so duplicate frames are not
    needlessly sent through the recognizer.
    """
    if sys.platform == "win32":
        initialize_screen_capture()
        with _DX_LOCK:
            camera = _DX_CAMERA
            origin_x, origin_y = _DX_ORIGIN

        if camera is not None:
            try:
                frame = camera.grab()
                if frame is not None:
                    # DXcam's default grab() returns an owned ndarray. Its
                    # zero-copy mode must be requested explicitly with copy=False;
                    # avoid making a second full-frame copy here.
                    bgr = frame if isinstance(frame, np.ndarray) else np.asarray(frame)
                    return ScreenFrame(
                        bgr=bgr,
                        origin_x=origin_x,
                        origin_y=origin_y,
                    )
                return None
            except Exception as exc:
                logger.warning("Ошибка DXcam, переход на Pillow: %s", exc)
                shutdown_screen_capture()
                global _DXCAM_ATTEMPTED, _DXCAM_ERROR
                with _DX_LOCK:
                    _DXCAM_ATTEMPTED = True
                    _DXCAM_ERROR = f"{type(exc).__name__}: {exc}"

    try:
        try:
            image: Image.Image = ImageGrab.grab(all_screens=True)
        except TypeError:
            image = ImageGrab.grab()
    except OSError as exc:
        raise RuntimeError(
            "Screen capture failed. On Windows, allow desktop capture and make sure "
            "the session is not locked."
        ) from exc

    rgb = np.asarray(image.convert("RGB"))
    bgr = rgb[:, :, ::-1].copy()
    origin_x, origin_y = virtual_screen_origin()
    return ScreenFrame(bgr=bgr, origin_x=origin_x, origin_y=origin_y)
