from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageGrab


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


def enable_dpi_awareness() -> None:
    """Make screen pixels and Tk overlay coordinates use the same DPI space on Windows."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        # PER_MONITOR_AWARE_V2. It must be set before creating any GUI windows.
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


def capture_screen() -> ScreenFrame:
    """Capture the virtual desktop. Uses Pillow's native desktop capture backend."""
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
