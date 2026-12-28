from __future__ import annotations

from typing import Any

import cv2
import numpy as np


# Normalized Durak.click crop around the compact action text ("Ваш ход!",
# "Бейтесь!" and equivalent turn prompts). Calibrated from the supplied
# 1919x1079 screen; scales with the captured frame size.
PROMPT_ROI = (0.470, 0.580, 0.530, 0.640)
# The blue "Беру" button is a separate control below the action prompt.
TAKE_BUTTON_ROI = (0.420, 0.670, 0.580, 0.800)


def _scaled_roi(frame: np.ndarray, normalized: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = normalized
    return (
        max(0, min(width - 1, int(round(width * x1)))),
        max(0, min(height - 1, int(round(height * y1)))),
        max(1, min(width, int(round(width * x2)))),
        max(1, min(height, int(round(height * y2)))),
    )


def detect_game_ui_state(frame: np.ndarray) -> dict[str, Any]:
    """Recognize the two central turn prompts and the blue take button.

    Durak.click renders its short action prompt in a fixed central area:
    green for "Ваш ход!" and red for "Бейтесь!". The blue pill below it is
    the optional "Беру" control. This is deliberately a UI-state detector,
    not free-form OCR, so unknown prompts are reported as unknown.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return {
            "profile": "durak_click",
            "prompt": "unknown",
            "prompt_text": None,
            "take_available": False,
            "confidence": 0.0,
            "green_pixels": 0,
            "red_pixels": 0,
            "blue_pixels": 0,
        }

    height, width = frame.shape[:2]
    # Search only the small action label region calibrated from the current
    # screenshot. This avoids classifying unrelated coloured UI elsewhere.
    px1, py1, px2, py2 = _scaled_roi(frame, PROMPT_ROI)
    prompt_crop = frame[py1:py2, px1:px2]
    if prompt_crop.size == 0:
        return {
            "profile": "durak_click",
            "prompt": "unknown",
            "prompt_text": None,
            "take_available": False,
            "confidence": 0.0,
            "green_pixels": 0,
            "red_pixels": 0,
            "blue_pixels": 0,
        }

    hsv = cv2.cvtColor(prompt_crop, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    green = (
        (hue >= 35) & (hue <= 95)
        & (saturation >= 70) & (value >= 105)
    )
    red = (
        ((hue <= 12) | (hue >= 168))
        & (saturation >= 75) & (value >= 105)
    )
    green_pixels = int(np.count_nonzero(green))
    red_pixels = int(np.count_nonzero(red))
    prompt_threshold = max(8, int(prompt_crop.shape[0] * prompt_crop.shape[1] * 0.00015))

    prompt = "unknown"
    prompt_text = None
    winning_pixels = 0
    if green_pixels >= prompt_threshold and green_pixels > red_pixels * 1.35:
        prompt = "your_turn"
        prompt_text = "Ваш ход!"
        winning_pixels = green_pixels
    elif red_pixels >= prompt_threshold and red_pixels > green_pixels * 1.35:
        prompt = "defend"
        prompt_text = "Бейтесь!"
        winning_pixels = red_pixels

    bx1, by1, bx2, by2 = _scaled_roi(frame, TAKE_BUTTON_ROI)
    button_crop = frame[by1:by2, bx1:bx2]
    blue_pixels = 0
    if button_crop.size:
        button_hsv = cv2.cvtColor(button_crop, cv2.COLOR_BGR2HSV)
        button_hue, button_saturation, button_value = cv2.split(button_hsv)
        blue_mask = (
            (button_hue >= 88) & (button_hue <= 125)
            & (button_saturation >= 90) & (button_value >= 100)
        )
        blue_pixels = int(np.count_nonzero(blue_mask))

    take_available = blue_pixels >= max(30, int(button_crop.shape[0] * button_crop.shape[1] * 0.0007)) if button_crop.size else False
    confidence = min(1.0, winning_pixels / 70.0) if prompt != "unknown" else 0.0
    return {
        "profile": "durak_click",
        "prompt": prompt,
        "prompt_text": prompt_text,
        "take_available": bool(take_available),
        "confidence": round(float(confidence), 3),
        "green_pixels": green_pixels,
        "red_pixels": red_pixels,
        "blue_pixels": blue_pixels,
        "prompt_region": [px1, py1, px2, py2],
        "prompt_roi_normalized": list(PROMPT_ROI),
        "take_button_region": [bx1, by1, bx2, by2],
    }
