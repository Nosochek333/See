from __future__ import annotations

from typing import Any

import cv2
import numpy as np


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
    # Ratios are measured from the supplied 1650x932 Durak.click captures,
    # so the detector scales with the browser viewport and monitor resolution.
    px1, px2 = int(width * 0.40), int(width * 0.60)
    py1, py2 = int(height * 0.53), int(height * 0.66)
    prompt_crop = frame[max(0, py1):min(height, py2), max(0, px1):min(width, px2)]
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

    bx1, bx2 = int(width * 0.42), int(width * 0.58)
    by1, by2 = int(height * 0.67), int(height * 0.80)
    button_crop = frame[max(0, by1):min(height, by2), max(0, bx1):min(width, bx2)]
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
        "take_button_region": [bx1, by1, bx2, by2],
    }
