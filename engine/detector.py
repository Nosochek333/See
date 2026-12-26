from __future__ import annotations

from collections import Counter
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .card_recognizer import CardRecognizer, warp_card
from .config import VisionConfig


@dataclass(frozen=True)
class CardDetection:
    rank: str
    suit: str
    confidence: float
    rank_confidence: float
    suit_confidence: float
    quad: tuple[tuple[int, int], ...]
    bbox: tuple[int, int, int, int]


class ScreenCardDetector:
    """Find card-shaped rectangles and expose detailed diagnostics for each frame."""

    def __init__(self, recognizer: CardRecognizer, config: VisionConfig) -> None:
        self.recognizer = recognizer
        self.config = config

    @staticmethod
    def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        x1, y1, x2, y2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        inter = (x2 - x1) * (y2 - y1)
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        return inter / max(1.0, area_a + area_b - inter)

    @staticmethod
    def _quad_bbox(quad: np.ndarray) -> tuple[int, int, int, int]:
        xs = quad[:, 0]
        ys = quad[:, 1]
        return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

    @staticmethod
    def _candidate_masks(small: np.ndarray) -> list[tuple[str, np.ndarray]]:
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        masks: list[tuple[str, np.ndarray]] = []
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        masks.append(("otsu", otsu))
        for threshold in (150, 185, 215):
            _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
            masks.append((f"threshold_{threshold}", mask))
        edges = cv2.Canny(gray, 45, 130)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        masks.append(("edges", edges))
        return masks

    def _find_quads(self, frame: np.ndarray) -> list[np.ndarray]:
        """Geometry-only compatibility helper; returns rectangles before recognition."""
        if frame is None or frame.size == 0:
            return []
        height, width = frame.shape[:2]
        scale = min(1.0, self.config.processing_width / max(1, width))
        small = (
            cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
            if scale < 1
            else frame
        )
        sh, sw = small.shape[:2]
        screen_area = float(sw * sh)
        min_area = max(float(self.config.min_card_area), screen_area * 0.00035)
        max_area = screen_area * 0.28
        found: list[tuple[np.ndarray, float]] = []
        for _, mask in self._candidate_masks(small):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:240]:
                area = float(cv2.contourArea(contour))
                if area < min_area * 0.20 or area > max_area:
                    continue
                rect = cv2.minAreaRect(contour)
                rw, rh = rect[1]
                if rw < 2 or rh < 2:
                    continue
                ratio = min(rw, rh) / max(1.0, max(rw, rh))
                rect_area = float(rw * rh)
                fill = area / max(1.0, rect_area)
                if not (0.50 <= ratio <= 0.88 and 0.40 <= fill <= 1.25):
                    continue
                if rect_area < min_area or rect_area > max_area:
                    continue
                quad = cv2.boxPoints(rect).astype(np.float32)
                perimeter = cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    approx_quad = approx.reshape(4, 2).astype(np.float32)
                    if abs(cv2.contourArea(approx_quad)) >= rect_area * 0.60:
                        quad = approx_quad
                if scale < 1.0:
                    quad /= scale
                score = 0.55 * (1.0 - min(1.0, abs(ratio - 0.715) / 0.22)) + 0.45 * max(0.0, min(1.0, fill))
                found.append((quad, score))

        found.sort(key=lambda item: item[1], reverse=True)
        selected: list[np.ndarray] = []
        selected_boxes: list[tuple[int, int, int, int]] = []
        for quad, _score in found:
            bbox = self._quad_bbox(quad)
            duplicate = any(self._iou(bbox, prev) > 0.58 for prev in selected_boxes)
            if not duplicate:
                duplicate = any(
                    abs((bbox[0] + bbox[2]) / 2 - (prev[0] + prev[2]) / 2) < 12
                    and abs((bbox[1] + bbox[3]) / 2 - (prev[1] + prev[3]) / 2) < 12
                    for prev in selected_boxes
                )
            if duplicate:
                continue
            selected.append(quad)
            selected_boxes.append(bbox)
            if len(selected) >= self.config.max_candidates:
                break
        return selected

    @staticmethod
    def _green_table_bounds(frame: np.ndarray) -> tuple[int, int] | None:
        """Find the horizontal extent of a dominant green game table, if present."""
        if frame is None or frame.size == 0:
            return None
        height, width = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        y0 = max(0, int(height * 0.035))
        region = hsv[y0:, :]
        green = (
            (region[:, :, 0] >= 42)
            & (region[:, :, 0] <= 90)
            & (region[:, :, 1] >= 70)
            & (region[:, :, 2] >= 45)
            & (region[:, :, 2] <= 190)
        )
        column_ratio = green.mean(axis=0)
        active = np.flatnonzero(column_ratio >= 0.30)
        if active.size < int(width * 0.40):
            return None
        left, right = int(active[0]), int(active[-1] + 1)
        if right - left < int(width * 0.40):
            return None
        return left, right

    @staticmethod
    def _white_card_surface_ratio(card: np.ndarray) -> float:
        """Measure the pale face-paper area; rejects table art and most UI panels."""
        if card is None or card.size == 0:
            return 0.0
        hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
        height, width = hsv.shape[:2]
        y1, y2 = int(height * 0.06), int(height * 0.94)
        x1, x2 = int(width * 0.06), int(width * 0.94)
        inner = hsv[y1:y2, x1:x2]
        if inner.size == 0:
            return 0.0
        white = (inner[:, :, 2] > 195) & (inner[:, :, 1] < 105)
        return float(np.count_nonzero(white) / white.size)

    @staticmethod
    def _rotate_glyph(crop: np.ndarray, angle_degrees: float) -> np.ndarray:
        """Rotate a small printed glyph without clipping its corners."""
        if crop is None or crop.size == 0 or abs(angle_degrees) < 0.01:
            return crop
        height, width = crop.shape[:2]
        padding = max(5, int(round(max(height, width) * 0.24)))
        padded = cv2.copyMakeBorder(
            crop, padding, padding, padding, padding,
            cv2.BORDER_CONSTANT, value=(255, 255, 255),
        )
        ph, pw = padded.shape[:2]
        matrix = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), angle_degrees, 1.0)
        return cv2.warpAffine(
            padded, matrix, (pw, ph), flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
        )

    def _classify_fan_glyph(
        self, crop: np.ndarray, *, kind: str, allowed_suits: set[str] | None = None,
        angle_degrees: float = 0.0,
    ) -> tuple[str, float]:
        """Classify one glyph; deskew only after a geometrically plausible pair is found."""
        if crop is None or crop.size == 0:
            return "?", 0.0
        if abs(angle_degrees) >= 1.0:
            crop = self._rotate_glyph(crop, angle_degrees)
        templates = self.recognizer.templates
        if kind == "rank":
            label, confidence = templates.classify_rank(crop)
        else:
            label, confidence = templates.classify_suit(crop, allowed=allowed_suits)
        return label, float(confidence)


    def _classify_fan_component(
        self,
        crop: np.ndarray,
        allowed_suits: set[str],
        angle_degrees: float = 0.0,
    ) -> tuple[str, str, float, float]:
        """Classify rank and suit while calculating the HOG descriptor only once."""
        image = crop
        if abs(angle_degrees) >= 1.0:
            image = self._rotate_glyph(crop, angle_degrees)
        templates = self.recognizer.templates
        combined = getattr(templates, "classify_rank_and_suit", None)
        if callable(combined):
            return combined(image, allowed_suits=allowed_suits)
        rank, rank_confidence = templates.classify_rank(image)
        suit, suit_confidence = templates.classify_suit(image, allowed=allowed_suits)
        return rank, suit, float(rank_confidence), float(suit_confidence)

    @staticmethod
    def _axis_aligned_quad(bbox: tuple[int, int, int, int]) -> tuple[tuple[int, int], ...]:
        x1, y1, x2, y2 = bbox
        return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))

    def _detect_fan_indices(
        self,
        frame: np.ndarray,
        table_bounds: list[int] | None,
        existing: list[CardDetection],
        executor: Executor | None = None,
    ) -> tuple[list[CardDetection], dict[str, Any], dict[str, np.ndarray]]:
        """Read exposed rank/suit pairs in a hand fan, even if card borders overlap.

        The live path scans only the lower hand band. It does not require the table
        detector to succeed: when table bounds are missing, the lower desktop band
        remains searchable. Candidate pairs are deskewed only after their geometry
        makes them plausible, avoiding six rotations for every tiny component.
        """
        height, width = frame.shape[:2]
        if table_bounds:
            left = max(0, min(width, int(table_bounds[0])))
            right = max(left, min(width, int(table_bounds[1])))
        else:
            # Keep the fallback region on the game canvas and exclude the right browser sidebar.
            left, right = max(0, int(width * 0.02)), min(width, int(width * 0.84))

        top = max(0, int(height * 0.59))
        bottom = min(height, int(height * 0.98))
        empty_diag = {
            "enabled": True,
            "components": 0,
            "pair_candidates": 0,
            "accepted": 0,
            "rejected": 0,
            "candidates": [],
            "search_region": [left, top, right, bottom],
            "used_fallback_region": table_bounds is None,
            "reason": None,
        }
        if right - left < int(width * 0.35) or bottom - top < 60:
            empty_diag["reason"] = "hand_search_region_too_small"
            return [], empty_diag, {}

        # Crop before HSV conversion. The old code converted the entire 1080p
        # desktop and then masked it, wasting work on the browser sidebar and UI.
        roi_frame = frame[top:bottom, left:right]
        hsv = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)

        paper = ((value >= 168) & (saturation <= 138)).astype(np.uint8) * 255
        paper = cv2.dilate(
            paper, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1
        )
        red_raw = (
            ((hue <= 13) | (hue >= 167))
            & (saturation >= 55)
            & (value >= 50)
        ).astype(np.uint8) * 255
        black_raw = ((value <= 150) & (saturation <= 150)).astype(np.uint8) * 255

        # A small horizontal close joins the two printed digits of "10" while
        # keeping neighbouring card indices separate.
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
        color_masks = {
            "red": cv2.morphologyEx(
                cv2.bitwise_and(red_raw, paper), cv2.MORPH_CLOSE, close_kernel
            ),
            "black": cv2.morphologyEx(
                cv2.bitwise_and(black_raw, paper), cv2.MORPH_CLOSE, close_kernel
            ),
        }
        debug_masks: dict[str, np.ndarray] = {
            "fan_paper": paper,
            "fan_red_ink": color_masks["red"],
            "fan_black_ink": color_masks["black"],
        }

        component_overlay = roi_frame.copy()
        raw_components: list[dict[str, Any]] = []
        roi_h, roi_w = roi_frame.shape[:2]

        for color_name, mask in color_masks.items():
            count, _labels, stats, _centers = cv2.connectedComponentsWithStats(mask, 8)
            allowed = {"H", "D"} if color_name == "red" else {"S", "C"}
            for label_index in range(1, count):
                x_local, y_local, glyph_w, glyph_h, area = map(int, stats[label_index])
                if not (42 <= area <= 2500 and 5 <= glyph_w <= 88 and 9 <= glyph_h <= 82):
                    continue
                if (
                    x_local <= 0 or y_local <= 0
                    or x_local + glyph_w >= roi_w
                    or y_local + glyph_h >= roi_h
                ):
                    continue
                x, y = x_local + left, y_local + top
                crop = frame[y:y + glyph_h, x:x + glyph_w]
                if crop.size == 0:
                    continue
                raw_components.append({
                    "id": len(raw_components) + 1,
                    "color": color_name,
                    "allowed_suits": allowed,
                    "bbox": (x, y, x + glyph_w, y + glyph_h),
                    "center": (x + glyph_w / 2.0, y + glyph_h / 2.0),
                    "crop": crop,
                    "local_bbox": (x_local, y_local, x_local + glyph_w, y_local + glyph_h),
                })

        def classify_component(raw: dict[str, Any]) -> dict[str, Any]:
            rank, suit, rank_conf, suit_conf = self._classify_fan_component(
                raw["crop"], raw["allowed_suits"]
            )
            return {
                **raw,
                "rank": rank,
                "rank_confidence": float(rank_conf),
                "suit": suit,
                "suit_confidence": float(suit_conf),
            }

        if executor is not None and len(raw_components) > 1:
            components = list(executor.map(classify_component, raw_components))
        else:
            components = [classify_component(raw) for raw in raw_components]

        for comp in components:
            x1, y1, x2, y2 = comp["local_bbox"]
            draw_color = (0, 0, 255) if comp["color"] == "red" else (255, 180, 0)
            cv2.rectangle(component_overlay, (x1, y1), (x2, y2), draw_color, 1)
            cv2.putText(
                component_overlay,
                f"{comp['id']}:{comp['rank']}/{comp['suit']}",
                (x1, max(14, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                draw_color,
                1,
                cv2.LINE_AA,
            )

        # Build pair candidates before any rotation. This cuts the expensive
        # template work from dozens of six-angle searches to one deskew per
        # geometrically plausible pair.
        pair_options: list[dict[str, Any]] = []
        for rank_comp in components:
            if rank_comp["rank_confidence"] < 0.34:
                continue
            rx, ry = rank_comp["center"]
            for suit_comp in components:
                if suit_comp["id"] == rank_comp["id"] or suit_comp["color"] != rank_comp["color"]:
                    continue
                if suit_comp["suit_confidence"] < 0.34:
                    continue
                sx, sy = suit_comp["center"]
                dx, dy_signed = sx - rx, sy - ry
                dy = abs(dy_signed)
                if not (18.0 <= dx <= 105.0 and dy <= 38.0):
                    continue
                angle = float(np.degrees(np.arctan2(dy_signed, dx)))
                if abs(angle) > 29.0:
                    continue
                score = (
                    0.56 * rank_comp["rank_confidence"]
                    + 0.44 * suit_comp["suit_confidence"]
                    - dy * 0.0014
                    - abs(dx - 58.0) * 0.00042
                )
                if score < 0.36:
                    continue
                pair_options.append({
                    "rank_comp": rank_comp,
                    "suit_comp": suit_comp,
                    "score": float(score),
                    "dx": float(dx),
                    "dy": float(dy),
                    "angle": angle,
                })

        pair_options.sort(key=lambda item: item["score"], reverse=True)

        # The player's hand is normally one compact horizontal cluster. Isolated
        # pairs near the deck/sidebar are usually UI noise. Keep the dominant
        # cluster only when at least three plausible pairs exist.
        if len(pair_options) >= 4:
            centers = []
            for option in pair_options:
                rx, _ = option["rank_comp"]["center"]
                sx, _ = option["suit_comp"]["center"]
                centers.append(((rx + sx) / 2.0, option))
            centers.sort(key=lambda value: value[0])
            gap_limit = max(110.0, width * 0.075)
            groups: list[list[dict[str, Any]]] = []
            current: list[dict[str, Any]] = []
            previous_x: float | None = None
            for center_x, option in centers:
                if previous_x is not None and center_x - previous_x > gap_limit and current:
                    groups.append(current)
                    current = []
                current.append(option)
                previous_x = center_x
            if current:
                groups.append(current)
            dominant = max(groups, key=len) if groups else []
            if len(dominant) >= 3:
                dominant_ids = {id(item) for item in dominant}
                pair_options = [item for item in pair_options if id(item) in dominant_ids]

        used_components: set[int] = set()
        fan_detections: list[CardDetection] = []
        pair_reports: list[dict[str, Any]] = []
        rejected_pairs = 0
        templates = self.recognizer.templates

        for option in pair_options:
            rank_comp = option["rank_comp"]
            suit_comp = option["suit_comp"]
            if rank_comp["id"] in used_components or suit_comp["id"] in used_components:
                rejected_pairs += 1
                continue

            angle_degrees = float(option["angle"])
            # Rotate each glyph once by the angle measured between its rank and
            # suit. The same transform straightens both symbols on the card.
            deskew_rank, _rank_as_suit, deskew_rank_conf, _rank_suit_conf = self._classify_fan_component(
                rank_comp["crop"], rank_comp["allowed_suits"], angle_degrees
            )
            _suit_as_rank, deskew_suit, _suit_rank_conf, deskew_suit_conf = self._classify_fan_component(
                suit_comp["crop"], rank_comp["allowed_suits"], angle_degrees
            )

            base_rank = rank_comp["rank"]
            base_suit = suit_comp["suit"]
            base_rank_conf = float(rank_comp["rank_confidence"])
            base_suit_conf = float(suit_comp["suit_confidence"])
            base_score = float(np.sqrt(max(0.0, base_rank_conf * base_suit_conf)))
            deskew_score = float(np.sqrt(max(0.0, deskew_rank_conf * deskew_suit_conf)))
            if deskew_score >= base_score - 0.015:
                rank, suit = deskew_rank, deskew_suit
                rank_conf, suit_conf = float(deskew_rank_conf), float(deskew_suit_conf)
            else:
                rank, suit = base_rank, base_suit
                rank_conf, suit_conf = base_rank_conf, base_suit_conf

            confidence = float(np.sqrt(max(0.0, rank_conf * suit_conf)))
            if rank == "?" or suit == "?" or confidence < max(0.52, self.config.min_confidence - 0.08):
                rejected_pairs += 1
                continue

            rx, ry = rank_comp["center"]
            sx, sy = suit_comp["center"]
            dx, dy = sx - rx, sy - ry
            length = max(1.0, float(np.hypot(dx, dy)))
            ux, uy = dx / length, dy / length
            vx, vy = -uy, ux
            rank_box = rank_comp["bbox"]
            suit_box = suit_comp["bbox"]
            along_start = -(rank_box[2] - rank_box[0]) / 2.0 - 5.0
            along_end = (suit_box[2] - suit_box[0]) / 2.0 + 5.0
            half_height = max(rank_box[3] - rank_box[1], suit_box[3] - suit_box[1]) * 0.72 + 6.0
            start = np.array([rx + ux * along_start, ry + uy * along_start], dtype=np.float32)
            end = np.array([sx + ux * along_end, sy + uy * along_end], dtype=np.float32)
            quad_array = np.array([
                start - np.array([vx, vy]) * half_height,
                end - np.array([vx, vy]) * half_height,
                end + np.array([vx, vy]) * half_height,
                start + np.array([vx, vy]) * half_height,
            ], dtype=np.float32)
            bbox = self._quad_bbox(quad_array)

            # Suppress duplicate pairings that land on the same exposed index band.
            duplicate = False
            for previous in fan_detections:
                if self._iou(bbox, previous.bbox) > 0.22:
                    duplicate = True
                    break
                pcx = (previous.bbox[0] + previous.bbox[2]) / 2.0
                pcy = (previous.bbox[1] + previous.bbox[3]) / 2.0
                cx = (bbox[0] + bbox[2]) / 2.0
                cy = (bbox[1] + bbox[3]) / 2.0
                if abs(cx - pcx) < 26 and abs(cy - pcy) < 24:
                    duplicate = True
                    break
            if duplicate:
                rejected_pairs += 1
                continue

            pair_reports.append({
                "rank": rank,
                "suit": suit,
                "confidence": round(confidence, 4),
                "rank_confidence": round(rank_conf, 4),
                "suit_confidence": round(suit_conf, 4),
                "rank_bbox": list(rank_box),
                "suit_bbox": list(suit_box),
                "bbox": [int(v) for v in bbox],
                "angle_degrees": round(angle_degrees, 2),
                "status": "recognized",
                "pair_score": round(float(option["score"]), 4),
            })

            used_components.add(rank_comp["id"])
            used_components.add(suit_comp["id"])
            quad = tuple((int(round(x)), int(round(y))) for x, y in quad_array)
            fan_detections.append(CardDetection(
                rank=rank,
                suit=suit,
                confidence=confidence,
                rank_confidence=rank_conf,
                suit_confidence=suit_conf,
                quad=quad,
                bbox=bbox,
            ))
            cv2.polylines(
                component_overlay,
                [np.asarray([
                    (p[0] - left, p[1] - top) for p in quad
                ], dtype=np.int32).reshape((-1, 1, 2))],
                True,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            local_x = max(0, bbox[0] - left)
            local_y = max(15, bbox[1] - top - 3)
            cv2.putText(
                component_overlay,
                f"{rank}{suit} {confidence:.2f}",
                (local_x, local_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

        debug_masks["fan_components"] = component_overlay
        fan_diag = {
            "enabled": True,
            "search_region": [left, top, right, bottom],
            "used_fallback_region": table_bounds is None,
            "components": len(components),
            "pair_candidates": len(pair_options),
            "accepted": len(fan_detections),
            "rejected": rejected_pairs,
            "candidates": pair_reports,
        }
        return fan_detections, fan_diag, debug_masks


    def analyze(
        self,
        frame: np.ndarray,
        *,
        include_fan: bool = True,
        executor: Executor | None = None,
    ) -> tuple[list[CardDetection], dict[str, Any], dict[str, np.ndarray]]:
        """Return detections, machine-readable diagnostics, and masks for F9 reports."""
        if frame is None or frame.size == 0:
            return [], {"error": "empty_frame", "frame_shape": None, "masks": {}, "candidates": []}, {}

        height, width = frame.shape[:2]
        scale = min(1.0, self.config.processing_width / max(1, width))
        small = (
            cv2.resize(
                frame,
                (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
            if scale < 1
            else frame
        )
        sh, sw = small.shape[:2]
        screen_area = float(sw * sh)
        min_area = max(float(self.config.min_card_area), screen_area * 0.00035)
        max_area = screen_area * 0.28
        masks = self._candidate_masks(small)
        debug_masks = {name: mask for name, mask in masks}
        debug_masks["working_frame"] = small
        green_bounds_small = self._green_table_bounds(small)
        green_bounds_full = (
            [int(round(green_bounds_small[0] / scale)), int(round(green_bounds_small[1] / scale))]
            if green_bounds_small is not None else None
        )

        diagnostics: dict[str, Any] = {
            "frame_shape": [int(height), int(width), int(frame.shape[2]) if frame.ndim == 3 else 1],
            "working_shape": [int(sh), int(sw)],
            "scale": round(float(scale), 5),
            "processing_width": int(self.config.processing_width),
            "min_card_area_working_px": round(min_area, 1),
            "max_card_area_working_px": round(max_area, 1),
            "configured_min_card_area": int(self.config.min_card_area),
            "ratio_range": [0.50, 0.88],
            "fill_range": [0.40, 1.25],
            "scene_profile": "green_table" if green_bounds_small is not None else "generic",
            "green_table_bounds_full_px": green_bounds_full,
            "white_card_surface_min_ratio": 0.52,
            "masks": {},
            "candidates_before_dedup": 0,
            "candidates_after_dedup": 0,
            "candidates": [],
            "recognized": [],
        }

        found: list[dict[str, Any]] = []
        for mask_name, mask in masks:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            ordered = sorted(contours, key=cv2.contourArea, reverse=True)
            considered = ordered[:220]
            counts: Counter[str] = Counter()
            counts["contours_total"] = len(contours)
            counts["contours_examined"] = len(considered)
            counts["contours_skipped_limit"] = max(0, len(ordered) - len(considered))

            for contour in considered:
                area = float(cv2.contourArea(contour))
                if area < min_area * 0.20:
                    counts["reject_contour_too_small"] += 1
                    continue
                if area > max_area:
                    counts["reject_contour_too_large"] += 1
                    continue

                rect = cv2.minAreaRect(contour)
                rw, rh = rect[1]
                if rw < 2 or rh < 2:
                    counts["reject_degenerate_rect"] += 1
                    continue
                long_side, short_side = max(rw, rh), min(rw, rh)
                ratio = short_side / max(1.0, long_side)
                if not (0.50 <= ratio <= 0.88):
                    counts["reject_aspect_ratio"] += 1
                    continue

                rect_area = float(rw * rh)
                fill = area / max(1.0, rect_area)
                if fill < 0.40 or fill > 1.25:
                    counts["reject_fill_ratio"] += 1
                    continue
                if rect_area < min_area:
                    counts["reject_rect_too_small"] += 1
                    continue
                if rect_area > max_area:
                    counts["reject_rect_too_large"] += 1
                    continue

                quad = cv2.boxPoints(rect).astype(np.float32)
                perimeter = cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    approx_quad = approx.reshape(4, 2).astype(np.float32)
                    qarea = abs(cv2.contourArea(approx_quad))
                    if qarea >= rect_area * 0.60:
                        quad = approx_quad

                score = 0.55 * (1.0 - min(1.0, abs(ratio - 0.715) / 0.22)) + 0.45 * max(0.0, min(1.0, fill))
                if scale < 1.0:
                    quad /= scale
                bbox = self._quad_bbox(quad)
                item = {
                    "mask": mask_name,
                    "bbox": [int(v) for v in bbox],
                    "quad": [[int(x), int(y)] for x, y in quad],
                    "contour_area": round(area / (scale * scale), 1),
                    "rect_area": round(rect_area / (scale * scale), 1),
                    "ratio": round(float(ratio), 4),
                    "fill": round(float(fill), 4),
                    "score": round(float(score), 4),
                    "status": "pending_dedup",
                }
                found.append({"quad": quad, "score": score, "bbox": bbox, "diagnostic": item})
                counts["passed_geometry"] += 1

            diagnostics["masks"][mask_name] = dict(counts)

        # Keep the report bounded; the counters above still include all examined contours.
        found.sort(key=lambda item: item["score"], reverse=True)
        diagnostics["candidates_before_dedup"] = len(found)
        selected: list[dict[str, Any]] = []
        selected_boxes: list[tuple[int, int, int, int]] = []
        for candidate in found:
            bbox = candidate["bbox"]
            duplicate = any(self._iou(bbox, prev) > 0.58 for prev in selected_boxes)
            if not duplicate:
                duplicate = any(
                    abs((bbox[0] + bbox[2]) / 2 - (prev[0] + prev[2]) / 2) < 12
                    and abs((bbox[1] + bbox[3]) / 2 - (prev[1] + prev[3]) / 2) < 12
                    for prev in selected_boxes
                )
            if duplicate:
                candidate["diagnostic"]["status"] = "duplicate_overlap"
                continue
            candidate["diagnostic"]["status"] = "selected_for_recognition"
            selected.append(candidate)
            selected_boxes.append(bbox)
            if len(selected) >= self.config.max_candidates:
                break

        selected_ids = {id(item) for item in selected}
        for candidate in found:
            if id(candidate) not in selected_ids and candidate["diagnostic"]["status"] == "pending_dedup":
                candidate["diagnostic"]["status"] = "max_candidates_limit"

        diagnostics["candidates_after_dedup"] = len(selected)
        # Include the strongest 250 shape candidates for useful but bounded F9 reports.
        diagnostics["candidates"] = [item["diagnostic"] for item in found[:250]]

        results: list[CardDetection] = []
        filtered_outside_table = 0
        filtered_non_card_surface = 0
        for index, candidate in enumerate(selected):
            diagnostic = candidate["diagnostic"]
            bbox = self._quad_bbox(candidate["quad"])
            if green_bounds_full is not None:
                card_center_x = (bbox[0] + bbox[2]) / 2.0
                table_left, table_right = green_bounds_full
                if card_center_x < table_left - 10 or card_center_x > table_right + 10:
                    diagnostic["recognition_status"] = "outside_detected_green_table"
                    filtered_outside_table += 1
                    diagnostics["recognized"].append({
                        "candidate": index + 1, "bbox": diagnostic["bbox"],
                        "status": "outside_detected_green_table",
                    })
                    continue

            warped = warp_card(frame, candidate["quad"])
            if warped is None:
                diagnostic["recognition_status"] = "warp_failed"
                diagnostics["recognized"].append({"candidate": index + 1, "status": "warp_failed"})
                continue

            white_ratio = self._white_card_surface_ratio(warped)
            diagnostic["white_surface_ratio"] = round(white_ratio, 4)
            if white_ratio < 0.52:
                diagnostic["recognition_status"] = "not_white_card_surface"
                filtered_non_card_surface += 1
                diagnostics["recognized"].append({
                    "candidate": index + 1, "bbox": diagnostic["bbox"],
                    "status": "not_white_card_surface", "white_surface_ratio": round(white_ratio, 4),
                })
                continue

            recognized = self.recognizer.recognize(warped)
            diagnostic["recognized_rank"] = recognized.rank
            diagnostic["recognized_suit"] = recognized.suit
            diagnostic["confidence"] = round(float(recognized.confidence), 4)
            diagnostic["rank_confidence"] = round(float(recognized.rank_confidence), 4)
            diagnostic["suit_confidence"] = round(float(recognized.suit_confidence), 4)
            diagnostic["recognition_orientation"] = int(recognized.orientation)

            if recognized.confidence < self.config.min_confidence:
                diagnostic["recognition_status"] = "below_min_confidence"
                status = "below_min_confidence"
            elif recognized.rank == "?" or recognized.suit == "?":
                diagnostic["recognition_status"] = "unknown_rank_or_suit"
                status = "unknown_rank_or_suit"
            else:
                diagnostic["recognition_status"] = "recognized"
                status = "recognized"
                results.append(CardDetection(
                    rank=recognized.rank,
                    suit=recognized.suit,
                    confidence=recognized.confidence,
                    rank_confidence=recognized.rank_confidence,
                    suit_confidence=recognized.suit_confidence,
                    quad=tuple((int(x), int(y)) for x, y in candidate["quad"]),
                    bbox=bbox,
                ))
            diagnostics["recognized"].append({
                "candidate": index + 1,
                "bbox": diagnostic["bbox"],
                "status": status,
                "rank": recognized.rank,
                "suit": recognized.suit,
                "confidence": round(float(recognized.confidence), 4),
                "white_surface_ratio": round(white_ratio, 4),
            })

        diagnostics["filtered_outside_table"] = filtered_outside_table
        diagnostics["filtered_non_card_surface"] = filtered_non_card_surface

        if include_fan:
            fan_results, fan_diagnostics, fan_debug = self._detect_fan_indices(
                frame, green_bounds_full, [], executor=executor
            )
        else:
            fan_results = []
            fan_diagnostics = {
                "enabled": False, "components": 0, "pair_candidates": 0,
                "accepted": 0, "rejected": 0, "candidates": [],
                "reason": "handled_by_independent_hand_worker",
            }
            fan_debug = {}
        diagnostics["fan_index"] = fan_diagnostics
        debug_masks.update(fan_debug)

        merged_results = list(results)
        fan_added = 0
        fan_replaced = 0
        fan_duplicates = 0
        for fan_item in fan_results:
            center = (
                (fan_item.bbox[0] + fan_item.bbox[2]) / 2.0,
                (fan_item.bbox[1] + fan_item.bbox[3]) / 2.0,
            )
            matching: list[tuple[int, float, bool]] = []
            for existing_index, old in enumerate(merged_results):
                polygon = np.asarray(old.quad, dtype=np.float32).reshape((-1, 1, 2))
                inside_quad = cv2.pointPolygonTest(
                    polygon, (float(center[0]), float(center[1])), False
                ) >= 0
                x1, y1, x2, y2 = old.bbox
                inside_bbox = x1 - 5 <= center[0] <= x2 + 5 and y1 - 5 <= center[1] <= y2 + 5
                if inside_quad or inside_bbox:
                    same_card = old.rank == fan_item.rank and old.suit == fan_item.suit
                    area = max(1.0, float((x2 - x1) * (y2 - y1)))
                    matching.append((existing_index, area, same_card))

            if matching:
                matching.sort(key=lambda value: (value[2], -value[1]), reverse=True)
                match_index = matching[0][0]
                old = merged_results[match_index]
                same_card = old.rank == fan_item.rank and old.suit == fan_item.suit
                if same_card and fan_item.confidence > old.confidence:
                    # Keep the more useful whole-card outline but upgrade its
                    # label confidence using the exposed fan index.
                    merged_results[match_index] = CardDetection(
                        rank=fan_item.rank, suit=fan_item.suit,
                        confidence=fan_item.confidence,
                        rank_confidence=fan_item.rank_confidence,
                        suit_confidence=fan_item.suit_confidence,
                        quad=old.quad, bbox=old.bbox,
                    )
                    fan_replaced += 1
                    fan_item_status = "replaced_weaker_full_card"
                elif not same_card and fan_item.confidence >= old.confidence + 0.08:
                    merged_results[match_index] = fan_item
                    fan_replaced += 1
                    fan_item_status = "replaced_mismatched_full_card"
                else:
                    fan_duplicates += 1
                    fan_item_status = "duplicate_full_card"
            else:
                merged_results.append(fan_item)
                fan_added += 1
                fan_item_status = "recognized"

            # Pair reports are kept in the same order as the greedily selected
            # fan results, so the status is attached to the matching item.
            for report in fan_diagnostics.get("candidates", []):
                if (
                    report.get("rank") == fan_item.rank
                    and report.get("suit") == fan_item.suit
                    and report.get("bbox") == list(fan_item.bbox)
                ):
                    report["status"] = fan_item_status
                    break

        fan_diagnostics["accepted"] = fan_added + fan_replaced
        fan_diagnostics["added_to_overlay"] = fan_added
        fan_diagnostics["replaced_weaker_or_mismatched"] = fan_replaced
        fan_diagnostics["duplicates_suppressed"] = fan_duplicates

        for fan_item in fan_diagnostics.get("candidates", []):
            if fan_item.get("status") not in {
                "recognized", "replaced_weaker_full_card",
                "replaced_mismatched_full_card", "duplicate_full_card",
            }:
                continue
            fan_quad = self._axis_aligned_quad(tuple(fan_item["bbox"]))
            diagnostics["candidates"].append({
                "mask": "fan-index",
                "bbox": fan_item["bbox"],
                "quad": [list(point) for point in fan_quad],
                "status": "selected_for_recognition",
                "recognition_status": fan_item["status"],
                "recognized_rank": fan_item["rank"],
                "recognized_suit": fan_item["suit"],
                "confidence": fan_item["confidence"],
                "rank_confidence": fan_item["rank_confidence"],
                "suit_confidence": fan_item["suit_confidence"],
                "rank_component_bbox": fan_item["rank_bbox"],
                "suit_component_bbox": fan_item["suit_bbox"],
                "fan_angle_degrees": fan_item["angle_degrees"],
            })

        results = merged_results
        diagnostics["detections"] = len(results)
        results.sort(key=lambda item: (item.bbox[0], item.bbox[1]))
        return results, diagnostics, debug_masks

    def analyze_hand(
        self, frame: np.ndarray, *, executor: Executor | None = None
    ) -> tuple[list[CardDetection], dict[str, Any], dict[str, np.ndarray]]:
        """Fast hand-only path; does not run the expensive full-card contour scan."""
        if frame is None or frame.size == 0:
            return [], {"error": "empty_frame", "fan_index": {}}, {}
        detections, fan_diag, debug_masks = self._detect_fan_indices(
            frame, None, [], executor=executor
        )
        candidates = []
        for item in fan_diag.get("candidates", []):
            quad = self._axis_aligned_quad(tuple(item["bbox"]))
            candidates.append({
                "mask": "fan-index",
                "bbox": item["bbox"],
                "quad": [list(point) for point in quad],
                "status": "selected_for_recognition",
                "recognition_status": "recognized",
                "recognized_rank": item["rank"],
                "recognized_suit": item["suit"],
                "confidence": item["confidence"],
                "rank_confidence": item["rank_confidence"],
                "suit_confidence": item["suit_confidence"],
                "rank_component_bbox": item["rank_bbox"],
                "suit_component_bbox": item["suit_bbox"],
                "fan_angle_degrees": item["angle_degrees"],
            })
        diagnostics = {
            "frame_shape": [int(frame.shape[0]), int(frame.shape[1]), int(frame.shape[2])],
            "working_shape": [int(frame.shape[0]), int(frame.shape[1])],
            "scale": 1.0,
            "processing_width": self.config.processing_width,
            "scene_profile": "hand_roi",
            "green_table_bounds_full_px": None,
            "masks": {},
            "candidates_before_dedup": len(candidates),
            "candidates_after_dedup": len(candidates),
            "candidates": candidates,
            "recognized": [],
            "fan_index": fan_diag,
            "detections": len(detections),
        }
        return detections, diagnostics, debug_masks

    def detect(self, frame: np.ndarray) -> list[CardDetection]:
        """Backward-compatible simple detection API used by tests and integrations."""
        detections, _, _ = self.analyze(frame)
        return detections
