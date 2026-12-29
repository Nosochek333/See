from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any
from concurrent.futures import Executor
import threading
import time

import cv2
import numpy as np

from .card_recognizer import CardRecognizer, warp_card
from .config import DEFAULT_TRUMP_ROI, VisionConfig
from .game_ui import detect_game_ui_state


# Legacy box for older Durak.click layouts. The active ROI is loaded from
# config.ini [trump_detection] and may be adjusted without editing Python.
LEGACY_DURAK_CLICK_TRUMP_ROI = (0.032, 0.235, 0.067, 0.305)


def _rotate_bbox_ccw(
    bbox: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    angle: int,
) -> tuple[int, int, int, int]:
    """Rotate an exclusive xyxy box using the same convention as np.rot90."""
    x1, y1, x2, y2 = bbox
    height, width = image_shape[:2]
    points = (
        (x1, y1), (max(x1, x2 - 1), y1),
        (x1, max(y1, y2 - 1)), (max(x1, x2 - 1), max(y1, y2 - 1)),
    )
    k = (angle // 90) % 4
    rotated = []
    for x, y in points:
        if k == 1:
            rotated.append((y, width - 1 - x))
        elif k == 2:
            rotated.append((width - 1 - x, height - 1 - y))
        elif k == 3:
            rotated.append((height - 1 - y, x))
        else:
            rotated.append((x, y))
    xs = [point[0] for point in rotated]
    ys = [point[1] for point in rotated]
    return min(xs), min(ys), max(xs) + 1, max(ys) + 1


def _projection_peaks(mask: np.ndarray) -> tuple[int, list[int], np.ndarray]:
    """Count separated rounded lobes in a binary suit silhouette."""
    if mask is None or mask.size == 0:
        return 0, [], np.zeros(0, dtype=np.float32)
    # The upper 48% contains the characteristic head/lobes. Excluding
    # the lower stem and point keeps a heart's two lobes separate and makes
    # the three visible club petals countable even when the lower half is cut.
    upper_band = mask[:max(1, int(round(mask.shape[0] * 0.48))), :]
    projection = np.count_nonzero(upper_band, axis=0).astype(np.float32)
    if projection.size >= 5:
        kernel = np.ones(5, dtype=np.float32) / 5.0
        projection = np.convolve(projection, kernel, mode="same")
    peak_limit = float(projection.max(initial=0.0))
    if peak_limit <= 0:
        return 0, [], projection
    min_strength = max(1.0, peak_limit * 0.22)
    min_gap = max(2, int(round(mask.shape[1] * 0.16)))
    candidates = [
        index for index in range(1, max(1, len(projection) - 1))
        if projection[index] >= min_strength
        and projection[index] >= projection[index - 1]
        and projection[index] >= projection[index + 1]
    ]
    peaks: list[int] = []
    for index in sorted(candidates, key=lambda item: projection[item], reverse=True):
        if all(abs(index - old) >= min_gap for old in peaks):
            peaks.append(index)
    peaks.sort()
    return len(peaks), peaks, projection


def _build_trump_face_mask(paper_mask: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Build the interior of the exposed card face, excluding the deck/background.

    A simple dilation around white paper also admits nearby black pixels from
    the deck back. On Durak.click that makes the large suit pip touch the deck
    artwork and turns it into an oversized component which is later discarded.
    The convex hull of the largest paper region estimates the visible card face;
    a one-pixel inset keeps the printed glyphs while dropping its antialiased edge.
    """
    binary = (paper_mask > 0).astype(np.uint8)
    empty = np.zeros_like(binary)
    if binary.size == 0:
        return empty, {"reason": "empty_paper_mask"}

    closed = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
        iterations=1,
    )
    count, labels, stats, _centres = cv2.connectedComponentsWithStats(closed, 8)
    if count <= 1:
        return empty, {"reason": "paper_component_missing"}

    component_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, width, height, area = map(int, stats[component_id])
    component = (labels == component_id).astype(np.uint8)
    if area < max(30, int(binary.size * 0.02)):
        return empty, {
            "reason": "paper_component_too_small",
            "paper_area": area,
        }

    contours, _hierarchy = cv2.findContours(
        component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return empty, {"reason": "paper_contour_missing", "paper_area": area}

    contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(contour)
    face = np.zeros_like(binary)
    cv2.fillConvexPoly(face, hull, 1)
    hull_area = int(np.count_nonzero(face))
    if hull_area < area or hull_area > int(binary.size * 0.70):
        face = component.copy()
        hull_area = int(np.count_nonzero(face))
        method = "largest_paper_component"
    else:
        method = "paper_convex_hull"

    face = cv2.erode(
        face,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )
    return face, {
        "method": method,
        "paper_area": area,
        "face_area": int(np.count_nonzero(face)),
        "face_bbox": [x, y, x + width, y + height],
        "hull_to_paper_ratio": round(hull_area / max(1.0, float(area)), 4),
    }


def _classify_partial_trump_suit(
    suit_mask: np.ndarray, family: str
) -> tuple[str | None, float, dict[str, Any]]:
    """Classify exposed suit fragments using the four visual patterns.

    The caller rotates the mask to the rank's upright orientation and has
    already separated red from black ink. Hearts need two rounded lobes with
    a visible cleft; clubs need a dominant centre petal plus two smaller side
    petals; spades/diamonds need a complete, compact angular triangle.
    Ambiguous fragments are deliberately left unknown.
    """
    if suit_mask is None or suit_mask.size == 0:
        return None, 0.0, {"reason": "empty_suit_crop"}
    if min(suit_mask.shape[:2]) < 4:
        return None, 0.0, {
            "reason": "suit_crop_too_thin",
            "crop_shape": list(suit_mask.shape[:2]),
        }

    binary = (suit_mask > 0).astype(np.uint8) * 255
    count, labels, stats, _centres = cv2.connectedComponentsWithStats(binary, 8)
    clean = np.zeros_like(binary)
    visible_components = 0
    visible_area = 0
    minimum_area = max(2, int(binary.size * 0.0015))
    for component_id in range(1, count):
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        if area < minimum_area:
            continue
        clean[labels == component_id] = 255
        visible_components += 1
        visible_area += area

    if visible_area < max(7, int(binary.size * 0.012)):
        return None, 0.0, {
            "reason": "too_few_visible_ink_pixels",
            "visible_area": visible_area,
            "components": visible_components,
        }

    closed = cv2.morphologyEx(
        clean, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    closed_count, _closed_labels, closed_stats, closed_centres = (
        cv2.connectedComponentsWithStats(closed, 8)
    )
    closed_components = []
    for component_id in range(1, closed_count):
        bx, by, box_w, box_h, area = map(int, closed_stats[component_id])
        if area <= 0:
            continue
        closed_components.append({
            "bbox": [bx, by, bx + box_w, by + box_h],
            "area": area,
            "centroid": [
                round(float(closed_centres[component_id][0]), 2),
                round(float(closed_centres[component_id][1]), 2),
            ],
            "aspect": round(box_w / max(1.0, float(box_h)), 4),
        })
    peaks, peak_positions, projection = _projection_peaks(closed)
    peak_strengths = [
        float(projection[position]) for position in peak_positions
    ]

    contour_list, _hierarchy = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    largest = max(contour_list, key=cv2.contourArea) if contour_list else None
    polygon_vertices = 0
    solidity = 0.0
    aspect = 0.0
    fill_ratio = 0.0
    touches_crop_border = False
    if largest is not None:
        perimeter = cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, max(1.0, perimeter * 0.035), True)
        polygon_vertices = len(approx)
        contour_area = float(cv2.contourArea(largest))
        hull_area = float(cv2.contourArea(cv2.convexHull(largest)))
        solidity = contour_area / max(1.0, hull_area)
        bx, by, box_w, box_h = cv2.boundingRect(largest)
        aspect = box_w / max(1.0, float(box_h))
        fill_ratio = contour_area / max(1.0, float(box_w * box_h))
        touches_crop_border = (
            bx <= 1 or by <= 1
            or bx + box_w >= closed.shape[1] - 1
            or by + box_h >= closed.shape[0] - 1
        )

    # Two strong lobes plus a dip between them are the distinctive heart cue.
    heart_valley_ratio: float | None = None
    heart_cleft = False
    if len(peak_positions) >= 2:
        left_peak = peak_positions[0]
        right_peak = peak_positions[-1]
        left_strength = float(projection[left_peak])
        right_strength = float(projection[right_peak])
        if right_peak - left_peak >= max(3, int(round(closed.shape[1] * 0.14))):
            valley = projection[left_peak + 1:right_peak]
            if valley.size:
                heart_valley_ratio = float(
                    np.min(valley) / max(1.0, min(left_strength, right_strength))
                )
                heart_cleft = (
                    min(left_strength, right_strength)
                    >= float(projection.max(initial=0.0)) * 0.40
                    and heart_valley_ratio <= 0.92
                )

    # A club has one complete centre petal and two smaller visible side petals.
    club_petals = False
    club_peak_data: list[float] = []
    if len(peak_positions) >= 3:
        strongest_three = sorted(
            peak_positions, key=lambda item: float(projection[item]), reverse=True
        )[:3]
        strongest_three.sort()
        club_peak_data = [
            float(projection[position]) for position in strongest_three
        ]
        left_x, centre_x, right_x = strongest_three
        centre_strength = club_peak_data[1]
        side_ratio = min(club_peak_data[0], club_peak_data[2]) / max(
            1.0, centre_strength
        )
        club_petals = (
            right_x - left_x >= max(3, int(round(closed.shape[1] * 0.34))
            )
            and centre_x - left_x >= max(2, int(round(closed.shape[1] * 0.12))
            )
            and right_x - centre_x >= max(2, int(round(closed.shape[1] * 0.12))
            )
            and centre_strength >= max(club_peak_data[0], club_peak_data[2])
            and side_ratio >= 0.20
        )

    # The triangular pip remains fully visible even when the card itself is
    # half covered. A cut-off triangle or loose irregular blob is not enough.
    triangle_like = (
        largest is not None
        and 3 <= polygon_vertices <= 5
        and solidity >= 0.82
        and 0.30 <= fill_ratio <= 0.78
        and 0.45 <= aspect <= 1.80
        # The exposed trump may show only a portion of the large suit pip.
        # Require a substantial, compact silhouette, but measure it against
        # the local suit window rather than demanding 12% of the whole window.
        and visible_area >= max(40, int(binary.size * 0.04))
        and not touches_crop_border
        and len(closed_components) == 1
    )

    if family == "red":
        if heart_cleft:
            suit, confidence, rule = "H", 0.84, "two_rounded_heart_lobes_and_cleft"
        elif triangle_like:
            suit, confidence, rule = "D", 0.84, "complete_red_triangle"
        else:
            suit, confidence, rule = None, 0.0, "red_fragment_not_distinctive"
    else:
        if club_petals:
            suit, confidence, rule = "C", 0.84, "one_full_and_two_partial_club_petals"
        elif triangle_like:
            suit, confidence, rule = "S", 0.84, "complete_black_triangle"
        else:
            suit, confidence, rule = None, 0.0, "black_fragment_not_distinctive"

    return suit, confidence, {
        "rule": rule,
        "visible_area": visible_area,
        "components": visible_components,
        "closed_components": closed_components,
        "projection_peaks": peaks,
        "peak_positions": peak_positions,
        "peak_strengths": [round(value, 3) for value in peak_strengths],
        "club_peak_strengths": [round(value, 3) for value in club_peak_data],
        "polygon_vertices": polygon_vertices,
        "solidity": round(solidity, 4),
        "aspect": round(aspect, 4),
        "fill_ratio": round(fill_ratio, 4),
        "touches_crop_border": touches_crop_border,
        "triangle_like": triangle_like,
        "heart_cleft": heart_cleft,
        "heart_valley_ratio": (
            round(heart_valley_ratio, 4)
            if heart_valley_ratio is not None else None
        ),
        "club_petals": club_petals,
        "ink_pixels": int(np.count_nonzero(closed)),
    }


@dataclass(frozen=True)
class CardDetection:
    rank: str
    suit: str
    confidence: float
    rank_confidence: float
    suit_confidence: float
    quad: tuple[tuple[int, int], ...]
    bbox: tuple[int, int, int, int]
    # Centre of the exposed rank/suit index; full-card geometry may extend
    # well below it when the hand is heavily overlapped.
    anchor: tuple[float, float] | None = None
    # Explicit visual zone: hand, table, or unknown.
    zone: str = "unknown"


@dataclass(slots=True)
class PreparedAnalysis:
    frame: np.ndarray
    scale: float
    green_bounds_full: list[int] | None
    min_area: float
    max_area: float
    masks: list[tuple[str, np.ndarray]]
    diagnostics: dict[str, Any]
    debug_masks: dict[str, np.ndarray]
    analysis_started: float
    preprocess_finished: float


@dataclass(slots=True)
class CandidateAnalysis:
    prepared: PreparedAnalysis
    selected: list[dict[str, Any]]
    contours_finished: float


class ScreenCardDetector:
    """Find card-shaped rectangles and expose detailed diagnostics for each frame."""

    def __init__(self, recognizer: CardRecognizer, config: VisionConfig) -> None:
        self.recognizer = recognizer
        self.config = config

        self._tracking_gray: np.ndarray | None = None
        self._tracking_scale = 1.0
        self._zones_lock = threading.RLock()
        self._hand_zone = tuple(getattr(config, "hand_zone", (0.08, 0.68, 0.92, 0.95)))
        self._table_zone = tuple(getattr(config, "table_zone", (0.08, 0.28, 0.92, 0.68)))
        self._zones_custom = bool(getattr(config, "zones_custom", False))

    def get_zones(self) -> dict[str, tuple[float, float, float, float]]:
        lock = getattr(self, "_zones_lock", None)
        if lock is None:
            return {
                "hand": tuple(getattr(self, "_hand_zone", getattr(self.config, "hand_zone", (0.08, 0.68, 0.92, 0.95)))),
                "table": tuple(getattr(self, "_table_zone", getattr(self.config, "table_zone", (0.08, 0.28, 0.92, 0.68)))),
            }
        with lock:
            return {"hand": tuple(self._hand_zone), "table": tuple(self._table_zone)}

    def set_zones(self, hand_zone, table_zone) -> dict[str, tuple[float, float, float, float]]:
        def normalize(value):
            if len(value) != 4:
                raise ValueError("Зона должна содержать x1, y1, x2, y2.")
            x1, y1, x2, y2 = (float(item) for item in value)
            x1 = max(0.0, min(0.95, x1))
            y1 = max(0.0, min(0.95, y1))
            x2 = max(x1 + 0.05, min(1.0, x2))
            y2 = max(y1 + 0.05, min(1.0, y2))
            return (x1, y1, x2, y2)

        hand = normalize(hand_zone)
        table = normalize(table_zone)
        if not hasattr(self, "_zones_lock"):
            self._zones_lock = threading.RLock()
        with self._zones_lock:
            self._hand_zone = hand
            self._table_zone = table
            self._zones_custom = True
            return {"hand": tuple(hand), "table": tuple(table)}

    def get_zone_rectangles(self, frame_shape) -> dict[str, tuple[int, int, int, int]]:
        height, width = int(frame_shape[0]), int(frame_shape[1])
        native_widescreen = width >= 1200 and height >= 700 and width / max(1, height) >= 1.55
        zones = self.get_zones()
        custom = bool(getattr(self, "_zones_custom", getattr(self.config, "zones_custom", False)))
        rectangles = {}
        for name, zone in zones.items():
            x1, y1, x2, y2 = zone
            # Keep old 4:3 fixtures calibrated while allowing user-defined zones
            # to override those defaults on every aspect ratio.
            if not custom and not native_widescreen:
                x1, x2 = 0.0, 1.0
                y1 = 0.57 if name == "hand" else 0.30
            rectangles[name] = (
                max(0, min(width - 1, int(round(x1 * width)))),
                max(0, min(height - 1, int(round(y1 * height)))),
                max(1, min(width, int(round(x2 * width)))),
                max(1, min(height, int(round(y2 * height)))),
            )
        return rectangles

    def zone_for_point(self, x: float, y: float, frame_shape) -> str | None:
        height, width = int(frame_shape[0]), int(frame_shape[1])
        hits = []
        for name, (x1, y1, x2, y2) in self.get_zone_rectangles(frame_shape).items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                distance = (
                    ((x - cx) / max(1.0, width)) ** 2
                    + ((y - cy) / max(1.0, height)) ** 2
                )
                hits.append((distance, name))
        return min(hits)[1] if hits else None

    @staticmethod
    def _tracking_view(frame: np.ndarray) -> tuple[np.ndarray, float]:
        """Build a lightweight grayscale image for optical-flow contour tracking."""
        height, width = frame.shape[:2]
        scale = min(1.0, 960.0 / max(1, width))
        if scale < 1.0:
            tracking_frame = cv2.resize(
                frame,
                (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            tracking_frame = frame
        if tracking_frame.ndim == 2:
            gray = tracking_frame
        else:
            gray = cv2.cvtColor(tracking_frame, cv2.COLOR_BGR2GRAY)
        return gray, scale

    def reset_tracking(self, frame: np.ndarray, detections: list[CardDetection] | None = None) -> None:
        """Reset optical-flow history after a full recognition pass."""
        if frame is None or frame.size == 0:
            self._tracking_gray = None
            self._tracking_scale = 1.0
            return
        self._tracking_gray, self._tracking_scale = self._tracking_view(frame)

    def track_detections(
        self, frame: np.ndarray, detections: list[CardDetection]
    ) -> tuple[list[CardDetection], dict[str, Any]]:
        """Update card quadrilaterals without re-reading rank or suit glyphs.

        A small grayscale frame and sparse Lucas-Kanade flow keep this stage cheap.
        The rank/suit anchor is tracked alongside the four corners so partially
        overlapped fan cards do not depend on invisible outer card corners.
        """
        if frame is None or frame.size == 0:
            return [], {
                "tracked_cards": 0, "lost_cards": len(detections),
                "scene_changed": True, "scene_change_ratio": 1.0,
            }

        gray, scale = self._tracking_view(frame)
        previous = self._tracking_gray
        if previous is None or previous.shape != gray.shape:
            self._tracking_gray = gray
            self._tracking_scale = scale
            return list(detections), {
                "tracked_cards": 0, "lost_cards": 0,
                "scene_changed": True, "scene_change_ratio": 1.0,
                "tracking_reset": True,
            }

        # No full-frame scene-difference scan here: optical flow only follows
        # known card geometry. Full recognition runs continuously in the worker.
        self._tracking_gray = gray
        self._tracking_scale = scale

        if not detections:
            return [], {
                "tracked_cards": 0, "lost_cards": 0,
                "scene_changed": False,
                "scene_change_ratio": 0.0,
            }

        all_points: list[list[float]] = []
        for detection in detections:
            quad = np.asarray(detection.quad, dtype=np.float32).reshape(4, 2)
            anchor = detection.anchor or (
                (detection.bbox[0] + detection.bbox[2]) / 2.0,
                (detection.bbox[1] + detection.bbox[3]) / 2.0,
            )
            points = np.vstack((
                quad,
                np.asarray([[anchor[0], anchor[1]]], dtype=np.float32),
            ))
            all_points.extend((points * scale).tolist())

        tracked_points = status = errors = None
        if all_points:
            try:
                source_points = np.asarray(all_points, dtype=np.float32).reshape(-1, 1, 2)
                forward_points, forward_status, forward_error = cv2.calcOpticalFlowPyrLK(
                    previous, gray, source_points, None,
                    winSize=(21, 21), maxLevel=2,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 18, 0.03),
                )
                if forward_points is not None and forward_status is not None:
                    backward_points, backward_status, backward_error = cv2.calcOpticalFlowPyrLK(
                        gray, previous, forward_points, None,
                        winSize=(21, 21), maxLevel=2,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 18, 0.03),
                    )
                    if backward_points is not None and backward_status is not None:
                        round_trip = np.linalg.norm(
                            backward_points[:, 0, :] - source_points[:, 0, :], axis=1
                        )
                        status = (
                            forward_status.astype(bool)
                            & backward_status.astype(bool)
                            & (round_trip.reshape(-1, 1) <= 1.5)
                        ).astype(np.uint8)
                        tracked_points = forward_points
                        errors = np.maximum(
                            forward_error if forward_error is not None else 0.0,
                            backward_error if backward_error is not None else 0.0,
                        )
            except cv2.error:
                tracked_points = status = errors = None

        height, width = gray.shape[:2]
        updated: list[CardDetection] = []
        tracked_count = 0
        lost_count = 0
        for index, detection in enumerate(detections):
            displacement = None
            if tracked_points is not None and status is not None:
                start = index * 5
                end = start + 5
                old_points = np.asarray(all_points[start:end], dtype=np.float32)
                new_points = tracked_points[start:end, 0, :]
                valid = status[start:end, 0].astype(bool)
                if errors is not None:
                    valid &= errors[start:end, 0] < 45.0
                valid &= (
                    (new_points[:, 0] >= 0) & (new_points[:, 0] < width)
                    & (new_points[:, 1] >= 0) & (new_points[:, 1] < height)
                )
                # Use a robust consensus over all four corners and the index anchor.
                # A single LK point drifting onto another card must never drag the box.
                if int(np.count_nonzero(valid)) >= 3:
                    vectors = new_points[valid] - old_points[valid]
                    median = np.median(vectors, axis=0)
                    residuals = np.linalg.norm(vectors - median, axis=1)
                    inliers = residuals <= 2.5
                    if int(np.count_nonzero(inliers)) >= 3:
                        displacement = np.median(vectors[inliers], axis=0)

            if displacement is None:
                # A missing flow point is not proof that the card vanished.
                # Keep the last box until the next continuous full analysis.
                dx = dy = 0.0
                lost_count += 1
            else:
                dx = float(displacement[0]) / scale
                dy = float(displacement[1]) / scale
                # Large one-frame jumps are almost always a bad feature match.
                # Keep the last stable rectangle; the next full pass will refresh it.
                max_step = min(48.0, max(18.0, max(frame.shape[:2]) * 0.025))
                if abs(dx) > max_step or abs(dy) > max_step:
                    lost_count += 1
                    dx = dy = 0.0

            shift_x = int(round(dx))
            shift_y = int(round(dy))
            quad = tuple(
                (int(round(point[0] + shift_x)), int(round(point[1] + shift_y)))
                for point in detection.quad
            )
            x1, y1, x2, y2 = detection.bbox
            bbox = (x1 + shift_x, y1 + shift_y, x2 + shift_x, y2 + shift_y)
            anchor = (
                (detection.anchor[0] + dx, detection.anchor[1] + dy)
                if detection.anchor is not None else None
            )
            updated.append(CardDetection(
                rank=detection.rank,
                suit=detection.suit,
                confidence=detection.confidence,
                rank_confidence=detection.rank_confidence,
                suit_confidence=detection.suit_confidence,
                quad=quad,
                bbox=bbox,
                anchor=anchor,
                zone=detection.zone,
            ))
            tracked_count += 1

        return updated, {
            "tracked_cards": tracked_count,
            "lost_cards": lost_count,
            "scene_changed": False,
            "scene_change_ratio": 0.0,
        }


    @staticmethod
    def _select_non_conflicting_pairs(
        options: list[dict[str, Any]], *, max_states: int = 4096,
        max_pairs: int | None = None,
    ) -> list[dict[str, Any]]:
        """Choose a globally compatible set of rank/suit pairs.

        Greedy matching can consume a central glyph with the wrong neighbour
        and thereby hide two correct cards. This bounded weighted matching
        considers combinations while ensuring that no component is reused.
        """
        if not options:
            return []
        ordered = sorted(options, key=lambda item: float(item["score"]), reverse=True)
        states: dict[int, tuple[float, tuple[int, ...]]] = {0: (0.0, ())}
        for option_index, option in enumerate(ordered):
            rank_id = int(option["rank_comp"]["id"]) - 1
            suit_id = int(option["suit_comp"]["id"]) - 1
            if rank_id < 0 or suit_id < 0 or rank_id == suit_id:
                continue
            pair_mask = (1 << rank_id) | (1 << suit_id)
            updated = dict(states)
            score = float(option["score"])
            for used_mask, (total_score, chosen) in states.items():
                if used_mask & pair_mask:
                    continue
                if max_pairs is not None and len(chosen) >= max_pairs:
                    continue
                new_mask = used_mask | pair_mask
                new_value = (total_score + score, chosen + (option_index,))
                current = updated.get(new_mask)
                if current is None or (
                    new_value[0], len(new_value[1])
                ) > (
                    current[0], len(current[1])
                ):
                    updated[new_mask] = new_value

            if len(updated) > max_states:
                kept = sorted(
                    updated.items(),
                    key=lambda item: (item[1][0], len(item[1][1])),
                    reverse=True,
                )[:max_states]
                updated = dict(kept)
            states = updated

        _mask, (_score, chosen_indices) = max(
            states.items(),
            key=lambda item: (item[1][0], len(item[1][1])),
        )
        return [ordered[index] for index in chosen_indices]

    @staticmethod
    def _fan_card_quad(
        rank_bbox: tuple[int, int, int, int],
        suit_bbox: tuple[int, int, int, int],
        angle_degrees: float,
        layout: str = "horizontal",
    ) -> np.ndarray:
        """Estimate the full card footprint from its exposed left/top index."""
        theta = np.radians(float(angle_degrees))
        along = np.asarray([np.cos(theta), np.sin(theta)], dtype=np.float32)
        down = np.asarray([-np.sin(theta), np.cos(theta)], dtype=np.float32)

        rx1, ry1, rx2, ry2 = rank_bbox
        sx1, sy1, sx2, sy2 = suit_bbox
        if layout == "vertical":
            # The target game's cards show rank above suit in the LEFT corner.
            # Their separation follows the card's long axis, not its top edge.
            rank_center = np.asarray(
                [(rx1 + rx2) * 0.5, (ry1 + ry2) * 0.5], dtype=np.float32
            )
            suit_center = np.asarray(
                [(sx1 + sx2) * 0.5, (sy1 + sy2) * 0.5], dtype=np.float32
            )
            projected_span = float(np.dot(suit_center - rank_center, down))
            card_height = float(np.clip(projected_span * 2.65, 102.0, 190.0))
            card_width = card_height * 0.69
            top_left = (
                rank_center
                - along * ((rx2 - rx1) * 0.5 + 5.0)
                - down * ((ry2 - ry1) * 0.5 + 5.0)
            )
        else:
            rank_top_left = np.asarray([rx1, ry1], dtype=np.float32)
            suit_top_right = np.asarray([sx2, sy2], dtype=np.float32)
            projected_span = float(np.dot(suit_top_right - rank_top_left, along))
            card_width = float(np.clip(projected_span + 12.0, 52.0, 138.0))
            card_height = card_width / 0.69
            top_left = rank_top_left - along * 4.0 - down * 4.0

        top_right = top_left + along * card_width
        bottom_right = top_right + down * card_height
        bottom_left = top_left + down * card_height
        return np.asarray(
            [top_left, top_right, bottom_right, bottom_left],
            dtype=np.float32,
        )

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
            contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:800]:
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
        # A fan card can be rotated by more than 30 degrees. Keep generous
        # margins so the corners of thin rank/suit glyphs are not clipped.
        padding = max(7, int(round(max(height, width) * 0.42)))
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
        self, crop: np.ndarray, *, kind: str, allowed_suits: set[str] | None = None
    ) -> tuple[str, float]:
        """Compatibility classifier with a small, bounded rotation retry."""
        templates = self.recognizer.templates
        if kind == "rank":
            best_label, best_confidence = templates.classify_rank(crop)
            classify = lambda image: templates.classify_rank(image)
        else:
            best_label, best_confidence = templates.classify_suit(crop, allowed=allowed_suits)
            classify = lambda image: templates.classify_suit(image, allowed=allowed_suits)

        if best_confidence < 0.76:
            for angle in (-18, 18):
                rotated = self._rotate_glyph(crop, angle)
                label, confidence = classify(rotated)
                if confidence > best_confidence:
                    best_label, best_confidence = label, confidence
        return best_label, float(best_confidence)

    def _classify_fan_glyph_pair(
        self, crop: np.ndarray, allowed_suits: set[str]
    ) -> tuple[str, float, str, float]:
        """Classify both roles from one HOG vector; only retry ambiguous glyphs."""
        templates = self.recognizer.templates
        (rank, rank_conf), (suit, suit_conf) = templates.classify_both(
            crop, allowed_suits=allowed_suits
        )

        # The old implementation ran six rotations for almost every component
        # and extracted HOG twice (once for rank, once for suit). Retry only
        # ambiguous glyphs, at the two useful fan-angle extremes, sharing each
        # rotated HOG vector between both classifiers.
        if min(rank_conf, suit_conf) < 0.76:
            for angle in (-18, 18):
                rotated = self._rotate_glyph(crop, angle)
                rotated_rank, rotated_suit = templates.classify_both(
                    rotated, allowed_suits=allowed_suits
                )
                if rotated_rank[1] > rank_conf:
                    rank, rank_conf = rotated_rank
                if rotated_suit[1] > suit_conf:
                    suit, suit_conf = rotated_suit

        return rank, float(rank_conf), suit, float(suit_conf)

    @staticmethod
    def _axis_aligned_quad(bbox: tuple[int, int, int, int]) -> tuple[tuple[int, int], ...]:
        x1, y1, x2, y2 = bbox
        return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))

    def _detect_trump_suit(
        self, frame: np.ndarray
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Read the exposed trump suit beside the blue deck back at screen-left.

        The game keeps the trump card partially exposed under the deck. Its
        suit glyph is the part that remains visible to the right of the blue
        card back. We only report a trump when that deck marker is actually
        present; an ordinary played card elsewhere on the table is not a
        reliable indication of the trump suit.
        """
        # Durak.click uses a black deck and the manually calibrated ROI.
        # Inspect the exact user-selected window first. If it contains a pale
        # card face but its glyphs are ambiguous, do not guess from elsewhere.
        durak_diag, durak_debug = self._detect_durak_click_exposed_trump(frame)
        # Durak.click has a dark deck. The older blue-deck fallback is unrelated
        # to this layout and can replace a useful ROI diagnostic with a false
        # low-confidence result from another part of the screen.
        return durak_diag, durak_debug

        height, width = frame.shape[:2]
        diag: dict[str, Any] = {
            "detected": False,
            "suit": None,
            "confidence": 0.0,
            "rank": None,
            "rank_confidence": 0.0,
            "rank_candidate": None,
            "status": "deck_back_not_found",
            "deck_back_bbox": None,
            "symbol_bbox": None,
            "rotation_degrees": None,
        }
        if height < 80 or width < 80:
            diag["status"] = "frame_too_small"
            return diag, {}

        # The deck is anchored against the left edge in this game. Restricting
        # the search to this narrow strip avoids mistaking blue cards in the
        # opponent's hand or other UI elements for the deck.
        search_width = min(width, max(64, int(round(width * 0.08))))
        hsv = cv2.cvtColor(frame[:, :search_width], cv2.COLOR_BGR2HSV)
        blue = (
            (hsv[:, :, 0] >= 88)
            & (hsv[:, :, 0] <= 132)
            & (hsv[:, :, 1] >= 55)
            & (hsv[:, :, 2] >= 45)
        ).astype(np.uint8) * 255
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 9))
        blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, close_kernel, iterations=2)
        blue = cv2.dilate(
            blue, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1
        )

        count, _labels, stats, _centers = cv2.connectedComponentsWithStats(blue, 8)
        scale = max(1.0, min(width / 1280.0, height / 720.0))
        min_height = max(24, int(round(30 * scale)))
        min_width = max(10, int(round(12 * scale)))
        candidates: list[tuple[float, tuple[int, int, int, int]]] = []
        for label_index in range(1, count):
            x, y, box_width, box_height, area = map(int, stats[label_index])
            # The blue deck stack touches the screen's left border. Avoid
            # arbitrary isolated blue controls elsewhere in the left panel.
            if x > max(4, int(round(width * 0.01))):
                continue
            if box_width < min_width or box_height < min_height:
                continue
            aspect = box_height / max(1.0, float(box_width))
            if not (1.15 <= aspect <= 5.5):
                continue
            if area < max(80, int(box_width * box_height * 0.08)):
                continue
            score = float(area) * min(2.5, aspect)
            candidates.append((score, (x, y, x + box_width, y + box_height)))

        if not candidates:
            return durak_diag, {"trump_deck_search": blue, **durak_debug}

        candidates.sort(key=lambda item: item[0], reverse=True)
        deck_bbox = candidates[0][1]
        x1, y1, x2, y2 = deck_bbox
        deck_width = x2 - x1
        deck_height = y2 - y1

        # The exposed face is a narrow white sliver immediately to the right
        # of the back. The lower part of that sliver contains the suit glyph.
        symbol_x1 = min(width, x2 + max(1, int(round(deck_width * 0.17))))
        symbol_x2 = min(width, x2 + max(10, int(round(deck_width * 0.86))))
        symbol_y1 = min(height, y1 + int(round(deck_height * 0.55)))
        symbol_y2 = min(height, y1 + int(round(deck_height * 0.89)))
        if symbol_x2 <= symbol_x1 or symbol_y2 <= symbol_y1:
            diag.update({
                "status": "exposed_trump_crop_out_of_bounds",
                "deck_back_bbox": list(deck_bbox),
            })
            return diag, {"trump_deck_search": blue}

        crop = frame[symbol_y1:symbol_y2, symbol_x1:symbol_x2]

        # The exposed trump is a half-card turned on its side. Its rank is
        # printed above the suit in the narrow white strip, so classify a
        # separate taller crop and test all four orientations.
        # Keep the rank sample inside the exposed face. The wider crop used
        # earlier also included the blue deck edge and neighbouring UI pixels,
        # which made different digits compete in the HOG classifier.
        rank_x1 = min(width, x2)
        rank_x2 = min(width, x2 + max(12, int(round(deck_width * 0.93))))
        rank_y1 = min(height, y1 + max(3, int(round(deck_height * 0.12))))
        rank_y2 = min(height, y1 + max(18, int(round(deck_height * 0.58))))
        rank_crop = frame[rank_y1:rank_y2, rank_x1:rank_x2]
        crop_hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        white_paper = (
            (crop_hsv[:, :, 2] >= 145)
            & (crop_hsv[:, :, 1] <= 145)
        )
        red_ink = (
            ((crop_hsv[:, :, 0] <= 12) | (crop_hsv[:, :, 0] >= 168))
            & (crop_hsv[:, :, 1] >= 55)
            & (crop_hsv[:, :, 2] >= 45)
        )
        black_ink = (
            (crop_hsv[:, :, 2] <= 145)
            & (crop_hsv[:, :, 1] <= 155)
        )
        white_ratio = float(white_paper.mean()) if white_paper.size else 0.0
        red_ratio = float(red_ink.mean()) if red_ink.size else 0.0
        black_ratio = float(black_ink.mean()) if black_ink.size else 0.0
        diag.update({
            "deck_back_bbox": list(deck_bbox),
            "symbol_bbox": [symbol_x1, symbol_y1, symbol_x2, symbol_y2],
            "rank_symbol_bbox": [rank_x1, rank_y1, rank_x2, rank_y2],
            "white_surface_ratio": round(white_ratio, 4),
            "red_ink_ratio": round(red_ratio, 4),
            "black_ink_ratio": round(black_ratio, 4),
        })

        # A visible white face and a printed ink symbol are both required.
        # This prevents the blue deck pattern or green felt from being treated
        # as a trump card.
        if white_ratio < 0.16 or max(red_ratio, black_ratio) < 0.025:
            diag["status"] = "exposed_trump_face_not_clear"
            return diag, {
                "trump_deck_search": blue,
                "trump_suit_crop": crop.copy(),
                "trump_rank_crop": rank_crop.copy(),
            }

        if red_ratio > black_ratio * 1.15:
            allowed_suits = {"H", "D"}
        elif black_ratio > red_ratio * 1.15:
            allowed_suits = {"S", "C"}
        else:
            allowed_suits = None

        best_suit, best_confidence, best_angle = "?", 0.0, 0
        angle_scores: list[dict[str, Any]] = []
        for angle in (0, 90, 180, 270):
            rotated = np.rot90(crop, angle // 90).copy()
            # Colour has already constrained the plausible suit family.
            # Compare all templates here so the HOG margin is calibrated in
            # the same way as the standalone suit recognizer.
            suit, confidence = self.recognizer.templates.classify_suit(rotated)
            angle_scores.append({
                "angle": angle,
                "suit": suit,
                "confidence": round(float(confidence), 4),
            })
            if allowed_suits is not None and suit not in allowed_suits:
                continue
            if confidence > best_confidence:
                best_suit = suit
                best_confidence = float(confidence)
                best_angle = angle

        rank_angle_scores: list[dict[str, Any]] = []
        best_rank, best_rank_confidence, best_rank_angle = "?", 0.0, 270
        if rank_crop.size:
            # The exposed index has a consistent orientation in this table
            # layout. A max over all rotations often promotes a visually
            # similar but incorrect rank. Keep alternatives for diagnostics,
            # but only trust the calibrated 270-degree deskew.
            for angle in (0, 90, 180, 270):
                rotated_rank = np.rot90(rank_crop, angle // 90).copy()
                rank_value, rank_confidence = self.recognizer.templates.classify_rank(
                    rotated_rank
                )
                rank_angle_scores.append({
                    "angle": angle,
                    "rank": rank_value,
                    "confidence": round(float(rank_confidence), 4),
                })
                if angle == 270:
                    best_rank = rank_value
                    best_rank_confidence = float(rank_confidence)
                    best_rank_angle = angle

        diag["rank_angle_scores"] = rank_angle_scores
        diag["rank_candidate"] = best_rank if best_rank != "?" else None
        diag["rank_confidence"] = round(best_rank_confidence, 4)
        diag["rank_rotation_degrees"] = best_rank_angle
        # The rank classifier is deliberately more conservative than suit:
        # only surface a concrete rank when the rotated symbol is clear.
        diag["rank"] = (
            best_rank if best_rank != "?" and best_rank_confidence >= 0.55 else None
        )

        diag["angle_scores"] = angle_scores
        diag["suit"] = best_suit if best_suit != "?" else None
        diag["confidence"] = round(best_confidence, 4)
        diag["rotation_degrees"] = best_angle
        # The ink colour has already restricted the allowed suit family.
        # The exposed side card is clipped, so allow a small confidence margin.
        minimum_suit_confidence = 0.54 if allowed_suits is not None else 0.58
        diag["minimum_suit_confidence"] = minimum_suit_confidence
        if best_suit != "?" and best_confidence >= minimum_suit_confidence:
            diag["detected"] = True
            diag["status"] = "detected"
        else:
            diag["status"] = "low_suit_confidence"
        return diag, {
            "trump_deck_search": blue,
            "trump_suit_crop": crop.copy(),
            "trump_rank_crop": rank_crop.copy(),
        }

    def _detect_durak_click_exposed_trump(
        self, frame: np.ndarray
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Read the sideways face-up trump card beside Durak.click's black deck."""
        height, width = frame.shape[:2]
        configured_roi = tuple(getattr(
            self.config, "trump_roi", DEFAULT_TRUMP_ROI
        ))
        legacy_fallback_enabled = bool(getattr(
            self.config, "trump_roi_legacy_fallback", False
        ))
        empty = {
            "detected": False, "suit": None, "rank": None,
            "confidence": 0.0, "rank_confidence": 0.0,
            "suit_confidence": 0.0, "status": "durak_click_trump_not_clear",
            "profile": "durak_click", "deck_back_bbox": None,
            "symbol_bbox": None, "rank_symbol_bbox": None,
            "rotation_degrees": None,
            "search_region": None,
            "search_roi_normalized": list(configured_roi),
            "legacy_fallback_enabled": legacy_fallback_enabled,
        }
        if height < 80 or width < 80:
            empty["status"] = "frame_too_small"
            return empty, {}

        def extract_roi(normalized_roi):
            nx1, ny1, nx2, ny2 = normalized_roi
            ax1 = max(0, min(width - 1, int(round(width * nx1))))
            ay1 = max(0, min(height - 1, int(round(height * ny1))))
            ax2 = max(ax1 + 1, min(width, int(round(width * nx2))))
            ay2 = max(ay1 + 1, min(height, int(round(height * ny2))))
            return ax1, ay1, ax2, ay2, frame[ay1:ay2, ax1:ax2]

        x1, y1, x2, y2, crop = extract_roi(configured_roi)
        if crop.size == 0:
            return empty, {}
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        paper = (value >= 150) & (saturation <= 155)
        paper_ratio = float(paper.mean())
        used_roi = configured_roi

        # The old left-edge crop is opt-in. With it disabled, only the user's
        # configured rectangle is ever analysed.
        if legacy_fallback_enabled and paper_ratio < 0.20:
            legacy = extract_roi(LEGACY_DURAK_CLICK_TRUMP_ROI)
            legacy_crop = legacy[4]
            legacy_hsv = cv2.cvtColor(legacy_crop, cv2.COLOR_BGR2HSV)
            legacy_paper = (
                (legacy_hsv[:, :, 2] >= 150)
                & (legacy_hsv[:, :, 1] <= 155)
            )
            legacy_ratio = float(legacy_paper.mean())
            if legacy_ratio > paper_ratio:
                x1, y1, x2, y2, crop = legacy
                hsv = legacy_hsv
                hue, saturation, value = cv2.split(hsv)
                paper = legacy_paper
                paper_ratio = legacy_ratio
                used_roi = LEGACY_DURAK_CLICK_TRUMP_ROI

        empty["search_region"] = [x1, y1, x2, y2]
        empty["search_roi_normalized"] = list(used_roi)
        if paper_ratio < 0.045:
            empty["status"] = "durak_click_trump_face_missing"
            empty["paper_ratio"] = round(paper_ratio, 4)
            return empty, {
                "trump_durak_click_roi": crop.copy(),
                "trump_durak_click_paper": paper.astype(np.uint8) * 255,
            }

        red_ink = (
            ((hue <= 12) | (hue >= 168))
            & (saturation >= 65) & (value >= 45)
        )
        black_ink = (value <= 145) & (saturation <= 155)
        face_mask, face_metrics = _build_trump_face_mask(paper)
        face_inside = face_mask > 0

        best_pair: tuple[float, dict[str, Any]] | None = None
        debug: dict[str, np.ndarray] = {
            "trump_durak_click_roi": crop.copy(),
            "trump_durak_click_paper": paper.astype(np.uint8) * 255,
            "trump_durak_click_face": face_mask.astype(np.uint8) * 255,
        }
        families = (
            ("red", red_ink & face_inside, {"H", "D"}),
            ("black", black_ink & face_inside, {"S", "C"}),
        )
        scale = max(0.5, min(width / 1919.0, height / 1079.0))

        all_debug_components: list[dict[str, Any]] = []
        family_masks: dict[str, np.ndarray] = {}
        for family_name, family_mask_bool, allowed_suits in families:
            family_mask = family_mask_bool.astype(np.uint8) * 255
            family_masks[family_name] = family_mask
            family_mask = cv2.morphologyEx(
                family_mask, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            )
            debug[f"trump_durak_click_{family_name}_ink"] = family_mask
            count, _labels, stats, _centres = cv2.connectedComponentsWithStats(
                family_mask, 8
            )
            components: list[dict[str, Any]] = []
            for label_index in range(1, count):
                bx, by, box_w, box_h, area = map(int, stats[label_index])
                # The exposed trump index is much smaller than a full card
                # glyph; retain compact rank/suit marks while confidence and
                # same-baseline pairing reject unrelated logo details.
                if area < int(10 * scale * scale) or box_w < int(3 * scale) or box_h < int(3 * scale):
                    continue
                if box_w > crop.shape[1] * 0.72 or box_h > crop.shape[0] * 0.82:
                    continue
                component = crop[by:by + box_h, bx:bx + box_w]
                rank_options: list[tuple[float, str, int]] = []
                suit_options: list[tuple[float, str, int]] = []
                for angle in (0, 90, 180, 270):
                    rotated = np.rot90(component, angle // 90).copy()
                    rank, rank_confidence = self.recognizer.templates.classify_rank(rotated)
                    suit, suit_confidence = self.recognizer.templates.classify_suit(
                        rotated, allowed=allowed_suits
                    )
                    if rank != "?":
                        rank_options.append((float(rank_confidence), rank, angle))
                    if suit in allowed_suits:
                        suit_options.append((float(suit_confidence), suit, angle))
                if not rank_options and not suit_options:
                    continue
                rank_best = max(rank_options, default=(0.0, "?", 0))
                suit_best = max(suit_options, default=(0.0, "?", 0))
                touches_roi_border = (
                    bx <= 0 or by <= 0
                    or bx + box_w >= crop.shape[1] - 1
                    or by + box_h >= crop.shape[0] - 1
                )
                components.append({
                    "bbox": (bx + x1, by + y1, bx + x1 + box_w, by + y1 + box_h),
                    "local_bbox": (bx, by, bx + box_w, by + box_h),
                    "area": area,
                    "touches_roi_border": touches_roi_border,
                    "rank": rank_best[1], "rank_confidence": rank_best[0],
                    "rank_angle": rank_best[2],
                    "suit": suit_best[1], "suit_confidence": suit_best[0],
                    "suit_angle": suit_best[2],
                    "rank_scores": rank_options,
                    "suit_scores": suit_options,
                    "family": family_name,
                })
                all_debug_components.append(components[-1])

            for rank_component in components:
                if rank_component["touches_roi_border"]:
                    continue
                for rank_confidence, rank_value, rank_angle in rank_component["rank_scores"]:
                    if rank_confidence < 0.60 or rank_value not in {
                        "6", "7", "8", "9", "10", "J", "Q", "K", "A"
                    }:
                        continue
                    for suit_component in components:
                        if (
                            suit_component is rank_component
                            or suit_component["touches_roi_border"]
                        ):
                            continue
                        rx1, ry1, rx2, ry2 = rank_component["local_bbox"]
                        sx1, sy1, sx2, sy2 = suit_component["local_bbox"]
                        rank_cy = (ry1 + ry2) * 0.5
                        suit_cy = (sy1 + sy2) * 0.5
                        y_tolerance = max(ry2 - ry1, sy2 - sy1) * 0.55
                        horizontal_gap = rx1 - sx2

                        # The card is sideways in the source frame: its suit
                        # marker is immediately left of the rank. Evaluate each
                        # shared rotation rather than requiring each component's
                        # independently-best HOG angle to happen to be identical.
                        if abs(rank_cy - suit_cy) > y_tolerance:
                            continue
                        if not (-2 * scale <= horizontal_gap <= crop.shape[1] * 0.30):
                            continue

                        # For a sideways corner index, the rank/suit order
                        # determines the only upright rotation. Suit-left/rank-
                        # right is a 90° CCW deskew; the reverse order is 270°.
                        expected_angle = 90 if horizontal_gap >= 0 else 270
                        for suit_confidence, suit_value, suit_angle in suit_component["suit_scores"]:
                            if (
                                suit_angle != rank_angle
                                or rank_angle != expected_angle
                                or suit_confidence < 0.40
                            ):
                                continue
                            score = (
                                float(rank_confidence) * 0.55
                                + float(suit_confidence) * 0.45
                            )
                            payload = {
                                "rank": rank_value,
                                "suit": suit_value,
                                "rank_confidence": float(rank_confidence),
                                "suit_confidence": float(suit_confidence),
                                "confidence": min(
                                    float(rank_confidence),
                                    float(suit_confidence),
                                ),
                                "rotation_degrees": int(rank_angle),
                                "rank_symbol_bbox": list(rank_component["bbox"]),
                                "symbol_bbox": list(suit_component["bbox"]),
                                "ink_family": family_name,
                            }
                            if best_pair is None or score > best_pair[0]:
                                best_pair = (score, payload)


        # Fallback for card corners covered by the deck. Use each plausible
        # rank/rotation hypothesis, then read the suit pip below the deskewed
        # rank. A sideways card puts the suit to the left of the rank on screen;
        # after a 90-degree deskew that same pip is below the rank.
        best_partial: tuple[float, dict[str, Any]] | None = None
        partial_debug_region = None
        partial_debug_mask = None
        partial_debug_metrics: list[dict[str, Any]] = []
        allowed_rank_values = {"6", "7", "8", "9", "10", "J", "Q", "K", "A"}
        for rank_component in all_debug_components:
            if rank_component.get("touches_roi_border", False):
                continue
            family_name = rank_component["family"]
            source_mask = family_masks.get(family_name)
            if source_mask is None:
                continue

            # Do not keep only the highest HOG label: clipped/rotated 7s can
            # score just below a visually similar 10, while suit geometry
            # provides the second independent confirmation.
            for rank_confidence, rank_value, angle_value in rank_component["rank_scores"]:
                if rank_confidence < 0.60 or rank_value not in allowed_rank_values:
                    continue
                angle = int(angle_value)
                oriented_mask = np.rot90(source_mask, angle // 90).copy()
                rx1, ry1, rx2, ry2 = _rotate_bbox_ccw(
                    tuple(rank_component["local_bbox"]),
                    source_mask.shape,
                    angle,
                )
                rank_width = max(1, rx2 - rx1)
                rank_height = max(1, ry2 - ry1)

                # On an upright card index the suit is below the rank. The
                # sideways Durak.click card therefore needs the direction
                # transformed together with its glyph, not a fixed left crop.
                horizontal_pad = max(
                    int(round(rank_width * 1.65)),
                    int(round(6 * scale)),
                )
                vertical_reach = max(
                    int(round(rank_height * 2.8)),
                    int(round(rank_width * 3.0)),
                    int(round(20 * scale)),
                )
                suit_x1 = max(0, rx1 - horizontal_pad)
                suit_x2 = min(
                    oriented_mask.shape[1],
                    max(suit_x1 + 1, rx2 + horizontal_pad),
                )
                suit_y1 = min(oriented_mask.shape[0], ry2 + 1)
                suit_y2 = min(
                    oriented_mask.shape[0],
                    max(suit_y1 + 1, ry2 + vertical_reach),
                )
                suit_region = oriented_mask[suit_y1:suit_y2, suit_x1:suit_x2]
                suit, suit_confidence, shape_metrics = _classify_partial_trump_suit(
                    suit_region, family_name
                )
                partial_debug_metrics.append({
                    "rank": rank_value,
                    "rank_confidence": round(float(rank_confidence), 4),
                    "rank_component_rank": rank_component["rank"],
                    "rank_component_confidence": round(
                        float(rank_component["rank_confidence"]), 4
                    ),
                    "rank_angle": angle,
                    "family": family_name,
                    "suit": suit,
                    "suit_confidence": round(float(suit_confidence), 4),
                    "suit_region": [suit_x1, suit_y1, suit_x2, suit_y2],
                    "rank_component_bbox": list(rank_component["bbox"]),
                    **shape_metrics,
                })
                if partial_debug_region is None or suit_confidence > 0:
                    partial_debug_region = suit_region.copy()
                    partial_debug_mask = (suit_region > 0).astype(np.uint8) * 255
                if suit is None:
                    continue

                score = (
                    float(rank_confidence) * 0.58
                    + float(suit_confidence) * 0.42
                )
                payload = {
                    "rank": rank_value,
                    "suit": suit,
                    "rank_confidence": float(rank_confidence),
                    "suit_confidence": float(suit_confidence),
                    "confidence": min(
                        float(rank_confidence), float(suit_confidence)
                    ),
                    "rotation_degrees": angle,
                    "rank_symbol_bbox": list(rank_component["bbox"]),
                    "symbol_bbox": list(rank_component["bbox"]),
                    "ink_family": family_name,
                    "suit_method": "partial_shape",
                    "suit_shape_metrics": shape_metrics,
                }
                if best_partial is None or score > best_partial[0]:
                    best_partial = (score, payload)

        if partial_debug_region is not None:
            debug["trump_durak_click_partial_suit_region"] = partial_debug_region
            debug["trump_durak_click_partial_suit_mask"] = partial_debug_mask
        if best_partial is not None:
            empty["partial_suit_candidates"] = partial_debug_metrics

        # A weak template pair can be geometrically plausible but still
        # confuse a clipped spade with a club. Prefer the stronger silhouette
        # result when it has a higher combined score; do not let the mere
        # existence of any HOG pair suppress a clear partial-shape result.
        if best_partial is not None and (
            best_pair is None or best_partial[0] > best_pair[0]
        ):
            best_pair = best_partial

        if best_pair is None:
            empty["partial_suit_candidates"] = partial_debug_metrics
            empty["paper_ratio"] = round(paper_ratio, 4)
            empty["face_mask"] = face_metrics
            empty["status"] = "durak_click_trump_glyphs_not_paired"
            empty["component_candidates"] = [
                {
                    "bbox": list(item["bbox"]),
                    "area": item["area"],
                    "family": item["family"],
                    "rank_scores": item["rank_scores"],
                    "suit_scores": item["suit_scores"],
                }
                for item in all_debug_components
            ]
            return empty, debug

        result = {**empty, **best_pair[1]}
        result["component_candidates"] = [
            {
                "bbox": list(item["bbox"]),
                "family": item["family"],
                "touches_roi_border": bool(item["touches_roi_border"]),
                "rank": item["rank"],
                "rank_confidence": round(float(item["rank_confidence"]), 4),
                "rank_angle": int(item["rank_angle"]),
                "suit": item["suit"],
                "suit_confidence": round(float(item["suit_confidence"]), 4),
                "suit_angle": int(item["suit_angle"]),
                "rank_scores": [
                    [round(float(score), 4), label, angle]
                    for score, label, angle in item["rank_scores"]
                ],
                "suit_scores": [
                    [round(float(score), 4), label, angle]
                    for score, label, angle in item["suit_scores"]
                ],
            }
            for item in all_debug_components
        ]
        result.update({
            "detected": True,
            "status": "detected_durak_click_face",
            "recognition_method": result.get("suit_method", "rank_suit_templates"),
            "profile": "durak_click",
            "deck_back_bbox": [0, int(y1), int(width * 0.040), int(y2)],
            "paper_ratio": round(paper_ratio, 4),
            "face_mask": face_metrics,
        })
        return result, debug

    def _detect_fan_indices(
        self,
        frame: np.ndarray,
        table_bounds: list[int] | None,
        existing: list[CardDetection],
        executor: Executor | None = None,
        search_zone: str = "hand",
    ) -> tuple[list[CardDetection], dict[str, Any], dict[str, np.ndarray]]:
        """Detect rank/suit pairs on partially hidden cards in the hand or on table.

        The visible rank/suit index is enough to reconstruct a card even when
        another card covers most of its outline. Search zones are deliberately
        separate so a central table card can never be counted as part of the hand.
        """
        height, width = frame.shape[:2]
        has_green_table = table_bounds is not None
        empty_diag = {
            "enabled": True, "zone": search_zone,
            "components": 0, "pair_candidates": 0,
            "expected_hand_cards": 6 if search_zone == "hand" else 0,
            "missing_hand_cards": 6 if search_zone == "hand" else 0,
            "rank_role_components": 0, "suit_role_components": 0,
            "dual_role_components": 0, "rotation_retries": 0,
            "accepted": 0, "rejected": 0, "candidates": [],
            "reason": None if has_green_table else "green_table_not_detected_using_zone_bounds",
        }

        # This second game profile has a near-black canvas rather than green
        # felt. The configured hand/table zones remain authoritative even when
        # no green table can be found.
        search_bounds = table_bounds if has_green_table else [0, width]
        left = max(0, min(width, int(search_bounds[0])))
        right = max(left, min(width, int(search_bounds[1])))
        # Native game captures use a widescreen 16:9 layout. Their hand index
        # strip is narrow and sits low; synthetic regression frames use a wider
        # vertical search region to preserve coverage of rotated edge cases.
        native_widescreen = (
            width >= 1200 and height >= 700
            and (width / max(1, height)) >= 1.55
        )
        zone_left, zone_top, zone_right, zone_bottom = self.get_zone_rectangles(frame.shape)[search_zone]
        left = max(left, zone_left)
        right = min(right, zone_right)
        top, bottom = zone_top, zone_bottom
        if right - left < int(width * 0.20) or bottom - top < 40:
            empty_diag["reason"] = "hand_search_region_too_small"
            return [], empty_diag, {}

        # Crop first: the hand occupies only a small portion of the desktop.
        # Avoid converting and thresholding the browser/sidebar and empty table.
        roi_frame = frame[top:bottom, left:right]
        roi_h, roi_w = roi_frame.shape[:2]
        hsv = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)

        # Keep the undilated paper mask for checking whether a glyph pair sits
        # on a real card edge. The dilated mask is still used to recover ink.
        paper_raw = ((value >= 172) & (saturation <= 128)).astype(np.uint8) * 255
        paper = cv2.dilate(
            paper_raw.copy(),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            iterations=1,
        )
        green_raw = (
            (hue >= 42) & (hue <= 90)
            & (saturation >= 70) & (value >= 45) & (value <= 190)
        ).astype(np.uint8) * 255
        # Durak.click uses a very dark page canvas. Use it as the outside-edge
        # reference when there is no green felt; the pale card paper is still
        # required on the opposite side of the index glyphs.
        dark_background_raw = (
            (value <= 82) & (saturation <= 190)
        ).astype(np.uint8) * 255
        green_coverage = float(np.mean(green_raw > 0))
        dark_coverage = float(np.mean(dark_background_raw > 0))
        edge_background_raw = green_raw if green_coverage >= 0.02 else dark_background_raw
        edge_background_mode = "green_felt" if green_coverage >= 0.02 else "dark_canvas"
        red_raw = (((hue <= 12) | (hue >= 168)) & (saturation >= 65) & (value >= 55)).astype(np.uint8) * 255
        black_raw = ((value <= 142) & (saturation <= 138)).astype(np.uint8) * 255

        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        color_masks = {
            "red": cv2.morphologyEx(cv2.bitwise_and(red_raw, paper), cv2.MORPH_CLOSE, close_kernel),
            "black": cv2.morphologyEx(cv2.bitwise_and(black_raw, paper), cv2.MORPH_CLOSE, close_kernel),
        }
        debug_prefix = "fan" if search_zone == "hand" else "table_index"
        debug_masks: dict[str, np.ndarray] = {
            f"{debug_prefix}_paper": paper,
            f"{debug_prefix}_paper_raw": paper_raw,
            f"{debug_prefix}_green_table": green_raw,
            f"{debug_prefix}_dark_background": dark_background_raw,
            f"{debug_prefix}_edge_background": edge_background_raw,
            f"{debug_prefix}_red_ink": color_masks["red"],
            f"{debug_prefix}_black_ink": color_masks["black"],
        }

        component_overlay = frame.copy()
        raw_components: list[dict[str, Any]] = []
        for color_name, mask in color_masks.items():
            count, _labels, stats, _centers = cv2.connectedComponentsWithStats(mask, 8)
            for label_index in range(1, count):
                x_local, y_local, glyph_w, glyph_h, area = map(int, stats[label_index])
                x, y = x_local + left, y_local + top
                # Drop components clipped by the ROI boundary: those are usually
                # browser edges or cut-off symbols rather than a card index.
                if (
                    x_local <= 0 or y_local <= 0
                    or x_local + glyph_w >= roi_w
                    or y_local + glyph_h >= roi_h
                ):
                    continue
                cx, cy = x + glyph_w / 2.0, y + glyph_h / 2.0
                # Index characters are much smaller than the large suit pips in
                # the body of a card. These bounds retain 10/J/Q/K and small suits.
                # Card-corner indices are compact in the target widescreen UI.
                # Preserve broader limits for synthetic fonts/rotations so test
                # cards still exercise the full angle range.
                if native_widescreen:
                    # Face ranks Q/K in this web deck can be merged with
                    # nearby print and exceed the old 680px cap. Admit larger
                    # glyph components, then let edge geometry and pairing
                    # reject portrait artwork.
                    valid_component = (
                        22 <= area <= 780 and 5 <= glyph_w <= 52 and 7 <= glyph_h <= 56
                    )
                else:
                    valid_component = (
                        55 <= area <= 1450 and 7 <= glyph_w <= 72 and 12 <= glyph_h <= 66
                    )
                if not valid_component:
                    continue
                crop = frame[y:y + glyph_h, x:x + glyph_w]
                if crop.size == 0:
                    continue

                # Face-card artwork can touch the Q/K index and turn it into
                # one oversized connected component. Try a tiny morphology
                # opening on these blobs to recover the individual glyphs.
                # If at least one usable fragment is found, use the fragments
                # rather than the fused parent so portrait ink cannot become
                # a false rank.
                fragments: list[dict[str, Any]] = []
                if (
                    native_widescreen
                    and x >= width * 0.50
                    and area >= 300
                    and glyph_h >= 32
                    and glyph_w >= 22
                ):
                    local_mask = mask[
                        y_local:y_local + glyph_h,
                        x_local:x_local + glyph_w,
                    ]
                    opened = cv2.morphologyEx(
                        local_mask,
                        cv2.MORPH_OPEN,
                        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
                    )
                    part_count, _part_labels, part_stats, _part_centers = (
                        cv2.connectedComponentsWithStats(opened, 8)
                    )
                    for part_index in range(1, part_count):
                        px, py, part_w, part_h, part_area = map(
                            int, part_stats[part_index]
                        )
                        if not (35 <= part_area <= 360 and 5 <= part_w <= 30 and 7 <= part_h <= 38):
                            continue
                        part_x, part_y = x + px, y + py
                        fragments.append({
                            "color": color_name,
                            "bbox": (part_x, part_y, part_x + part_w, part_y + part_h),
                            "center": (
                                part_x + part_w / 2.0,
                                part_y + part_h / 2.0,
                            ),
                            "area": part_area,
                            "crop": frame[
                                part_y:part_y + part_h,
                                part_x:part_x + part_w,
                            ],
                            "fragment_kind": "opened_part",
                        })

                    # When a large rank has fused with portrait artwork,
                    # keep a second view of the top-left printed rank. This
                    # legacy fallback is confined to the far-right half of
                    # native captures; ordinary Q/K glyphs elsewhere retain
                    # their full uncropped component.
                    prefix_width = max(
                        16, min(glyph_w - 2, int(round(glyph_w * 0.72)))
                    )
                    prefix_height = max(
                        16, min(glyph_h - 2, int(round(glyph_h * 0.62)))
                    )
                    prefix_mask = local_mask[:prefix_height, :prefix_width]
                    prefix_area = int(np.count_nonzero(prefix_mask))
                    if 35 <= prefix_area <= 480:
                        fragments.append({
                            "color": color_name,
                            "bbox": (
                                x, y, x + prefix_width, y + prefix_height
                            ),
                            "center": (
                                x + prefix_width / 2.0,
                                y + prefix_height / 2.0,
                            ),
                            "area": prefix_area,
                            "crop": frame[
                                y:y + prefix_height,
                                x:x + prefix_width,
                            ],
                            "fragment_kind": "top_left_prefix",
                        })
                if fragments:
                    raw_components.extend(fragments)
                else:
                    raw_components.append({
                        "color": color_name,
                        "bbox": (x, y, x + glyph_w, y + glyph_h),
                        "center": (cx, cy),
                        "area": area,
                        "crop": crop,
                    })

        # Merge tiny horizontal fragments such as the "1" and "0" in a
        # two-character rank. The very small gap limit avoids joining a rank
        # with the separate suit printed beside it.
        raw_components.sort(
            key=lambda item: (item["color"], item["bbox"][0], item["bbox"][1])
        )
        grouped_components: list[dict[str, Any]] = []
        for component in raw_components:
            if grouped_components:
                previous = grouped_components[-1]
                ax1, ay1, ax2, ay2 = previous["bbox"]
                bx1, by1, bx2, by2 = component["bbox"]
                gap = bx1 - ax2
                overlap_y = max(0, min(ay2, by2) - max(ay1, by1))
                min_height = max(1, min(ay2 - ay1, by2 - by1))
                union_box = (
                    min(ax1, bx1), min(ay1, by1),
                    max(ax2, bx2), max(ay2, by2),
                )
                union_width = union_box[2] - union_box[0]
                union_height = union_box[3] - union_box[1]
                can_join = (
                    previous["color"] == component["color"]
                    and -2 <= gap <= 4
                    and overlap_y / min_height >= 0.55
                    and abs(previous["center"][1] - component["center"][1]) <= 7.0
                    and union_width <= 52
                    and union_height <= 66
                    and previous["area"] + component["area"] <= 1450
                )
                if can_join:
                    x1, y1, x2, y2 = union_box
                    grouped_components[-1] = {
                        "color": previous["color"],
                        "bbox": union_box,
                        "center": ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                        "area": previous["area"] + component["area"],
                        "crop": frame[y1:y2, x1:x2],
                        "merged_fragments": previous.get("merged_fragments", 1) + 1,
                    }
                    continue
            grouped_components.append(component)
        raw_components = grouped_components

        # Pair discovery is performed before OCR. The vector between a rank
        # and its suit follows the card's local top edge, so its slope gives
        # the card angle even when the card border is mostly hidden.
        geometric_by_rank: dict[int, list[dict[str, Any]]] = {}
        rank_candidate_indices: set[int] = set()
        suit_candidate_indices: set[int] = set()
        edge_pairs_tested = 0
        edge_pairs_rejected = 0
        edge_validation_fallbacks = 0
        # The exposed-edge filter is calibrated for native desktop captures.
        # Small synthetic/test frames do not preserve enough pixels around the
        # rotated card borders to make this test meaningful.
        edge_validation_enabled = native_widescreen

        def patch_ratio(mask: np.ndarray, point: tuple[float, float], radius: int = 4) -> float:
            px = int(round(point[0] - left))
            py = int(round(point[1] - top))
            x_start, x_end = max(0, px - radius), min(roi_w, px + radius + 1)
            y_start, y_end = max(0, py - radius), min(roi_h, py + radius + 1)
            patch = mask[y_start:y_end, x_start:x_end]
            return float(np.mean(patch > 0)) if patch.size else 0.0

        def has_exposed_index_edge(
            rank_component: dict[str, Any],
            suit_component: dict[str, Any],
            dx_value: float,
            dy_value: float,
            distance_value: float,
        ) -> bool:
            # At least one of the two printed glyphs must have green felt just
            # outside the card edge and white card paper just inside it.
            # Symbols in portrait artwork or large pips sit inside the card and
            # therefore fail this check even when their shapes resemble a rank.
            down_x = -dy_value / max(1.0, distance_value)
            down_y = dx_value / max(1.0, distance_value)
            rank_height = rank_component["bbox"][3] - rank_component["bbox"][1]
            suit_height = suit_component["bbox"][3] - suit_component["bbox"][1]
            glyph_half = max(rank_height, suit_height) * 0.5
            offset = glyph_half + max(5.0, 5.0 * scale_for_frame)
            radius = max(3, int(3 * scale_for_frame))
            for component in (rank_component, suit_component):
                cx, cy = component["center"]
                # Rotation can reverse the measured normal depending on the
                # exposed side of a partially covered card. Test both sides:
                # one must be green felt and the opposite one white card paper.
                for side in (-1.0, 1.0):
                    outside = (
                        cx + down_x * offset * side,
                        cy + down_y * offset * side,
                    )
                    inside = (
                        cx - down_x * (offset + 7.0 * scale_for_frame) * side,
                        cy - down_y * (offset + 7.0 * scale_for_frame) * side,
                    )
                    if (
                        patch_ratio(edge_background_raw, outside, radius=radius) >= 0.18
                        and patch_ratio(paper_raw, inside, radius=radius) >= 0.18
                    ):
                        return True
            return False

        scale_for_frame = max(1.0, min(width / 1280.0, height / 720.0))
        for rank_index, rank_component in enumerate(raw_components):
            rx, ry = rank_component["center"]
            rx1, _ry1, rx2, _ry2 = rank_component["bbox"]
            for suit_index, suit_component in enumerate(raw_components):
                if rank_index == suit_index or rank_component["color"] != suit_component["color"]:
                    continue
                sx, sy = suit_component["center"]
                dx, dy = sx - rx, sy - ry
                distance = float(np.hypot(dx, dy))
                rank_box = rank_component["bbox"]
                suit_box = suit_component["bbox"]

                layouts: list[dict[str, Any]] = []
                if native_widescreen:
                    # The target game exposes its index on the LEFT edge. Most
                    # cards have rank/suit side-by-side; strongly tilted or
                    # partially covered cards can make the same index appear
                    # vertical. Evaluate both local arrangements and let the
                    # global one-component-per-glyph assignment resolve them.
                    if 22.0 <= dx <= 82.0:
                        horizontal_baseline = float(suit_box[3] - rank_box[3])
                        horizontal_angle = float(
                            np.degrees(np.arctan2(horizontal_baseline, dx))
                        )
                        horizontal_center_angle = float(
                            np.degrees(np.arctan2(dy, dx))
                        )
                        horizontal_gap = float(suit_box[0] - rank_box[2])
                        # The outermost card can expose a longer white index
                        # strip because its left edge is covered by the fan.
                        # Keep the wider allowance local to the far-right
                        # pair; normal cards retain the original 34px limit.
                        far_right_pair = (
                            rx >= width * 0.50 and sx >= width * 0.50
                        )
                        maximum_horizontal_gap = 46.0 if far_right_pair else 34.0
                        if (
                            28.0 <= distance <= 80.0
                            and abs(horizontal_angle) <= 42.0
                            and -12.0 <= horizontal_gap <= maximum_horizontal_gap
                        ):
                            layouts.append({
                                "layout": "horizontal",
                                "angle": horizontal_angle,
                                "center_angle": horizontal_center_angle,
                                "baseline": horizontal_baseline,
                                "gap": horizontal_gap,
                            })
                else:
                    if not (22.0 <= dx <= 82.0):
                        continue
                    horizontal_baseline = float(suit_box[3] - rank_box[3])
                    horizontal_angle = float(
                        np.degrees(np.arctan2(horizontal_baseline, dx))
                    )
                    horizontal_center_angle = float(
                        np.degrees(np.arctan2(dy, dx))
                    )
                    horizontal_gap = float(suit_box[0] - rank_box[2])
                    if (
                        28.0 <= distance <= 80.0
                        and abs(horizontal_angle) <= 42.0
                        and -28.0 <= horizontal_gap <= 56.0
                    ):
                        layouts.append({
                            "layout": "horizontal",
                            "angle": horizontal_angle,
                            "center_angle": horizontal_center_angle,
                            "baseline": horizontal_baseline,
                            "gap": horizontal_gap,
                        })
                if not layouts:
                    continue

                # The 1080p game layout has a clear horizontal index strip
                # around the upper edge of the six-card hand. Lower card-body
                # artwork can form tempting A/5 + suit pairs; exclude it only
                # at native 16:9 desktop resolution. The 720p legacy captures
                # keep their wider lower search because their tilted cards
                # expose indices deeper in the frame.
                if (
                    search_zone == "hand"
                    and has_green_table
                    and native_widescreen and width >= 1600 and height >= 900
                    and max(ry, sy) > height * 0.82
                ):
                    continue

                for layout_option in layouts:
                    layout = layout_option["layout"]
                    angle_degrees = float(layout_option["angle"])
                    center_angle_degrees = float(layout_option["center_angle"])
                    baseline_dy = float(layout_option["baseline"])
                    horizontal_gap = float(layout_option["gap"])

                    # Rank and suit must share the same exposed white index strip.
                    # Sample the gap between their nearest edges along the pair axis.
                    unit_x = dx / max(1.0, distance)
                    unit_y = dy / max(1.0, distance)
                    rank_half = (
                        abs(unit_x) * (rank_box[2] - rank_box[0])
                        + abs(unit_y) * (rank_box[3] - rank_box[1])
                    ) * 0.5
                    suit_half = (
                        abs(unit_x) * (suit_box[2] - suit_box[0])
                        + abs(unit_y) * (suit_box[3] - suit_box[1])
                    ) * 0.5
                    gap_length = max(0.0, distance - rank_half - suit_half)
                    gap_start = (
                        rx + unit_x * rank_half,
                        ry + unit_y * rank_half,
                    )
                    gap_end = (
                        sx - unit_x * suit_half,
                        sy - unit_y * suit_half,
                    )
                    paper_bridge_ratio = 1.0
                    if native_widescreen and gap_length >= 3.0:
                        bridge_samples: list[float] = []
                        for sample_index in range(1, 6):
                            fraction = sample_index / 6.0
                            sample_point = (
                                gap_start[0] + (gap_end[0] - gap_start[0]) * fraction,
                                gap_start[1] + (gap_end[1] - gap_start[1]) * fraction,
                            )
                            bridge_samples.append(
                                patch_ratio(paper_raw, sample_point, radius=2)
                            )
                        paper_bridge_ratio = (
                            float(np.mean(bridge_samples)) if bridge_samples else 1.0
                        )
                        if paper_bridge_ratio < 0.25:
                            continue

                    if edge_validation_enabled:
                        edge_pairs_tested += 1
                        if not has_exposed_index_edge(
                            rank_component, suit_component, dx, dy, distance
                        ):
                            # The outermost card can be cut off/overlapped so
                            # neither glyph has a clean felt sample outside its
                            # index edge. Permit only a tight far-right pair
                            # when the rank/suit gap is still on white paper.
                            right_edge_pair = (
                                rank_component["center"][0] >= width * 0.50
                                and suit_component["center"][0] >= width * 0.50
                                and 30.0 <= distance <= 66.0
                                and 6.0 <= horizontal_gap <= 46.0
                                and paper_bridge_ratio >= 0.25
                            )
                            if not right_edge_pair:
                                edge_pairs_rejected += 1
                                continue
                            edge_validation_fallbacks += 1

                    # Prefer the usual printed index spacing and a modest tilt,
                    # but retain a broad angle range for the outer cards in a fan.
                    geometry_penalty = (
                        abs(distance - 58.0) * 0.00085
                        + abs(angle_degrees) * 0.00075
                        + abs(horizontal_gap - 8.0) * 0.00012
                    )
                    geometric_by_rank.setdefault(rank_index, []).append({
                        "rank_index": rank_index,
                        "far_right_pair": bool(
                            rx >= width * 0.50 and sx >= width * 0.50
                            and 30.0 <= distance <= 66.0
                            and 6.0 <= horizontal_gap <= 46.0
                            and paper_bridge_ratio >= 0.25
                        ),
                        "suit_index": suit_index,
                        "distance": distance,
                        "angle_degrees": angle_degrees,
                        "center_angle_degrees": center_angle_degrees,
                        "baseline_dy": baseline_dy,
                        "dx": float(dx),
                        "dy": float(dy),
                        "horizontal_gap": float(horizontal_gap),
                        "layout": layout,
                        "paper_bridge_ratio": paper_bridge_ratio,
                        "geometry_penalty": float(geometry_penalty)
                        + (0.004 if layout == "vertical" else 0.0),
                    })
                    rank_candidate_indices.add(rank_index)
                    suit_candidate_indices.add(suit_index)

        # Limit ambiguous neighbours per left-hand symbol. This keeps OCR work
        # bounded while retaining alternate geometric hypotheses for occlusion.
        geometric_pairs: list[dict[str, Any]] = []
        for candidates_for_rank in geometric_by_rank.values():
            candidates_for_rank.sort(key=lambda item: item["geometry_penalty"])
            geometric_pairs.extend(candidates_for_rank[:10])
        geometric_pairs.sort(key=lambda item: item["geometry_penalty"])
        geometric_pairs = geometric_pairs[:128]

        pairable_indices = rank_candidate_indices | suit_candidate_indices
        components: list[dict[str, Any]] = []
        for component_index, raw in enumerate(raw_components):
            if component_index not in pairable_indices:
                continue
            component = {**raw, "id": component_index + 1}
            components.append(component)
            x1, y1, x2, y2 = component["bbox"]
            color = (0, 0, 255) if component["color"] == "red" else (255, 180, 0)
            cv2.rectangle(component_overlay, (x1, y1), (x2, y2), color, 1)
            cv2.putText(
                component_overlay, str(component["id"]),
                (x1, max(14, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA,
            )

        classification_started = time.perf_counter()
        templates = self.recognizer.templates
        pair_inputs: list[np.ndarray] = []
        pair_roles: list[str] = []
        pair_allowed_suits: list[set[str] | None] = []
        pair_views: list[tuple[int, float]] = []
        for pair_index, pair in enumerate(geometric_pairs):
            rank_component = raw_components[pair["rank_index"]]
            suit_component = raw_components[pair["suit_index"]]
            # Keep the raw crop as a fallback and test both independent angle
            # estimators. This protects symbols whose font silhouette shifts
            # the connected-component centre or bottom edge away from baseline.
            views = [0.0, pair["center_angle_degrees"], pair["angle_degrees"]]
            unique_views: list[float] = []
            for view in views:
                normalized_view = 0.0 if abs(view) < 1.5 else float(view)
                if not any(abs(normalized_view - old) < 2.0 for old in unique_views):
                    unique_views.append(normalized_view)
            for view_angle in unique_views:
                pair_inputs.append(self._rotate_glyph(rank_component["crop"], view_angle))
                pair_roles.append("rank")
                pair_allowed_suits.append(None)
                pair_views.append((pair_index, view_angle))

                pair_inputs.append(self._rotate_glyph(suit_component["crop"], view_angle))
                pair_roles.append("suit")
                pair_allowed_suits.append(
                    {"H", "D"} if suit_component["color"] == "red" else {"S", "C"}
                )
                pair_views.append((pair_index, view_angle))

        pair_features = templates.extract_features(pair_inputs, executor=executor)
        pair_classifications = templates.classify_features(
            pair_features, pair_roles, pair_allowed_suits
        )
        best_predictions: list[dict[str, Any]] = [
            {
                "rank_result": ("?", 0.0),
                "suit_result": ("?", 0.0),
                "rank_angle": 0.0,
                "suit_angle": 0.0,
            }
            for _ in geometric_pairs
        ]
        for (pair_index, view_angle), role, classification in zip(
            pair_views, pair_roles, pair_classifications
        ):
            result = classification[0] if role == "rank" else classification[1]
            current = best_predictions[pair_index]
            result_key = "rank_result" if role == "rank" else "suit_result"
            angle_key = "rank_angle" if role == "rank" else "suit_angle"
            if result[1] > current[result_key][1]:
                current[result_key] = result
                current[angle_key] = view_angle

        pair_predictions: list[dict[str, Any]] = []
        for pair_index, pair in enumerate(geometric_pairs):
            pair_predictions.append({**pair, **best_predictions[pair_index]})

        # The best of raw, centre-derived and baseline-derived views is the
        # starting point. For low-confidence glyphs, refine it in a narrow
        # +/-8 degree neighbourhood. Only the uncertain role is re-evaluated.
        rotation_jobs: list[tuple[int, str, float]] = []
        for pair_index, pair in enumerate(pair_predictions):
            if pair["rank_result"][1] < 0.78:
                rotation_jobs.extend(
                    (pair_index, "rank", pair["rank_angle"] + offset)
                    for offset in (-8.0, 8.0)
                )
            if pair["suit_result"][1] < 0.78:
                rotation_jobs.extend(
                    (pair_index, "suit", pair["suit_angle"] + offset)
                    for offset in (-8.0, 8.0)
                )

        if rotation_jobs:
            retry_crops: list[np.ndarray] = []
            retry_roles: list[str] = []
            retry_allowed: list[set[str] | None] = []
            for pair_index, role, adjusted_angle in rotation_jobs:
                pair = pair_predictions[pair_index]
                component_index = (
                    pair["rank_index"] if role == "rank" else pair["suit_index"]
                )
                component = raw_components[component_index]
                retry_crops.append(
                    self._rotate_glyph(component["crop"], adjusted_angle)
                )
                retry_roles.append(role)
                retry_allowed.append(
                    {"H", "D"} if role == "suit" and component["color"] == "red"
                    else {"S", "C"} if role == "suit"
                    else None
                )
            retry_features = templates.extract_features(
                retry_crops, executor=executor
            )
            retry_results = templates.classify_features(
                retry_features, retry_roles, retry_allowed
            )
            for (pair_index, role, adjusted_angle), result in zip(rotation_jobs, retry_results):
                pair = pair_predictions[pair_index]
                current_key = "rank_result" if role == "rank" else "suit_result"
                angle_key = "rank_angle" if role == "rank" else "suit_angle"
                current = pair[current_key]
                candidate = result[0] if role == "rank" else result[1]
                if candidate[1] > current[1]:
                    pair[current_key] = candidate
                    pair[angle_key] = adjusted_angle

        # The isolated top-left fragment of a face-card index is already
        # aligned to the screen crop. Small deskew rotations can distort the
        # open tail of Q and make HOG prefer K by only a few confidence points.
        # Keep the raw Q prediction when that narrow margin is not decisive.
        for pair in pair_predictions:
            rank_component = raw_components[pair["rank_index"]]
            if rank_component.get("fragment_kind") == "top_left_prefix":
                raw_rank = templates.classify_rank(rank_component["crop"])
                best_rank, best_confidence = pair["rank_result"]
                if (
                    raw_rank[0] == "Q"
                    and raw_rank[1] >= 0.53
                    and best_rank != "Q"
                    and best_confidence - raw_rank[1] <= 0.08
                ):
                    pair["rank_result"] = raw_rank
                    pair["rank_angle"] = 0.0

            pair["deskew_angle_degrees"] = (
                pair["rank_angle"] + pair["suit_angle"]
            ) / 2.0

        classification_ms = (time.perf_counter() - classification_started) * 1000.0

        pair_options: list[dict[str, Any]] = []
        for pair in pair_predictions:
            rank_comp = raw_components[pair["rank_index"]]
            suit_comp = raw_components[pair["suit_index"]]
            rank, rank_conf = pair["rank_result"]
            suit, suit_conf = pair["suit_result"]
            # Let the joint pair score decide borderline fragments: a clear
            # suit can compensate for a slightly occluded rank and vice versa.
            if rank_conf < 0.55 or suit_conf < 0.50:
                continue
            if native_widescreen:
                rank_height = rank_comp["bbox"][3] - rank_comp["bbox"][1]
                # Tiny horizontal slivers are often the lower tail of a face
                # illustration, not a complete rank index.
                if rank_height < 13:
                    continue
            score = (
                0.58 * rank_conf
                + 0.42 * suit_conf
                - abs(pair["deskew_angle_degrees"]) * 0.0012
                - abs(pair["distance"] - 58.0) * 0.00045
            )
            # The far-right index can be strongly occluded by the adjacent
            # card. Keep its weaker-but-geometrically-valid pair for review;
            # the advisor still warns on low confidence.
            minimum_pair_score = (
                0.78 if search_zone == "table"
                else 0.58 if pair.get("far_right_pair") else 0.68
            )
            if score < minimum_pair_score:
                continue
            pair_options.append({
                "rank_comp": {**rank_comp, "id": pair["rank_index"] + 1},
                "suit_comp": {**suit_comp, "id": pair["suit_index"] + 1},
                "rank": rank,
                "suit": suit,
                "rank_confidence": float(rank_conf),
                "suit_confidence": float(suit_conf),
                "score": float(score),
                "dx": pair["dx"],
                "dy": pair["dy"],
                "distance": pair["distance"],
                "angle_degrees": pair["angle_degrees"],
                "center_angle_degrees": pair["center_angle_degrees"],
                "baseline_dy": pair["baseline_dy"],
                "deskew_angle_degrees": pair["deskew_angle_degrees"],
                "horizontal_gap": pair["horizontal_gap"],
                "layout": pair["layout"],
            })

        pair_options.sort(key=lambda item: item["score"], reverse=True)
        # The target game deals six cards to the player. Keep only the best
        # six globally compatible rank/suit pairs, not every alternate guess.
        # A hand contains six cards, but a Durak table can contain up to
        # six attack/defense pairs. Do not silently truncate table recovery
        # to the hand-size limit.
        selected_pair_options = self._select_non_conflicting_pairs(
            pair_options, max_pairs=12 if search_zone == "table" else 6
        )
        fan_detections: list[CardDetection] = []
        pair_reports: list[dict[str, Any]] = []
        rejected_pairs = 0
        for option in selected_pair_options:
            rank_comp = option["rank_comp"]
            suit_comp = option["suit_comp"]

            rank = option["rank"]
            suit = option["suit"]
            rank_conf = float(option["rank_confidence"])
            suit_conf = float(option["suit_confidence"])
            confidence = float(np.sqrt(max(0.0, rank_conf * suit_conf)))
            minimum_detection_confidence = max(
                0.68 if search_zone == "table" else 0.58,
                self.config.min_confidence - 0.08,
            )
            if rank == "?" or suit == "?" or confidence < minimum_detection_confidence:
                rejected_pairs += 1
                continue

            rx, ry = rank_comp["center"]
            sx, sy = suit_comp["center"]
            dx, dy = sx - rx, sy - ry
            rank_box = rank_comp["bbox"]
            suit_box = suit_comp["bbox"]

            # Keep the small index outline for diagnostics, but use an estimated
            # full-card quadrilateral for the visible overlay and duplicate merge.
            theta = np.radians(float(option["deskew_angle_degrees"]))
            ux, uy = float(np.cos(theta)), float(np.sin(theta))
            length = max(1.0, float(np.hypot(dx, dy)))
            ux_pair, uy_pair = dx / length, dy / length
            if option.get("layout") == "vertical":
                along_start = -(rank_box[3] - rank_box[1]) / 2.0 - 4.0
                along_end = (suit_box[3] - suit_box[1]) / 2.0 + 4.0
                half_width = max(
                    rank_box[2] - rank_box[0], suit_box[2] - suit_box[0]
                ) * 0.72 + 5.0
                index_start = np.array(
                    [rx + ux_pair * along_start, ry + uy_pair * along_start],
                    dtype=np.float32,
                )
                index_end = np.array(
                    [sx + ux_pair * along_end, sy + uy_pair * along_end],
                    dtype=np.float32,
                )
                index_right = np.asarray([uy_pair, -ux_pair], dtype=np.float32)
                index_quad = np.array([
                    index_start - index_right * half_width,
                    index_start + index_right * half_width,
                    index_end + index_right * half_width,
                    index_end - index_right * half_width,
                ], dtype=np.float32)
            else:
                along_start = -(rank_box[2] - rank_box[0]) / 2.0 - 4.0
                along_end = (suit_box[2] - suit_box[0]) / 2.0 + 4.0
                half_height = max(
                    rank_box[3] - rank_box[1], suit_box[3] - suit_box[1]
                ) * 0.62 + 5.0
                index_start = np.array(
                    [rx + ux_pair * along_start, ry + uy_pair * along_start],
                    dtype=np.float32,
                )
                index_end = np.array(
                    [sx + ux_pair * along_end, sy + uy_pair * along_end],
                    dtype=np.float32,
                )
                index_down = np.asarray([-uy_pair, ux_pair], dtype=np.float32)
                index_quad = np.array([
                    index_start - index_down * half_height,
                    index_end - index_down * half_height,
                    index_end + index_down * half_height,
                    index_start + index_down * half_height,
                ], dtype=np.float32)
            card_quad = self._fan_card_quad(
                rank_box,
                suit_box,
                float(option["deskew_angle_degrees"]),
                str(option.get("layout", "horizontal")),
            )
            # A clipped/partly hidden card may extend beyond the desktop edge.
            # Keep its reconstructed polygon inside the captured image.
            card_quad[:, 0] = np.clip(card_quad[:, 0], 0, width - 1)
            card_quad[:, 1] = np.clip(card_quad[:, 1], 0, height - 1)
            index_quad[:, 0] = np.clip(index_quad[:, 0], 0, width - 1)
            index_quad[:, 1] = np.clip(index_quad[:, 1], 0, height - 1)
            card_bbox = self._quad_bbox(card_quad)
            index_bbox = self._quad_bbox(index_quad)
            card_quad_tuple = tuple((int(round(x)), int(round(y))) for x, y in card_quad)
            index_quad_tuple = tuple((int(round(x)), int(round(y))) for x, y in index_quad)
            anchor = ((rx + sx) / 2.0, (ry + sy) / 2.0)

            pair_reports.append({
                "rank": rank, "suit": suit,
                "confidence": round(confidence, 4),
                "rank_confidence": round(rank_conf, 4),
                "suit_confidence": round(suit_conf, 4),
                "rank_bbox": list(rank_box), "suit_bbox": list(suit_box),
                "bbox": [int(v) for v in card_bbox],
                "index_bbox": [int(v) for v in index_bbox],
                "index_quad": [list(point) for point in index_quad_tuple],
                "card_quad": [list(point) for point in card_quad_tuple],
                "angle_degrees": round(float(option["angle_degrees"]), 2),
                "center_angle_degrees": round(float(option.get("center_angle_degrees", 0.0)), 2),
                "baseline_dy": round(float(option.get("baseline_dy", 0.0)), 2),
                "deskew_angle_degrees": round(float(option["deskew_angle_degrees"]), 2),
                "index_distance": round(float(option["distance"]), 2),
                "horizontal_gap": round(float(option["horizontal_gap"]), 2),
                "status": "recognized",
                "pair_score": round(float(option["score"]), 4),
            })

            fan_detections.append(CardDetection(
                rank=rank,
                suit=suit,
                confidence=confidence,
                rank_confidence=rank_conf,
                suit_confidence=suit_conf,
                quad=card_quad_tuple,
                bbox=card_bbox,
                anchor=anchor,
                zone=search_zone,
            ))
            # Green = reconstructed card footprint; cyan = observed index strip.
            cv2.polylines(
                component_overlay,
                [np.asarray(card_quad_tuple, dtype=np.int32).reshape((-1, 1, 2))],
                True, (0, 255, 0), 2, cv2.LINE_AA,
            )
            cv2.polylines(
                component_overlay,
                [np.asarray(index_quad_tuple, dtype=np.int32).reshape((-1, 1, 2))],
                True, (255, 255, 0), 1, cv2.LINE_AA,
            )
            cv2.putText(
                component_overlay, f"{rank}{suit} {confidence:.2f}",
                (max(0, card_bbox[0]), max(15, card_bbox[1] - 3)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1, cv2.LINE_AA,
            )

        debug_masks[f"{debug_prefix}_components"] = component_overlay
        fan_diag = {
            "enabled": True,
            "zone": search_zone,
            "search_region": [left, top, right, bottom],
            "index_edge_validation_enabled": edge_validation_enabled,
            "index_edge_background": edge_background_mode,
            "green_background_coverage": round(green_coverage, 4),
            "dark_background_coverage": round(dark_coverage, 4),
            "index_edge_pairs_tested": edge_pairs_tested,
            "index_edge_pairs_rejected": edge_pairs_rejected,
            "index_edge_fallbacks": edge_validation_fallbacks,
            "search_region_pixels": int((right - left) * (bottom - top)),
            "components": len(components),
            "rank_role_components": len(rank_candidate_indices),
            "suit_role_components": len(suit_candidate_indices),
            "dual_role_components": len(rank_candidate_indices & suit_candidate_indices),
            "geometric_hypotheses": len(geometric_pairs),
            "deskewed_pairs": len(pair_predictions),
            "rotation_retries": len(rotation_jobs),
            "classification_ms": round(classification_ms, 2),
            "pair_candidates": len(pair_options),
            "selected_pairs": len(selected_pair_options),
            "matching_strategy": "maximum_weight_conflict_free",
            "accepted": len(fan_detections),
            "expected_hand_cards": 6 if search_zone == "hand" else 0,
            "missing_hand_cards": max(0, 6 - len(fan_detections)) if search_zone == "hand" else 0,
            "hand_complete": len(fan_detections) >= 6 if search_zone == "hand" else False,
            "rejected": rejected_pairs,
            "components_debug": [
                {
                    "id": index + 1,
                    "color": item["color"],
                    "bbox": list(item["bbox"]),
                    "area": int(item["area"]),
                }
                for index, item in enumerate(raw_components)
                if index in pairable_indices
            ],
            "hypotheses": [
                {
                    "rank_component_id": int(item["rank_index"] + 1),
                    "suit_component_id": int(item["suit_index"] + 1),
                    "rank_bbox": list(raw_components[item["rank_index"]]["bbox"]),
                    "suit_bbox": list(raw_components[item["suit_index"]]["bbox"]),
                    "rank": item["rank_result"][0],
                    "rank_confidence": round(float(item["rank_result"][1]), 4),
                    "suit": item["suit_result"][0],
                    "suit_confidence": round(float(item["suit_result"][1]), 4),
                    "center_angle_degrees": round(float(item["center_angle_degrees"]), 2),
                    "baseline_angle_degrees": round(float(item["angle_degrees"]), 2),
                    "deskew_angle_degrees": round(float(item["deskew_angle_degrees"]), 2),
                    "distance": round(float(item["distance"]), 2),
                    "horizontal_gap": round(float(item["horizontal_gap"]), 2),
                    "layout": item.get("layout", "horizontal"),
                    "paper_bridge_ratio": round(float(item.get("paper_bridge_ratio", 0.0)), 3),
                    "eligible": any(
                        option["rank_comp"]["id"] == item["rank_index"] + 1
                        and option["suit_comp"]["id"] == item["suit_index"] + 1
                        for option in pair_options
                    ),
                }
                for item in pair_predictions[:128]
            ],
            "candidates": pair_reports,
        }
        return fan_detections, fan_diag, debug_masks

    def _extract_mask_candidates(
        self,
        mask_name: str,
        mask: np.ndarray,
        scale: float,
        min_area: float,
        max_area: float,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Extract independent geometry candidates from one threshold mask."""
        contours, _ = cv2.findContours(mask.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        ordered = sorted(contours, key=cv2.contourArea, reverse=True)
        considered = ordered[:800]
        counts: Counter[str] = Counter()
        counts["contours_total"] = len(contours)
        counts["contours_examined"] = len(considered)
        counts["contours_skipped_limit"] = max(0, len(ordered) - len(considered))
        found: list[dict[str, Any]] = []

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

            score = (
                0.55 * (1.0 - min(1.0, abs(ratio - 0.715) / 0.22))
                + 0.45 * max(0.0, min(1.0, fill))
            )
            if scale < 1.0:
                quad /= scale
            bbox = self._quad_bbox(quad)
            diagnostic = {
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
            found.append({
                "quad": quad,
                "score": score,
                "bbox": bbox,
                "diagnostic": diagnostic,
            })
            counts["passed_geometry"] += 1

        return found, dict(counts)

    def _recognize_candidate(
        self,
        frame: np.ndarray,
        index: int,
        candidate: dict[str, Any],
        green_bounds_full: list[int] | None,
    ) -> tuple[CardDetection | None, dict[str, Any], bool, bool]:
        """Recognize one already-deduplicated rectangle without shared mutation."""
        diagnostic = candidate["diagnostic"]
        bbox = self._quad_bbox(candidate["quad"])

        if green_bounds_full is not None:
            card_center_x = (bbox[0] + bbox[2]) / 2.0
            table_left, table_right = green_bounds_full
            if card_center_x < table_left - 10 or card_center_x > table_right + 10:
                diagnostic["recognition_status"] = "outside_detected_green_table"
                return None, {
                    "candidate": index + 1,
                    "bbox": diagnostic["bbox"],
                    "status": "outside_detected_green_table",
                }, True, False

        warped = warp_card(frame, candidate["quad"])
        if warped is None:
            diagnostic["recognition_status"] = "warp_failed"
            return None, {
                "candidate": index + 1,
                "status": "warp_failed",
            }, False, False

        white_ratio = self._white_card_surface_ratio(warped)
        diagnostic["white_surface_ratio"] = round(white_ratio, 4)
        if white_ratio < 0.52:
            diagnostic["recognition_status"] = "not_white_card_surface"
            return None, {
                "candidate": index + 1,
                "bbox": diagnostic["bbox"],
                "status": "not_white_card_surface",
                "white_surface_ratio": round(white_ratio, 4),
            }, False, True

        recognized = self.recognizer.recognize(
            warped,
            profile="durak_click" if green_bounds_full is None else "standard",
        )
        diagnostic["recognized_rank"] = recognized.rank
        diagnostic["recognized_suit"] = recognized.suit
        diagnostic["confidence"] = round(float(recognized.confidence), 4)
        diagnostic["rank_confidence"] = round(float(recognized.rank_confidence), 4)
        diagnostic["suit_confidence"] = round(float(recognized.suit_confidence), 4)
        diagnostic["recognition_orientation"] = int(recognized.orientation)

        if recognized.confidence < self.config.min_confidence:
            diagnostic["recognition_status"] = "below_min_confidence"
            status = "below_min_confidence"
            detection = None
        elif recognized.rank == "?" or recognized.suit == "?":
            diagnostic["recognition_status"] = "unknown_rank_or_suit"
            status = "unknown_rank_or_suit"
            detection = None
        else:
            diagnostic["recognition_status"] = "recognized"
            status = "recognized"
            detection = CardDetection(
                rank=recognized.rank,
                suit=recognized.suit,
                confidence=recognized.confidence,
                rank_confidence=recognized.rank_confidence,
                suit_confidence=recognized.suit_confidence,
                quad=tuple((int(x), int(y)) for x, y in candidate["quad"]),
                bbox=bbox,
                zone=self.zone_for_point(
                    (bbox[0] + bbox[2]) * 0.5,
                    (bbox[1] + bbox[3]) * 0.5,
                    frame.shape,
                ) or "unknown",
            )

        return detection, {
            "candidate": index + 1,
            "bbox": diagnostic["bbox"],
            "status": status,
            "rank": recognized.rank,
            "suit": recognized.suit,
            "confidence": round(float(recognized.confidence), 4),
            "white_surface_ratio": round(white_ratio, 4),
        }, False, False

    def prepare_frame(self, frame: np.ndarray) -> PreparedAnalysis:
        """Stage 1: resize the screen and build reusable masks/scene metadata."""
        if frame is None or frame.size == 0:
            raise ValueError("empty_frame")

        analysis_started = time.perf_counter()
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
            [
                int(round(green_bounds_small[0] / scale)),
                int(round(green_bounds_small[1] / scale)),
            ]
            if green_bounds_small is not None else None
        )
        preprocess_finished = time.perf_counter()

        diagnostics: dict[str, Any] = {
            "frame_shape": [
                int(height), int(width),
                int(frame.shape[2]) if frame.ndim == 3 else 1,
            ],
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
            "timings_ms": {},
        }
        return PreparedAnalysis(
            frame=frame,
            scale=scale,
            green_bounds_full=green_bounds_full,
            min_area=min_area,
            max_area=max_area,
            masks=masks,
            diagnostics=diagnostics,
            debug_masks=debug_masks,
            analysis_started=analysis_started,
            preprocess_finished=preprocess_finished,
        )

    def extract_candidates(
        self,
        prepared: PreparedAnalysis,
        executor: Executor | None = None,
    ) -> CandidateAnalysis:
        """Stage 2: extract contours, rank candidates and deduplicate geometry."""
        diagnostics = prepared.diagnostics
        mask_jobs = list(prepared.masks)
        if executor is not None and len(mask_jobs) > 1:
            scanned_masks = list(executor.map(
                lambda item: self._extract_mask_candidates(
                    item[0], item[1], prepared.scale,
                    prepared.min_area, prepared.max_area,
                ),
                mask_jobs,
            ))
        else:
            scanned_masks = [
                self._extract_mask_candidates(
                    name, mask, prepared.scale, prepared.min_area, prepared.max_area
                )
                for name, mask in mask_jobs
            ]

        found: list[dict[str, Any]] = []
        for (mask_found, mask_counts), (mask_name, _mask) in zip(scanned_masks, mask_jobs):
            found.extend(mask_found)
            diagnostics["masks"][mask_name] = mask_counts

        # Keep the report bounded; the counters above still include all examined contours.
        found.sort(key=lambda item: item["score"], reverse=True)
        diagnostics["candidates_before_dedup"] = len(found)
        selected: list[dict[str, Any]] = []
        selected_boxes: list[tuple[int, int, int, int]] = []
        outside_zones = 0
        for candidate in found:
            bbox = candidate["bbox"]
            zone = self.zone_for_point(
                (bbox[0] + bbox[2]) * 0.5,
                (bbox[1] + bbox[3]) * 0.5,
                prepared.frame.shape,
            )
            if zone is None:
                candidate["diagnostic"]["status"] = "outside_detection_zones"
                outside_zones += 1
                continue
            candidate["zone"] = zone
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
            if (
                id(candidate) not in selected_ids
                and candidate["diagnostic"]["status"] == "pending_dedup"
            ):
                candidate["diagnostic"]["status"] = "max_candidates_limit"

        diagnostics["candidates_after_dedup"] = len(selected)
        diagnostics["candidates_outside_zones"] = outside_zones
        diagnostics["zones_normalized"] = self.get_zones()
        # Include the strongest 250 shape candidates for useful but bounded F9 reports.
        diagnostics["candidates"] = [item["diagnostic"] for item in found[:250]]
        return CandidateAnalysis(
            prepared=prepared,
            selected=selected,
            contours_finished=time.perf_counter(),
        )

    def recognize_candidates(
        self,
        candidate_frame: CandidateAnalysis,
        executor: Executor | None = None,
    ) -> tuple[list[CardDetection], dict[str, Any], dict[str, np.ndarray]]:
        """Stage 3: recognize card glyphs, detect hand indices and merge results."""
        prepared = candidate_frame.prepared
        frame = prepared.frame
        green_bounds_full = prepared.green_bounds_full
        diagnostics = prepared.diagnostics
        debug_masks = prepared.debug_masks
        selected = candidate_frame.selected

        jobs = list(enumerate(selected))

        def recognize_job(job):
            index, candidate = job
            return self._recognize_candidate(frame, index, candidate, green_bounds_full)

        if executor is not None and len(jobs) > 1:
            recognized_jobs = list(executor.map(recognize_job, jobs))
        else:
            recognized_jobs = [recognize_job(job) for job in jobs]

        results: list[CardDetection] = []
        for detection, report, outside_table, non_card in recognized_jobs:
            if detection is not None:
                results.append(detection)
            diagnostics["recognized"].append(report)
        full_cards_finished = time.perf_counter()

        trump_diagnostics, trump_debug = self._detect_trump_suit(frame)
        diagnostics["trump"] = trump_diagnostics
        debug_masks.update(trump_debug)
        diagnostics["game_ui"] = detect_game_ui_state(frame)

        full_hand_cards = {
            (item.rank, item.suit) for item in results if item.zone == "hand"
        }
        if len(full_hand_cards) >= 6:
            # The hand is already complete from full-card OCR. Running the
            # index-pair solver again only re-discovers the same six cards,
            # costs hundreds of milliseconds, and can replace sound labels
            # with weaker guesses from tiny edge fragments.
            fan_results = []
            fan_diagnostics = {
                "enabled": True,
                "zone": "hand",
                "components": 0,
                "geometric_hypotheses": 0,
                "selected_pairs": 0,
                "accepted": 0,
                "rejected": 0,
                "classification_ms": 0.0,
                "expected_hand_cards": 6,
                "missing_hand_cards": 0,
                "hand_complete": True,
                "skipped_reason": "six_full_hand_cards_recognized",
                "candidates": [],
            }
            fan_debug = {}
        else:
            fan_results, fan_diagnostics, fan_debug = self._detect_fan_indices(
                frame, green_bounds_full, [], executor=executor, search_zone="hand"
            )
        diagnostics["fan_index"] = fan_diagnostics
        debug_masks.update(fan_debug)

        table_index_results, table_index_diagnostics, table_index_debug = self._detect_fan_indices(
            frame, green_bounds_full, [], executor=executor, search_zone="table"
        )
        diagnostics["table_index"] = table_index_diagnostics
        debug_masks.update(table_index_debug)

        merged_results = list(results)
        fan_added = 0
        fan_replaced = 0
        fan_duplicates = 0
        for fan_item in fan_results:
            center = fan_item.anchor or (
                (fan_item.bbox[0] + fan_item.bbox[2]) / 2.0,
                (fan_item.bbox[1] + fan_item.bbox[3]) / 2.0,
            )
            matching: list[tuple[int, float, bool]] = []
            # Only compare a hand-index detection against full-card detections.
            # Estimated fan quadrilaterals overlap by design; comparing a new
            # fan card with an already-added fan card suppresses valid neighbours.
            for existing_index, old in enumerate(results):
                polygon = np.asarray(old.quad, dtype=np.float32).reshape((-1, 1, 2))
                inside_quad = cv2.pointPolygonTest(
                    polygon, (float(center[0]), float(center[1])), False
                ) >= 0
                x1, y1, x2, y2 = old.bbox
                inside_bbox = (
                    x1 - 5 <= center[0] <= x2 + 5
                    and y1 - 5 <= center[1] <= y2 + 5
                )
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
                    # Keep the full-card outline but upgrade the label using
                    # the exposed index. Preserve its index anchor for future merges.
                    merged_results[match_index] = CardDetection(
                        rank=fan_item.rank,
                        suit=fan_item.suit,
                        confidence=fan_item.confidence,
                        rank_confidence=fan_item.rank_confidence,
                        suit_confidence=fan_item.suit_confidence,
                        quad=old.quad,
                        bbox=old.bbox,
                        anchor=fan_item.anchor,
                        zone="hand",
                    )
                    fan_replaced += 1
                    fan_item_status = "replaced_weaker_full_card"
                elif not same_card and fan_item.confidence >= old.confidence + 0.08:
                    merged_results[match_index] = fan_item
                    fan_replaced += 1
                    fan_item_status = "replaced_mismatched_full_card"
                else:
                    # Even when full-card OCR wins the rank/suit decision,
                    # the fan-index evidence fixes this object's zone as hand.
                    merged_results[match_index] = CardDetection(
                        rank=old.rank,
                        suit=old.suit,
                        confidence=old.confidence,
                        rank_confidence=old.rank_confidence,
                        suit_confidence=old.suit_confidence,
                        quad=old.quad,
                        bbox=old.bbox,
                        anchor=fan_item.anchor,
                        zone="hand",
                    )
                    fan_duplicates += 1
                    fan_item_status = "duplicate_full_card"
            else:
                merged_results.append(fan_item)
                fan_added += 1
                fan_item_status = "recognized"

            for report in fan_diagnostics.get("candidates", []):
                if (
                    report.get("rank") == fan_item.rank
                    and report.get("suit") == fan_item.suit
                    and report.get("bbox") == list(fan_item.bbox)
                ):
                    report["status"] = fan_item_status
                    break

        table_added = 0
        table_replaced = 0
        table_duplicates = 0
        # A visible index can sit inside another card's reconstructed footprint
        # when the cards overlap. Geometry-only merging would erase the covered
        # card. A standard deck has one copy of each rank/suit, so deduplicate
        # table index results by card identity instead.
        for table_item in table_index_results:
            matching = [
                (index, old) for index, old in enumerate(merged_results)
                if old.zone == "table"
                and old.rank == table_item.rank
                and old.suit == table_item.suit
            ]
            if matching:
                match_index, old = max(
                    matching, key=lambda value: value[1].confidence
                )
                if table_item.confidence > old.confidence:
                    merged_results[match_index] = CardDetection(
                        rank=table_item.rank, suit=table_item.suit,
                        confidence=table_item.confidence,
                        rank_confidence=table_item.rank_confidence,
                        suit_confidence=table_item.suit_confidence,
                        quad=old.quad, bbox=old.bbox,
                        anchor=table_item.anchor, zone="table",
                    )
                    table_replaced += 1
                else:
                    table_duplicates += 1
            else:
                merged_results.append(table_item)
                table_added += 1

        table_index_diagnostics["added_to_overlay"] = table_added
        table_index_diagnostics["replaced_full_card"] = table_replaced
        table_index_diagnostics["duplicates_suppressed"] = table_duplicates
        table_index_diagnostics["identity_deduplication"] = "rank_suit"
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
            fan_quad = fan_item.get("card_quad") or [
                list(point) for point in self._axis_aligned_quad(tuple(fan_item["bbox"]))
            ]
            diagnostics["candidates"].append({
                "mask": "fan-index",
                "bbox": fan_item["bbox"],
                "quad": fan_quad,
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
                "index_bbox": fan_item.get("index_bbox"),
            })

        fan_finished = time.perf_counter()
        diagnostics["timings_ms"] = {
            "preprocess": round(
                (prepared.preprocess_finished - prepared.analysis_started) * 1000.0, 2
            ),
            "contours_and_dedup": round(
                (candidate_frame.contours_finished - prepared.preprocess_finished) * 1000.0, 2
            ),
            "full_cards": round(
                (full_cards_finished - candidate_frame.contours_finished) * 1000.0, 2
            ),
            "fan_and_merge": round((fan_finished - full_cards_finished) * 1000.0, 2),
            "total": round((fan_finished - prepared.analysis_started) * 1000.0, 2),
        }
        merged_results.sort(key=lambda item: (item.bbox[0], item.bbox[1]))
        diagnostics["detections"] = len(merged_results)
        diagnostics["zones"] = {
            "hand": sum(item.zone == "hand" for item in merged_results),
            "table": sum(item.zone == "table" for item in merged_results),
            "unknown": sum(item.zone == "unknown" for item in merged_results),
        }
        return merged_results, diagnostics, debug_masks

    def analyze(
        self, frame: np.ndarray, executor: Executor | None = None
    ) -> tuple[list[CardDetection], dict[str, Any], dict[str, np.ndarray]]:
        """Synchronous compatibility API implemented through the three stages."""
        if frame is None or frame.size == 0:
            return [], {
                "error": "empty_frame", "frame_shape": None,
                "masks": {}, "candidates": [],
            }, {}
        prepared = self.prepare_frame(frame)
        candidates = self.extract_candidates(prepared, executor=executor)
        return self.recognize_candidates(candidates, executor=executor)

    def detect(self, frame: np.ndarray) -> list[CardDetection]:
        """Backward-compatible simple detection API used by tests and integrations."""
        detections, _, _ = self.analyze(frame)
        return detections
