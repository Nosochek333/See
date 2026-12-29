from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .template_bank import GlyphTemplateBank


@dataclass(frozen=True)
class CardRecognition:
    rank: str
    suit: str
    confidence: float
    rank_confidence: float
    suit_confidence: float
    orientation: int


class CardRecognizer:
    """Recognize a standard playing-card corner after the card is rectified."""

    def __init__(self, templates: GlyphTemplateBank) -> None:
        self.templates = templates

    @staticmethod
    def _component_group_crop(corner: np.ndarray, split_y: float, top_group: bool) -> np.ndarray | None:
        """Separate the rank row and suit pip by connected-component vertical position.

        This avoids mixing the descender of J/Q with the suit icon below it.
        It also keeps both components of the rank "10" together.
        """
        if corner is None or corner.size == 0:
            return None
        gray = cv2.cvtColor(corner, cv2.COLOR_BGR2GRAY) if corner.ndim == 3 else corner
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
        selected: list[int] = []
        for idx in range(1, count):
            x, y, w, h, area = stats[idx]
            if area < 4 or w < 1 or h < 2:
                continue
            # Ignore card-border fragments: they touch the crop boundary and
            # otherwise connect the whole corner into one giant component.
            if x <= 1 or y <= 1 or x + w >= corner.shape[1] - 1 or y + h >= corner.shape[0] - 1:
                continue
            if area > corner.shape[0] * corner.shape[1] * 0.28:
                continue
            center_y = float(centers[idx][1])
            if (top_group and center_y < split_y) or (not top_group and center_y >= split_y):
                selected.append(idx)
        if not selected:
            return None
        x1 = min(int(stats[i][0]) for i in selected)
        y1 = min(int(stats[i][1]) for i in selected)
        x2 = max(int(stats[i][0] + stats[i][2]) for i in selected)
        y2 = max(int(stats[i][1] + stats[i][3]) for i in selected)
        pad = 2
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(corner.shape[1], x2 + pad), min(corner.shape[0], y2 + pad)
        return corner[y1:y2, x1:x2]

    @staticmethod
    def _red_ratio(image: np.ndarray) -> float:
        if image.size == 0:
            return 0.0
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        red = (((h <= 12) | (h >= 168)) & (s >= 55) & (v >= 65) & (v <= 252))
        dark = (v <= 175) & (s <= 90)
        ink = red | dark
        total = int(np.count_nonzero(ink))
        if total == 0:
            return 0.5
        return float(np.count_nonzero(red)) / total

    @staticmethod
    def _isolated_components_crop(image: np.ndarray, border: int = 5) -> np.ndarray | None:
        """Crop printed corner symbols while ignoring the card's outer frame.

        Some web games put the rank in the upper-left corner and the suit in the
        upper-right corner. The old extractor treated both symbols as a vertical
        stack, and the card frame often connected the glyph to the crop border.
        Removing a narrow mask border separates the printed symbol from that frame.
        """
        if image is None or image.size == 0:
            return None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        edge = max(1, min(int(border), max(1, min(mask.shape) // 5)))
        mask[:edge, :] = 0
        mask[-edge:, :] = 0
        mask[:, :edge] = 0
        mask[:, -edge:] = 0

        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        selected: list[int] = []
        max_component_area = image.shape[0] * image.shape[1] * 0.45
        for index in range(1, count):
            x, y, width, height, area = stats[index]
            if area < 4 or width < 2 or height < 2 or area > max_component_area:
                continue
            selected.append(index)
        if not selected:
            return None

        x1 = min(int(stats[index][0]) for index in selected)
        y1 = min(int(stats[index][1]) for index in selected)
        x2 = max(int(stats[index][0] + stats[index][2]) for index in selected)
        y2 = max(int(stats[index][1] + stats[index][3]) for index in selected)
        pad = 2
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(image.shape[1], x2 + pad), min(image.shape[0], y2 + pad)
        return image[y1:y2, x1:x2]

    @classmethod
    def _color_family(cls, image: np.ndarray | None) -> str | None:
        if image is None or image.size == 0:
            return None
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        red = ((hue <= 12) | (hue >= 168)) & (saturation >= 55) & (value >= 65) & (value <= 252)
        dark = (value <= 175) & (saturation <= 90)
        ink_count = int(np.count_nonzero(red | dark))
        # A blank/washed-out crop has no colour evidence; it must not default
        # to hearts just because _red_ratio's empty-mask sentinel is 0.5.
        minimum_ink = max(4, int(round(image.shape[0] * image.shape[1] * 0.012)))
        if ink_count < minimum_ink:
            return None
        red_ratio = float(np.count_nonzero(red)) / ink_count
        if red_ratio > 0.18:
            return "red"
        if red_ratio < 0.025:
            return "black"
        return None

    def _classify_suit_crop(
        self, crop: np.ndarray | None, *, color_hint: str | None = None
    ) -> tuple[str, float, float]:
        if crop is None or crop.size == 0:
            return "?", 0.0, 0.5
        red_ratio = self._red_ratio(crop)
        family = self._color_family(crop) or color_hint
        if family == "red":
            allowed_suits = {"H", "D"}
        elif family == "black":
            allowed_suits = {"S", "C"}
        else:
            # Unknown ink colour is not allowed to jump to the opposite family.
            return "?", 0.0, red_ratio
        suit, confidence = self.templates.classify_suit(crop, allowed=allowed_suits)
        return suit, confidence, red_ratio

    def _recognize_central_ten(self, crop: np.ndarray | None) -> tuple[str, float] | None:
        """Recognize the two printed glyphs of a central '10' as one card rank.

        A whole-glyph HOG comparison can confuse the compressed two-digit
        shape with Q/Д. This path requires the characteristic structure:
        a narrow left-hand '1' plus a closed, oval zero to its right.
        """
        if crop is None or crop.size == 0:
            return None

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        _, mask = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        total_ink = int(np.count_nonzero(mask))
        if total_ink < 12:
            return None

        count, labels, stats, _centers = cv2.connectedComponentsWithStats(mask, 8)
        min_area = max(4, int(round(total_ink * 0.012)))
        components: list[dict[str, int]] = []
        for component_id in range(1, count):
            x, y, width, height, area = (
                int(value) for value in stats[component_id]
            )
            if area < min_area or width < 2 or height < max(5, int(crop.shape[0] * 0.28)):
                continue
            components.append({
                "id": component_id, "x": x, "y": y,
                "w": width, "h": height, "area": area,
            })

        if len(components) < 2:
            return None

        # A zero is a single connected glyph with an enclosed counter.
        zero_candidates: list[tuple[dict[str, int], float]] = []
        for component in components:
            x, y, width, height = (
                component["x"], component["y"], component["w"], component["h"]
            )
            component_mask = np.where(
                labels[y:y + height, x:x + width] == component["id"],
                255, 0,
            ).astype(np.uint8)
            contours, hierarchy = cv2.findContours(
                component_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
            )
            if hierarchy is None or not contours:
                continue
            children = [
                index for index, relation in enumerate(hierarchy[0])
                if int(relation[3]) >= 0
            ]
            if len(children) not in (1, 2):
                continue

            outer_area = max(
                (cv2.contourArea(contours[index])
                 for index, relation in enumerate(hierarchy[0])
                 if int(relation[3]) < 0),
                default=0.0,
            )
            hole_area = sum(cv2.contourArea(contours[index]) for index in children)
            hole_ratio = hole_area / max(1.0, outer_area)
            aspect = width / max(1.0, float(height))
            if not (0.32 <= aspect <= 1.20 and 0.07 <= hole_ratio <= 0.72):
                continue
            zero_candidates.append((component, hole_ratio))

        for zero, _hole_ratio in sorted(
            zero_candidates, key=lambda item: item[0]["area"], reverse=True
        ):
            zx, zy, zw, zh = (
                zero["x"], zero["y"], zero["w"], zero["h"]
            )
            left_components = [
                item for item in components
                if item["id"] != zero["id"]
                and item["x"] + item["w"] <= zx + 1
            ]
            if not left_components:
                continue

            lx = min(item["x"] for item in left_components)
            ly = min(item["y"] for item in left_components)
            lx2 = max(item["x"] + item["w"] for item in left_components)
            ly2 = max(item["y"] + item["h"] for item in left_components)
            lw, lh = lx2 - lx, ly2 - ly
            gap = zx - lx2
            vertical_overlap = max(
                0, min(ly2, zy + zh) - max(ly, zy)
            ) / max(1.0, float(min(lh, zh)))
            center_offset = abs((ly + ly2) - (zy + zy + zh * 2)) / 2.0

            # Q/Д is normally one connected glyph. Requiring a separate,
            # full-height narrow '1' to the left of the oval zero avoids
            # interpreting a broken tail or a letter counter as the digit 1.
            if not (
                0.58 <= lh / max(1.0, float(zh)) <= 1.42
                and lw <= 0.78 * zh
                and -1 <= gap <= 0.42 * zh
                and vertical_overlap >= 0.62
                and center_offset <= 0.22 * zh
            ):
                continue

            left_mask = np.zeros_like(mask)
            for item in left_components:
                left_mask[labels == item["id"]] = 255
            left_crop = np.full(
                (lh + 4, lw + 4), 255, dtype=np.uint8
            )
            left_crop[2:2 + lh, 2:2 + lw][
                left_mask[ly:ly2, lx:lx2] > 0
            ] = 0
            left_rank, left_confidence = self.templates.classify_rank(left_crop)
            if left_rank != "1" or left_confidence < 0.42:
                continue

            # The geometry is the decisive evidence; the known '1' template
            # is an independent check. Keep confidence conservative instead
            # of inheriting the misleading whole-glyph Q score.
            rank_confidence = min(0.92, 0.55 + 0.35 * float(left_confidence))
            return "10", rank_confidence

        return None

    def recognize(self, card_image: np.ndarray, *, profile: str = "standard") -> CardRecognition:
        """Recognize corner indices in both common card-index layouts.

        Newer web-game decks often put the rank in the upper-left and suit in
        the upper-right. Traditional decks commonly stack both in the same
        upper-left corner. Both geometries are evaluated independently so a
        blank opposite corner cannot override a valid traditional index.
        """
        if card_image is None or card_image.size == 0:
            return CardRecognition("?", "?", 0.0, 0.0, 0.0, 0)

        candidates: list[CardRecognition] = []

        # Durak.click puts a large rank and suit pip in the centre of each
        # otherwise flat card. The tiny corner index is visually secondary;
        # reading the two large central glyphs is much more reliable and keeps
        # the small corner print from contaminating the crop.
        if profile == "durak_click":
            # These cards are upright in the new interface. Their large rank
            # occupies the upper centre and the large suit pip the lower centre.
            # Use nearly the full card width: "10" is much wider than a single
            # face glyph and must not be clipped into something Q-like.
            oriented = cv2.resize(
                card_image, (200, 280), interpolation=cv2.INTER_CUBIC
            )
            # Exclude tiny mirrored corner indices. The large rank is
            # centred in the upper half; the main suit pip sits below it.
            central_rank_region = oriented[30:120, 25:175]
            central_rank_crop = self._isolated_components_crop(
                central_rank_region, border=4
            )
            if central_rank_crop is None:
                central_rank_crop = central_rank_region
            central_suit_region = oriented[125:245, 35:165]
            central_suit_crop = self._isolated_components_crop(
                central_suit_region, border=4
            )
            if central_suit_crop is None:
                central_suit_crop = central_suit_region
            ten_match = self._recognize_central_ten(central_rank_crop)
            if ten_match is not None:
                rank, rank_confidence = ten_match
            else:
                rank, rank_confidence = self.templates.classify_rank(
                    central_rank_crop
                )
            rank_family = self._color_family(central_rank_crop)
            suit, suit_confidence, _ratio = self._classify_suit_crop(
                central_suit_crop,
                color_hint=rank_family or self._color_family(central_suit_crop),
            )
            central_confidence = min(rank_confidence, suit_confidence)
            if (
                rank != "?" and suit != "?"
                and central_confidence >= 0.50
            ):
                return CardRecognition(
                    rank=rank,
                    suit=suit,
                    confidence=central_confidence,
                    rank_confidence=rank_confidence,
                    suit_confidence=suit_confidence,
                    orientation=0,
                )

        for orientation in range(4):
            oriented = np.rot90(card_image, orientation).copy()
            oriented = cv2.resize(oriented, (200, 280), interpolation=cv2.INTER_CUBIC)

            # Layout 1: rank top-left, suit top-right.
            rank_zone = oriented[7:105, 5:92]
            rank_crop = self._isolated_components_crop(rank_zone, border=5)
            rank, rank_confidence = self.templates.classify_rank(rank_crop)
            rank_family = self._color_family(rank_crop)
            suit_zone = oriented[7:105, 108:195]
            suit_crop = self._isolated_components_crop(suit_zone, border=5)
            suit, suit_confidence, _red_ratio = self._classify_suit_crop(
                suit_crop, color_hint=rank_family
            )
            new_confidence = float(np.sqrt(max(0.0, rank_confidence * suit_confidence)))
            candidates.append(CardRecognition(
                rank=rank,
                suit=suit,
                confidence=new_confidence,
                rank_confidence=rank_confidence,
                suit_confidence=suit_confidence,
                orientation=orientation,
            ))

            # Layout 2: rank above suit in the same upper-left corner. Keep the
            # original extraction and conservative min-confidence semantics.
            legacy_corner = oriented[4:112, 4:76]
            legacy_rank_crop = self._component_group_crop(
                legacy_corner, split_y=46.0, top_group=True
            )
            legacy_suit_crop = self._component_group_crop(
                legacy_corner, split_y=46.0, top_group=False
            )
            legacy_rank, legacy_rank_conf = self.templates.classify_rank(legacy_rank_crop)
            legacy_rank_family = self._color_family(legacy_rank_crop)
            legacy_suit, legacy_suit_conf, _legacy_red = self._classify_suit_crop(
                legacy_suit_crop, color_hint=legacy_rank_family
            )
            candidates.append(CardRecognition(
                rank=legacy_rank,
                suit=legacy_suit,
                confidence=min(legacy_rank_conf, legacy_suit_conf),
                rank_confidence=legacy_rank_conf,
                suit_confidence=legacy_suit_conf,
                orientation=orientation,
            ))

        candidates.sort(key=lambda result: result.confidence, reverse=True)
        return candidates[0] if candidates else CardRecognition("?", "?", 0.0, 0.0, 0.0, 0)


def warp_card(frame: np.ndarray, quad: np.ndarray) -> np.ndarray | None:
    """Perspective-correct a four-point card outline to a canonical portrait card."""
    points = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]

    # Find the shorter edge pair and make one of those edges the top edge.
    edges = [float(np.linalg.norm(ordered[(i + 1) % 4] - ordered[i])) for i in range(4)]
    if edges[0] > edges[1]:
        ordered = np.roll(ordered, -1, axis=0)

    width, height = 200, 280
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(ordered.astype(np.float32), target)
    warped = cv2.warpPerspective(frame, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if warped.size == 0:
        return None
    return warped
