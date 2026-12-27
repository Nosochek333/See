from __future__ import annotations

import hashlib
import os
import platform
import re
import threading
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RANK_CLASSES = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
SUIT_CLASSES = ["S", "H", "D", "C"]
RANK_GLYPHS = {
    "A": ("A", "А", "Т"),
    "2": ("2",), "3": ("3",), "4": ("4",), "5": ("5",),
    "6": ("6",), "7": ("7",), "8": ("8",), "9": ("9",),
    "10": ("10",),
    "J": ("J", "В"),
    "Q": ("Q", "Д"),
    "K": ("K", "К"),
}
SUIT_GLYPHS = {"S": "♠", "H": "♥", "D": "♦", "C": "♣"}


class _NumpyHOG:
    """Small HOG implementation used when OpenCV was built without objdetect."""

    def compute(self, image: np.ndarray) -> np.ndarray:
        gray = np.asarray(image, dtype=np.float32)
        if gray.ndim != 2 or gray.shape != (40, 32):
            raise ValueError("HOG input must be a 32x40 grayscale image")
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
        magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=False)
        angle = np.mod(angle, np.pi)
        bins = angle * (9.0 / np.pi)
        hist = np.zeros((5, 4, 9), dtype=np.float32)
        cell_mag = magnitude.reshape(5, 8, 4, 8).transpose(0, 2, 1, 3).reshape(5, 4, 64)
        cell_bins = bins.reshape(5, 8, 4, 8).transpose(0, 2, 1, 3).reshape(5, 4, 64)
        lower = np.floor(cell_bins).astype(np.int32) % 9
        upper = (lower + 1) % 9
        fraction = cell_bins - np.floor(cell_bins)
        for b in range(9):
            hist[:, :, b] = np.sum(cell_mag * ((lower == b) * (1.0 - fraction) + (upper == b) * fraction), axis=2)
        blocks = []
        for y in range(4):
            for x in range(3):
                block = hist[y:y + 2, x:x + 2].reshape(-1)
                block /= np.sqrt(float(np.dot(block, block)) + 1e-6)
                block = np.minimum(block, 0.2)
                block /= np.sqrt(float(np.dot(block, block)) + 1e-6)
                blocks.append(block)
        return np.concatenate(blocks).reshape(-1, 1)


class GlyphTemplateBank:
    """HOG nearest-template classifier built from fonts installed on the host OS.

    Font files are read locally and are not copied into the project or redistributed.
    """

    def __init__(self, extra_font_dirs: Iterable[Path] | None = None) -> None:
        self.extra_font_dirs = [Path(p) for p in (extra_font_dirs or [])]
        # Some third-party/minimal OpenCV wheels omit objdetect.HOGDescriptor.
        # Keep the application compatible by using a NumPy/OpenCV HOG fallback.
        self._hog_type = getattr(cv2, "HOGDescriptor", None)
        self._hog_local = threading.local()
        self.hog = self._new_hog()
        self._hog_local.instance = self.hog
        self.rank_features: dict[str, list[np.ndarray]] = {k: [] for k in RANK_CLASSES}
        self.suit_features: dict[str, list[np.ndarray]] = {k: [] for k in SUIT_CLASSES}
        self.rank_shape_contours: dict[str, list[np.ndarray]] = {k: [] for k in RANK_CLASSES}
        self.suit_shape_contours: dict[str, list[np.ndarray]] = {k: [] for k in SUIT_CLASSES}
        self.font_count = 0
        self._build()
        self._ensure_fallbacks()
        self._normalize_banks()

    @staticmethod
    def _font_roots() -> list[Path]:
        roots: list[Path] = []
        if os.name == "nt":
            windir = os.environ.get("WINDIR", r"C:\Windows")
            roots.append(Path(windir) / "Fonts")
            local = os.environ.get("LOCALAPPDATA")
            if local:
                roots.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
        elif platform.system() == "Darwin":
            roots.extend([Path("/System/Library/Fonts"), Path("/Library/Fonts"), Path.home() / "Library/Fonts"])
        else:
            roots.extend([
                Path("/usr/share/fonts"), Path("/usr/local/share/fonts"),
                Path.home() / ".fonts", Path.home() / ".local" / "share" / "fonts",
            ])
        return roots

    @classmethod
    def discover_fonts(cls, limit: int = 90, extra_dirs: Iterable[Path] = ()) -> list[Path]:
        found: list[Path] = []
        custom_found: list[Path] = []
        extensions = {".ttf", ".otf", ".ttc"}
        custom_roots = [Path(p) for p in extra_dirs]
        for root in custom_roots + cls._font_roots():
            if not root.exists():
                continue
            try:
                for path in root.rglob("*"):
                    if path.is_file() and path.suffix.lower() in extensions:
                        found.append(path)
                        if any(root == path or root in path.parents for root in custom_roots):
                            custom_found.append(path)
            except OSError:
                continue
        found = list(dict.fromkeys(found))

        # Avoid script-specific Noto fonts such as Georgian/Arabic, which can
        # make unsupported Latin characters look like the same tofu glyph.
        blocked_scripts = (
            "georgian", "armenian", "arabic", "hebrew", "devanagari", "bengali",
            "gurmukhi", "gujarati", "tamil", "telugu", "kannada", "malayalam",
            "thai", "khmer", "lao", "myanmar", "ethiopic", "syriac", "cing",
        )
        latin_fonts: list[Path] = []
        symbol_fonts: list[Path] = []
        other_fonts: list[Path] = []
        for path in found:
            name = re.sub(r"[^a-z0-9]+", "", path.stem.lower())
            if any(script in name for script in blocked_scripts):
                continue
            if any(token in name for token in ("symbol", "wingdings", "webdings")):
                symbol_fonts.append(path)
            elif any(token in name for token in (
                "arial", "timesnewroman", "georgia", "cambria", "calibri",
                "segoeui", "tahoma", "verdana", "couriernew", "dejavusans",
                "dejavuserif", "liberation", "lato", "inter", "roboto",
                "notosans", "notoserif", "ubuntu", "cantarell",
            )):
                latin_fonts.append(path)
            else:
                other_fonts.append(path)

        def family_priority(path: Path) -> tuple[int, str]:
            name = re.sub(r"[^a-z0-9]+", "", path.stem.lower())
            preferred = (
                "arial", "timesnewroman", "georgia", "cambria", "calibri",
                "segoeui", "tahoma", "verdana", "couriernew", "dejavusans",
                "dejavuserif", "liberation", "lato", "inter", "roboto",
                "notosans", "notoserif", "ubuntu", "cantarell",
            )
            for index, token in enumerate(preferred):
                if name.startswith(token):
                    return index, name
            return 999, name

        latin_fonts.sort(key=family_priority)
        symbol_fonts.sort(key=lambda p: p.name.lower())
        other_fonts.sort(key=lambda p: p.name.lower())
        ordered = custom_found + latin_fonts + symbol_fonts + other_fonts
        ordered = list(dict.fromkeys(ordered))
        return ordered[:limit]

    @staticmethod
    def _render(text: str, font: ImageFont.FreeTypeFont, canvas_size: tuple[int, int] = (96, 96)) -> np.ndarray | None:
        image = Image.new("L", canvas_size, 255)
        draw = ImageDraw.Draw(image)
        try:
            box = draw.textbbox((0, 0), text, font=font, stroke_width=0)
            width = box[2] - box[0]
            height = box[3] - box[1]
            if width <= 0 or height <= 0:
                return None
            x = (canvas_size[0] - width) // 2 - box[0]
            y = (canvas_size[1] - height) // 2 - box[1]
            draw.text((x, y), text, font=font, fill=0)
        except Exception:
            return None
        arr = np.asarray(image)
        if np.count_nonzero(arr < 220) < 5:
            return None
        return arr

    @staticmethod
    def normalize_glyph(image: np.ndarray) -> np.ndarray | None:
        if image is None or image.size == 0:
            return None
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        clean = np.zeros_like(mask)
        for idx in range(1, count):
            x, y, w, h, area = stats[idx]
            if area >= 2 and w >= 1 and h >= 2:
                clean[labels == idx] = 255
        points = cv2.findNonZero(clean)
        if points is None:
            return None
        x, y, w, h = cv2.boundingRect(points)
        glyph = clean[y:y + h, x:x + w]
        if glyph.size == 0:
            return None
        target_w, target_h = 28, 36
        scale = min(target_w / max(1, w), target_h / max(1, h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(glyph, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        canvas = np.zeros((40, 32), dtype=np.uint8)
        ox = (32 - new_w) // 2
        oy = (40 - new_h) // 2
        canvas[oy:oy + new_h, ox:ox + new_w] = resized
        return canvas

    def _new_hog(self):
        if callable(self._hog_type):
            return self._hog_type((32, 40), (16, 16), (8, 8), (8, 8), 9)
        return _NumpyHOG()

    def _current_hog(self):
        # OpenCV HOGDescriptor is kept thread-local: each CPU worker owns its
        # own descriptor rather than sharing a mutable native object.
        instance = getattr(self._hog_local, "instance", None)
        if instance is None:
            instance = self._new_hog()
            self._hog_local.instance = instance
        return instance

    def _feature(self, image: np.ndarray) -> np.ndarray | None:
        norm = self.normalize_glyph(image)
        if norm is None:
            return None
        feature = np.asarray(self._current_hog().compute(norm), dtype=np.float32).reshape(-1)
        norm_value = float(np.linalg.norm(feature))
        if norm_value <= 1e-8:
            return None
        return feature / norm_value

    @staticmethod
    def _largest_shape_contour(image: np.ndarray) -> np.ndarray | None:
        if image is None or image.size == 0:
            return None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        border = np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))
        # Source crops have dark ink on a light card; stored font exemplars have
        # already been normalized to white ink on black. Select polarity from
        # the border so both forms produce a foreground suit silhouette.
        threshold_mode = cv2.THRESH_BINARY_INV if float(np.median(border)) >= 127.0 else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray, 0, 255, threshold_mode | cv2.THRESH_OTSU)
        count, labels, stats, _centres = cv2.connectedComponentsWithStats(mask, 8)
        clean = np.zeros_like(mask)
        for index in range(1, count):
            x, y, width, height, area = map(int, stats[index])
            if area >= 3 and width >= 2 and height >= 2:
                clean[labels == index] = 255
        contours, _hierarchy = cv2.findContours(
            clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) < 5.0:
            return None
        return contour.astype(np.int32)

    def _build(self) -> None:
        fonts = self.discover_fonts(extra_dirs=self.extra_font_dirs)
        missing_marker = "\U0010ffff"
        for font_path in fonts:
            font_has_any = False
            for size in (28, 38, 48):
                try:
                    font = ImageFont.truetype(str(font_path), size=size)
                except Exception:
                    continue

                # Reject fonts that substitute the same missing-glyph box for
                # suit symbols. Compare normalized shape fingerprints.
                missing_image = self._render(missing_marker, font)
                missing_norm = self.normalize_glyph(missing_image) if missing_image is not None else None
                missing_hash = hashlib.sha1(missing_norm.tobytes()).hexdigest() if missing_norm is not None else None

                suit_norms: dict[str, np.ndarray] = {}
                for suit, glyph in SUIT_GLYPHS.items():
                    image = self._render(glyph, font)
                    norm = self.normalize_glyph(image) if image is not None else None
                    if norm is None:
                        continue
                    fingerprint = hashlib.sha1(norm.tobytes()).hexdigest()
                    if fingerprint == missing_hash:
                        continue
                    suit_norms[suit] = norm

                distinct_suits = {hashlib.sha1(value.tobytes()).hexdigest() for value in suit_norms.values()}
                if len(distinct_suits) >= 3:
                    for suit, norm in suit_norms.items():
                        feature = self._feature(255 - norm)
                        if feature is not None:
                            self.suit_features[suit].append(feature)
                            contour = self._largest_shape_contour(norm)
                            if contour is not None and len(self.suit_shape_contours[suit]) < 64:
                                self.suit_shape_contours[suit].append(contour)
                            font_has_any = True

                for rank, glyphs in RANK_GLYPHS.items():
                    for glyph in glyphs:
                        image = self._render(glyph, font)
                        if image is None:
                            continue
                        norm = self.normalize_glyph(image)
                        if norm is None:
                            continue
                        fingerprint = hashlib.sha1(norm.tobytes()).hexdigest()
                        if fingerprint == missing_hash:
                            continue
                        feature = self._feature(255 - norm)
                        if feature is not None:
                            self.rank_features[rank].append(feature)
                            contour = self._largest_shape_contour(norm)
                            if contour is not None and len(self.rank_shape_contours[rank]) < 64:
                                self.rank_shape_contours[rank].append(contour)
                            font_has_any = True
            if font_has_any:
                self.font_count += 1

    def _ensure_fallbacks(self) -> None:
        # A small OpenCV-rendered baseline keeps the app operational even with few fonts.
        for rank in RANK_CLASSES:
            if not self.rank_features[rank]:
                for scale in (1.0, 1.2, 1.4):
                    canvas = np.full((96, 96), 255, np.uint8)
                    cv2.putText(canvas, rank, (12, 72), cv2.FONT_HERSHEY_DUPLEX, scale, 0, 3, cv2.LINE_AA)
                    feature = self._feature(canvas)
                    if feature is not None:
                        self.rank_features[rank].append(feature)
                    contour = self._largest_shape_contour(canvas)
                    if contour is not None and not self.rank_shape_contours[rank]:
                        self.rank_shape_contours[rank].append(contour)
        for suit, glyph in SUIT_GLYPHS.items():
            if not self.suit_features[suit]:
                # Geometric silhouette fallback for fonts without suit glyphs.
                canvas = np.zeros((96, 96), np.uint8)
                if suit == "D":
                    pts = np.array([[48, 5], [86, 48], [48, 91], [10, 48]], np.int32)
                    cv2.fillConvexPoly(canvas, pts, 255)
                elif suit == "H":
                    cv2.circle(canvas, (32, 34), 22, 255, -1)
                    cv2.circle(canvas, (64, 34), 22, 255, -1)
                    cv2.fillConvexPoly(canvas, np.array([[10, 38], [86, 38], [48, 91]], np.int32), 255)
                elif suit == "C":
                    cv2.circle(canvas, (31, 31), 20, 255, -1)
                    cv2.circle(canvas, (65, 31), 20, 255, -1)
                    cv2.circle(canvas, (48, 59), 20, 255, -1)
                    cv2.rectangle(canvas, (43, 52), (53, 91), 255, -1)
                else:
                    cv2.circle(canvas, (31, 35), 20, 255, -1)
                    cv2.circle(canvas, (65, 35), 20, 255, -1)
                    cv2.fillConvexPoly(canvas, np.array([[11, 42], [85, 42], [48, 4]], np.int32), 255)
                    cv2.rectangle(canvas, (43, 49), (53, 91), 255, -1)
                feature = self._feature(255 - canvas)
                if feature is not None:
                    self.suit_features[suit].append(feature)
                contour = self._largest_shape_contour(canvas)
                if contour is not None and not self.suit_shape_contours[suit]:
                    self.suit_shape_contours[suit].append(contour)

    @staticmethod
    def _pack_bank(
        banks: dict[str, np.ndarray],
    ) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
        """Flatten per-class template matrices for one batched matrix multiply."""
        labels: list[str] = []
        offsets: list[int] = []
        chunks: list[np.ndarray] = []
        cursor = 0
        for label, values in banks.items():
            matrix = np.asarray(values, dtype=np.float32)
            if matrix.ndim != 2 or matrix.shape[0] == 0:
                continue
            labels.append(label)
            offsets.append(cursor)
            chunks.append(matrix)
            cursor += int(matrix.shape[0])

        if not chunks:
            return (), np.empty(0, dtype=np.intp), np.empty((0, 0), dtype=np.float32)
        flattened = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)
        return tuple(labels), np.asarray(offsets, dtype=np.intp), flattened

    def _normalize_banks(self) -> None:
        self.rank_matrix = {
            key: np.ascontiguousarray(np.stack(values), dtype=np.float32)
            for key, values in self.rank_features.items() if values
        }
        self.suit_matrix = {
            key: np.ascontiguousarray(np.stack(values), dtype=np.float32)
            for key, values in self.suit_features.items() if values
        }
        self.rank_labels, self.rank_offsets, self.rank_flat_matrix = self._pack_bank(self.rank_matrix)
        self.suit_labels, self.suit_offsets, self.suit_flat_matrix = self._pack_bank(self.suit_matrix)

    @staticmethod
    def _best_match(feature: np.ndarray | None, banks: dict[str, np.ndarray], allowed: set[str] | None = None) -> tuple[str, float]:
        """Reference scalar matcher retained for compatibility and regression tests."""
        if feature is None or not banks:
            return "?", 0.0
        scores: list[tuple[str, float]] = []
        for label, templates in banks.items():
            if allowed is not None and label not in allowed:
                continue
            sims = templates @ feature
            scores.append((label, float(np.max(sims))))
        scores.sort(key=lambda pair: pair[1], reverse=True)
        if not scores:
            return "?", 0.0
        best_label, best_score = scores[0]
        second = scores[1][1] if len(scores) > 1 else 0.0
        confidence = max(0.0, min(1.0, (best_score - 0.18) / 0.72))
        margin = max(0.0, min(1.0, (best_score - second + 0.035) / 0.18))
        return best_label, confidence * (0.72 + 0.28 * margin)

    @staticmethod
    def _result_from_scores(
        labels: tuple[str, ...], scores: np.ndarray, allowed: set[str] | None = None
    ) -> tuple[str, float]:
        ranked = [
            (label, float(score))
            for label, score in zip(labels, scores)
            if allowed is None or label in allowed
        ]
        ranked.sort(key=lambda pair: pair[1], reverse=True)
        if not ranked:
            return "?", 0.0
        best_label, best_score = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        confidence = max(0.0, min(1.0, (best_score - 0.18) / 0.72))
        margin = max(0.0, min(1.0, (best_score - second + 0.035) / 0.18))
        return best_label, confidence * (0.72 + 0.28 * margin)

    def extract_features(self, images, executor=None) -> list[np.ndarray | None]:
        """Extract HOG features; independent glyphs may be prepared in parallel."""
        images = list(images)
        if executor is not None and len(images) > 1:
            return list(executor.map(self._feature, images))
        return [self._feature(image) for image in images]

    def _classify_suit_shape(
        self, image: np.ndarray | None, allowed: set[str] | None = None
    ) -> tuple[str, float, dict[str, float]]:
        """Contour-shape vote to distinguish suits within their colour family."""
        if image is None or getattr(image, "size", 0) == 0:
            return "?", 0.0, {}
        candidate = self._largest_shape_contour(image)
        if candidate is None:
            return "?", 0.0, {}
        labels = [label for label in SUIT_CLASSES if allowed is None or label in allowed]
        distances: dict[str, float] = {}
        for label in labels:
            templates = self.suit_shape_contours.get(label, [])
            if not templates:
                continue
            values = []
            for template in templates:
                try:
                    value = float(cv2.matchShapes(
                        candidate, template, cv2.CONTOURS_MATCH_I1, 0.0
                    ))
                except cv2.error:
                    continue
                if np.isfinite(value):
                    values.append(value)
            if values:
                distances[label] = float(np.mean(sorted(values)[:5]))
        ranked = sorted(distances.items(), key=lambda item: item[1])
        if not ranked:
            return "?", 0.0, distances
        best_label, best_distance = ranked[0]
        second_distance = ranked[1][1] if len(ranked) > 1 else best_distance + 1.0
        margin = max(0.0, second_distance - best_distance)
        confidence = max(0.0, min(
            0.96, 0.62 + min(0.28, margin * 2.2) - min(0.16, best_distance * 0.10)
        ))
        if best_distance > 1.25 or margin < 0.012:
            confidence *= 0.72
        return best_label, confidence, distances

    def _classify_rank_shape(
        self, image: np.ndarray | None
    ) -> tuple[str, float, dict[str, float]]:
        """Use contour topology to disambiguate rank letters from similar digits."""
        if image is None or getattr(image, "size", 0) == 0:
            return "?", 0.0, {}
        candidate = self._largest_shape_contour(image)
        if candidate is None:
            return "?", 0.0, {}

        # Only rank classes that commonly collide in the small/partly covered
        # corner print are compared. Keep the template bank deliberately small.
        labels = ("6", "9", "10", "J", "Q", "K", "A")
        distances: dict[str, float] = {}
        for label in labels:
            templates = self.rank_shape_contours.get(label, [])
            if not templates:
                continue
            values: list[float] = []
            for template in templates[:20]:
                try:
                    value = float(cv2.matchShapes(
                        candidate, template, cv2.CONTOURS_MATCH_I1, 0.0
                    ))
                except cv2.error:
                    continue
                if np.isfinite(value):
                    values.append(value)
            if values:
                distances[label] = float(np.mean(sorted(values)[:5]))

        ranked = sorted(distances.items(), key=lambda item: item[1])
        if not ranked:
            return "?", 0.0, distances
        best_label, best_distance = ranked[0]
        second_distance = ranked[1][1] if len(ranked) > 1 else best_distance + 1.0
        margin = max(0.0, second_distance - best_distance)
        confidence = max(
            0.0,
            min(0.99, 0.72 + min(0.25, margin * 2.5) - min(0.22, best_distance * 0.14)),
        )
        if best_distance > 0.90 or margin < 0.025:
            confidence *= 0.70
        return best_label, confidence, distances

    def classify_features(
        self,
        features: list[np.ndarray | None],
        roles: list[str],
        allowed_suits: list[set[str] | None] | None = None,
        suit_images: list[np.ndarray | None] | None = None,
        use_shape: bool = False,
        rank_images: list[np.ndarray | None] | None = None,
        use_rank_shape: bool = False,
    ) -> list[tuple[tuple[str, float], tuple[str, float]]]:
        """Classify many already-extracted glyphs with one matrix multiply per role."""
        if len(features) != len(roles):
            raise ValueError("features and roles must have equal lengths")
        if allowed_suits is None:
            allowed_suits = [None] * len(features)
        elif len(allowed_suits) != len(features):
            raise ValueError("allowed_suits and features must have equal lengths")
        if suit_images is not None and len(suit_images) != len(features):
            raise ValueError("suit_images and features must have equal lengths")
        if rank_images is not None and len(rank_images) != len(features):
            raise ValueError("rank_images and features must have equal lengths")

        valid_roles = {"rank", "suit", "both"}
        if any(role not in valid_roles for role in roles):
            raise ValueError("role must be 'rank', 'suit', or 'both'")

        results: list[list[tuple[str, float]]] = [
            [("?", 0.0), ("?", 0.0)] for _ in features
        ]

        rank_indices = [
            index for index, (feature, role) in enumerate(zip(features, roles))
            if feature is not None and role in {"rank", "both"}
        ]
        if rank_indices:
            rank_batch = np.ascontiguousarray(
                np.stack([features[index] for index in rank_indices]), dtype=np.float32
            )
            similarities = rank_batch @ self.rank_flat_matrix.T
            class_scores = np.maximum.reduceat(similarities, self.rank_offsets, axis=1)
            for row, index in enumerate(rank_indices):
                hog_result = self._result_from_scores(
                    self.rank_labels, class_scores[row]
                )
                results[index][0] = hog_result
                if (
                    use_rank_shape and rank_images is not None
                    and (
                        hog_result[0] in {"6", "9"}
                        or (
                            hog_result[0] in {"J", "Q", "K", "A", "10"}
                            and hog_result[1] < 0.80
                        )
                    )
                ):
                    shape_label, shape_confidence, _shape_distances = self._classify_rank_shape(
                        rank_images[index]
                    )
                    # Shape can correct a strong but topologically wrong OCR read
                    # (notably 9/J and 6/9) when its contour match is decisive.
                    if (
                        shape_label != "?"
                        and shape_confidence >= 0.84
                        and shape_label != hog_result[0]
                    ):
                        results[index][0] = (shape_label, shape_confidence)

        suit_indices = [
            index for index, (feature, role) in enumerate(zip(features, roles))
            if feature is not None and role in {"suit", "both"}
        ]
        if suit_indices:
            suit_batch = np.ascontiguousarray(
                np.stack([features[index] for index in suit_indices]), dtype=np.float32
            )
            similarities = suit_batch @ self.suit_flat_matrix.T
            class_scores = np.maximum.reduceat(similarities, self.suit_offsets, axis=1)
            for row, index in enumerate(suit_indices):
                hog_result = self._result_from_scores(
                    self.suit_labels, class_scores[row], allowed=allowed_suits[index]
                )
                results[index][1] = hog_result
                if use_shape and suit_images is not None and hog_result[1] < 0.78:
                    shape_label, shape_confidence, _shape_distances = self._classify_suit_shape(
                        suit_images[index], allowed=allowed_suits[index]
                    )
                    # Shape is a second opinion only for an uncertain HOG result.
                    # Never overrule a stable template match on its own.
                    if (
                        shape_label != "?"
                        and shape_confidence >= 0.84
                        and shape_confidence >= hog_result[1] + 0.12
                    ):
                        results[index][1] = (shape_label, shape_confidence)

        return [(item[0], item[1]) for item in results]

    def classify_many(
        self,
        images,
        roles: list[str],
        allowed_suits: list[set[str] | None] | None = None,
        executor=None,
        *,
        use_shape: bool = False,
    ) -> list[tuple[tuple[str, float], tuple[str, float]]]:
        """Extract and classify a group of glyphs while batching template comparisons."""
        images = list(images)
        features = self.extract_features(images, executor=executor)
        return self.classify_features(
            features, roles, allowed_suits, suit_images=images, use_shape=use_shape
        )

    def classify_rank(self, image: np.ndarray, *, use_shape: bool = False) -> tuple[str, float]:
        feature = self._feature(image)
        return self.classify_features(
            [feature], ["rank"], rank_images=[image], use_rank_shape=use_shape
        )[0][0]

    def classify_suit(
        self, image: np.ndarray, allowed: set[str] | None = None, *, use_shape: bool = False
    ) -> tuple[str, float]:
        feature = self._feature(image)
        return self.classify_features(
            [feature], ["suit"], [allowed], suit_images=[image], use_shape=use_shape
        )[0][1]

    def classify_both(
        self, image: np.ndarray, allowed_suits: set[str] | None = None, *, use_shape: bool = False
    ) -> tuple[tuple[str, float], tuple[str, float]]:
        feature = self._feature(image)
        return self.classify_features(
            [feature], ["both"], [allowed_suits], suit_images=[image], use_shape=use_shape
        )[0]

    def diagnostics(self) -> dict[str, int]:
        return {
            "font_count": self.font_count,
            "rank_templates": sum(len(v) for v in self.rank_features.values()),
            "suit_templates": sum(len(v) for v in self.suit_features.values()),
        }
