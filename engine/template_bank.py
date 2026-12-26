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

    def _normalize_banks(self) -> None:
        self.rank_matrix = {key: np.stack(values) for key, values in self.rank_features.items() if values}
        self.suit_matrix = {key: np.stack(values) for key, values in self.suit_features.items() if values}

    @staticmethod
    def _best_match(feature: np.ndarray | None, banks: dict[str, np.ndarray], allowed: set[str] | None = None) -> tuple[str, float]:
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
        # Convert the raw cosine score into a conservative confidence. The margin
        # discourages a confident label when multiple classes look almost identical.
        confidence = max(0.0, min(1.0, (best_score - 0.18) / 0.72))
        margin = max(0.0, min(1.0, (best_score - second + 0.035) / 0.18))
        return best_label, confidence * (0.72 + 0.28 * margin)

    def classify_rank(self, image: np.ndarray) -> tuple[str, float]:
        return self._best_match(self._feature(image), self.rank_matrix)

    def classify_suit(self, image: np.ndarray, allowed: set[str] | None = None) -> tuple[str, float]:
        return self._best_match(self._feature(image), self.suit_matrix, allowed=allowed)

    def classify_rank_and_suit(
        self, image: np.ndarray, allowed_suits: set[str] | None = None
    ) -> tuple[str, str, float, float]:
        """Extract a single HOG feature and compare it with both template banks."""
        feature = self._feature(image)
        rank, rank_confidence = self._best_match(feature, self.rank_matrix)
        suit, suit_confidence = self._best_match(
            feature, self.suit_matrix, allowed=allowed_suits
        )
        return rank, suit, rank_confidence, suit_confidence

    def diagnostics(self) -> dict[str, int]:
        return {
            "font_count": self.font_count,
            "rank_templates": sum(len(v) for v in self.rank_features.values()),
            "suit_templates": sum(len(v) for v in self.suit_features.values()),
        }
