import unittest
import tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from engine.card_recognizer import CardRecognizer, warp_card
from engine.config import VisionConfig, load_config, save_zones
from engine.detector import CandidateAnalysis, CardDetection, PreparedAnalysis, ScreenCardDetector
from engine.template_bank import GlyphTemplateBank, RANK_CLASSES, SUIT_GLYPHS


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = GlyphTemplateBank()


    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "screenshots").is_dir(), "screenshot fixtures removed from repository")
    def test_screen_000_detects_all_six_hand_cards_and_exposed_trump(self):
        image_path = Path(__file__).resolve().parents[1] / "screenshots" / "000.jpg"
        self.assertTrue(image_path.is_file(), "screenshots/000.jpg fixture is missing")
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)

        detector = ScreenCardDetector(CardRecognizer(self.bank), VisionConfig())
        detections, diagnostics, _debug = detector.analyze(frame)
        hand = [
            detection for detection in detections
            if detection.bbox[1] >= int(frame.shape[0] * 0.68)
        ]
        actual_hand = sorted(f"{item.rank}{item.suit}" for item in hand)
        trump = diagnostics.get("trump", {})
        self.assertEqual(
            actual_hand,
            ["6C", "7D", "9D", "9H", "9S", "QC"],
            msg="The far-right Q♣ or another exposed hand card was missed/misread.",
        )
        self.assertTrue(trump.get("detected"), msg=f"Trump was not detected: {trump}")
        self.assertEqual((trump.get("rank"), trump.get("suit")), ("9", "C"), msg=str(trump))
        self.assertGreaterEqual(float(trump.get("rank_confidence", 0.0)), 0.55)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "screenshots").is_dir(), "screenshot fixtures removed from repository")
    def test_uploaded_latest_screenshot_separates_hand_and_central_table(self):
        image_path = Path(__file__).resolve().parents[1] / "screenshots" / "image.png"
        if not image_path.is_file():
            self.skipTest("latest uploaded screenshot is downloaded by CI")
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)
        detector = ScreenCardDetector(CardRecognizer(self.bank), VisionConfig())
        with ThreadPoolExecutor(max_workers=4) as executor:
            detections, diagnostics, _debug = detector.analyze(frame, executor=executor)
        hand = [(item.rank, item.suit) for item in detections if item.zone == "hand"]
        table = [(item.rank, item.suit) for item in detections if item.zone == "table"]
        # Live screenshots can be captured mid-round with cards partly covered.
        # Keep the six-card target explicit without fabricating a hidden card.
        self.assertGreaterEqual(len(hand), 5)
        self.assertLessEqual(len(hand), 6)
        self.assertGreaterEqual(len(table), 1)
        self.assertEqual(diagnostics["zones"]["hand"], len(hand))
        self.assertEqual(diagnostics["fan_index"]["expected_hand_cards"], 6)
        self.assertEqual(len(detections), len(hand) + len(table))

    def test_pair_assignment_chooses_two_compatible_pairs_over_one_greedy_pair(self):
        options = [
            {"rank_comp": {"id": 1}, "suit_comp": {"id": 2}, "score": 0.95},
            {"rank_comp": {"id": 1}, "suit_comp": {"id": 3}, "score": 0.89},
            {"rank_comp": {"id": 4}, "suit_comp": {"id": 2}, "score": 0.89},
        ]
        selected = ScreenCardDetector._select_non_conflicting_pairs(options)
        selected_pairs = {
            (item["rank_comp"]["id"], item["suit_comp"]["id"])
            for item in selected
        }
        self.assertEqual(selected_pairs, {(1, 3), (4, 2)})

    def test_reconstructed_fan_card_quad_has_full_card_aspect_and_tilt(self):
        rank_bbox = (100, 100, 120, 128)
        suit_bbox = (150, 110, 172, 136)
        angle = 28.0
        quad = ScreenCardDetector._fan_card_quad(rank_bbox, suit_bbox, angle)
        self.assertEqual(quad.shape, (4, 2))
        along = quad[1] - quad[0]
        down = quad[3] - quad[0]
        width = float(np.linalg.norm(along))
        height = float(np.linalg.norm(down))
        self.assertGreater(width, 65.0)
        self.assertGreater(height, width)
        self.assertAlmostEqual(width / height, 0.69, delta=0.01)
        self.assertGreater(abs(float(along[1] / max(1.0, along[0]))), 0.30)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "screenshots").is_dir(), "screenshot fixtures removed from repository")
    def test_calibrates_rank_crop_for_rotated_exposed_trump_card(self):
        image_path = Path(__file__).resolve().parents[1] / "screenshots" / "3.jpg"
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)
        height, width = frame.shape[:2]
        crops = []
        for name, x1, x2, y1, y2 in (
            ("tight", 27, 57, 330, 369),
            ("wide", 24, 62, 328, 372),
            ("face_upper", 29, 55, 332, 365),
            ("face_mid", 29, 56, 338, 370),
        ):
            crop = frame[
                int(y1 * height / 719):int(y2 * height / 719),
                int(x1 * width / 1280):int(x2 * width / 1280),
            ]
            for angle in (0, 90, 180, 270):
                view = np.rot90(crop, angle // 90).copy()
                rank, confidence = self.bank.classify_rank(view)
                crops.append({
                    "crop": name, "angle": angle,
                    "rank": rank, "confidence": round(float(confidence), 3),
                })
        crops.sort(key=lambda item: item["confidence"], reverse=True)
        print("TRUMP_RANK_CALIBRATION", crops[:12])
        self.assertTrue(crops)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "screenshots").is_dir(), "screenshot fixtures removed from repository")
    def test_detects_rank_and_suit_of_sideways_trump_on_screen_3(self):
        image_path = Path(__file__).resolve().parents[1] / "screenshots" / "3.jpg"
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)
        detector = ScreenCardDetector(CardRecognizer(self.bank), VisionConfig())
        trump, debug = detector._detect_trump_suit(frame)
        print("SCREEN_3_TRUMP_CARD", trump)
        self.assertTrue(trump["detected"], msg=f"trump={trump}")
        self.assertEqual(trump["suit"], "D", msg=f"trump={trump}")
        self.assertEqual(trump["rank"], "9", msg=f"trump={trump}")
        self.assertGreaterEqual(trump["rank_confidence"], 0.66)
        self.assertIn("trump_rank_crop", debug)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "screenshots").is_dir(), "screenshot fixtures removed from repository")
    def test_detects_trump_suit_from_exposed_card_next_to_deck(self):
        image_path = Path(__file__).resolve().parents[1] / "screenshots" / "photo_2026-12-26_19-49-24.jpg"
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)
        detector = ScreenCardDetector(CardRecognizer(self.bank), VisionConfig())
        trump, debug = detector._detect_trump_suit(frame)
        print("DETECTED_TRUMP_REFERENCE", trump)
        self.assertTrue(trump["detected"], msg=f"trump={trump}")
        self.assertEqual(trump["suit"], "C", msg=f"trump={trump}")
        self.assertGreaterEqual(trump["confidence"], 0.58)
        self.assertIn("trump_suit_crop", debug)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "screenshots").is_dir(), "screenshot fixtures removed from repository")
    def test_does_not_guess_trump_from_a_played_card_when_deck_is_not_visible(self):
        image_path = Path(__file__).resolve().parents[1] / "screenshots" / "2.jpg"
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)
        detector = ScreenCardDetector(CardRecognizer(self.bank), VisionConfig())
        trump, _debug = detector._detect_trump_suit(frame)
        print("SCREEN_2_TRUMP_STATUS", trump)
        self.assertFalse(trump["detected"], msg=f"must not infer trump from a played card: {trump}")
        self.assertIsNone(trump["suit"])

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "screenshots").is_dir(), "screenshot fixtures removed from repository")
    def test_uploaded_photo_reports_candidate_trump_suit_crops(self):
        image_path = Path(__file__).resolve().parents[1] / "screenshots" / "photo_2026-12-26_19-49-24.jpg"
        self.assertTrue(image_path.is_file(), "trump reference screenshot is missing")
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)
        height, width = frame.shape[:2]

        crop_specs = [
            ("narrow", 32, 56, 362, 393),
            ("narrow_low", 32, 56, 368, 398),
            ("wider", 28, 62, 354, 398),
            ("suit_only", 34, 54, 368, 391),
        ]
        results = []
        for name, x1, x2, y1, y2 in crop_specs:
            crop = frame[
                int(y1 * height / 720):int(y2 * height / 720),
                int(x1 * width / 1280):int(x2 * width / 1280),
            ]
            for angle in (0, 90, 180, 270):
                view = np.rot90(crop, angle // 90).copy()
                suit, confidence = self.bank.classify_suit(view)
                results.append({
                    "crop": name,
                    "angle": angle,
                    "suit": suit,
                    "confidence": round(confidence, 3),
                })
        results.sort(key=lambda item: item["confidence"], reverse=True)
        print("TRUMP_CROP_CALIBRATION", results[:12])
        self.assertTrue(results)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "screenshots").is_dir(), "screenshot fixtures removed from repository")
    def test_uploaded_screen_2_reports_phantom_candidates_and_trump_region(self):
        image_path = Path(__file__).resolve().parents[1] / "screenshots" / "2.jpg"
        self.assertTrue(image_path.is_file(), "screen/2.jpg fixture is missing")
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)

        detector = ScreenCardDetector(
            CardRecognizer(self.bank),
            VisionConfig(
                processing_width=1100,
                min_card_area=1800,
                max_candidates=32,
                min_confidence=0.60,
            ),
        )
        with ThreadPoolExecutor(max_workers=4) as executor:
            detections, diagnostics, masks = detector.analyze(frame, executor=executor)

        fan = diagnostics.get("fan_index", {})
        print(
            "USER_SCREEN_2_RESULT",
            {
                "shape": list(frame.shape),
                "trump": diagnostics.get("trump", {}),
                "detections": [
                    {
                        "card": f"{item.rank}{item.suit}",
                        "confidence": round(item.confidence, 3),
                        "bbox": item.bbox,
                        "anchor": item.anchor,
                    }
                    for item in detections
                ],
                "full_card_recognition": diagnostics.get("recognized", []),
                "fan_components": fan.get("components_debug", []),
                "fan_candidates": fan.get("candidates", []),
                "fan_hypotheses": fan.get("hypotheses", []),
                "masks": list(masks),
                "green_bounds": diagnostics.get("green_table_bounds_full_px"),
                "timings_ms": diagnostics.get("timings_ms", {}),
            },
        )
        self.assertIn("fan_components", masks)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "screenshots").is_dir(), "screenshot fixtures removed from repository")
    def test_uploaded_screen_3_reports_large_hand_fan(self):
        image_path = Path(__file__).resolve().parents[1] / "screenshots" / "3.jpg"
        self.assertTrue(image_path.is_file(), "screen/3.jpg fixture is missing")
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)
        detector = ScreenCardDetector(
            CardRecognizer(self.bank),
            VisionConfig(
                processing_width=1100,
                min_card_area=1800,
                max_candidates=48,
                min_confidence=0.60,
            ),
        )
        with ThreadPoolExecutor(max_workers=6) as executor:
            detections, diagnostics, masks = detector.analyze(frame, executor=executor)
        fan = diagnostics.get("fan_index", {})
        print(
            "USER_SCREEN_3_RESULT",
            {
                "shape": list(frame.shape),
                "detections": [
                    {
                        "card": f"{item.rank}{item.suit}",
                        "confidence": round(float(item.confidence), 3),
                        "bbox": list(item.bbox),
                        "anchor": item.anchor,
                        "quad": [list(point) for point in item.quad],
                    }
                    for item in detections
                ],
                "recognized": diagnostics.get("recognized", []),
                "fan": {
                    key: fan.get(key)
                    for key in (
                        "components", "rank_role_components", "suit_role_components",
                        "geometric_hypotheses", "deskewed_pairs", "selected_pairs",
                        "accepted", "rejected", "candidates", "hypotheses",
                        "components_debug", "search_region",
                    )
                },
                "timings_ms": diagnostics.get("timings_ms", {}),
            },
        )
        self.assertIn("fan_components", masks)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "screenshots").is_dir(), "screenshot fixtures removed from repository")
    def test_uploaded_1111_game_screenshot_reports_hand_geometry(self):
        image_path = Path(__file__).resolve().parents[1] / "screenshots" / "1111jpg.jpg"
        self.assertTrue(image_path.is_file(), "uploaded screenshot fixture is missing")
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)

        detector = ScreenCardDetector(
            CardRecognizer(self.bank),
            VisionConfig(
                processing_width=1100,
                min_card_area=1800,
                max_candidates=32,
                min_confidence=0.60,
            ),
        )
        with ThreadPoolExecutor(max_workers=4) as executor:
            detections, diagnostics, masks = detector.analyze(frame, executor=executor)

        fan = diagnostics.get("fan_index", {})
        print(
            "USER_1111_SCREEN_RESULT",
            {
                "detections": [
                    {
                        "card": f"{item.rank}{item.suit}",
                        "confidence": round(item.confidence, 3),
                        "bbox": item.bbox,
                        "anchor": item.anchor,
                    }
                    for item in detections
                ],
                "full_card_recognition": diagnostics.get("recognized", []),
                "fan": {
                    key: fan.get(key)
                    for key in (
                        "components", "geometric_hypotheses", "selected_pairs",
                        "accepted", "duplicates_suppressed", "search_region",
                    )
                },
                "fan_candidates": [
                    {
                        key: item.get(key)
                        for key in (
                            "rank", "suit", "confidence", "bbox", "index_bbox",
                            "angle_degrees", "deskew_angle_degrees", "pair_score",
                        )
                    }
                    for item in fan.get("candidates", [])
                ],
                "fan_hypotheses": [
                    {
                        key: item.get(key)
                        for key in (
                            "rank_component_id", "suit_component_id", "rank",
                            "rank_confidence", "suit", "suit_confidence",
                            "distance", "horizontal_gap", "deskew_angle_degrees",
                            "eligible",
                        )
                    }
                    for item in fan.get("hypotheses", [])[:20]
                ],
                "timings_ms": diagnostics.get("timings_ms", {}),
            },
        )
        self.assertGreaterEqual(
            len(detections), 4,
            "the uploaded real-game screenshot should yield multiple card detections",
        )
        for candidate in fan.get("candidates", []):
            x1, y1, x2, y2 = candidate["bbox"]
            self.assertGreaterEqual(x1, 0)
            self.assertGreaterEqual(y1, 0)
            self.assertLessEqual(x2, frame.shape[1] - 1)
            self.assertLessEqual(y2, frame.shape[0] - 1)
        self.assertIn("fan_components", masks)

    def test_hog_template_bank_has_rank_and_suit_templates(self):
        stats = self.bank.diagnostics()
        self.assertGreater(stats["rank_templates"], 0)
        self.assertGreater(stats["suit_templates"], 0)

    def test_recognize_glyph_from_installed_font(self):
        fonts = GlyphTemplateBank.discover_fonts(limit=1)
        self.assertTrue(fonts)
        font = ImageFont.truetype(str(fonts[0]), 44)
        image = Image.new("L", (100, 100), 255)
        draw = ImageDraw.Draw(image)
        box = draw.textbbox((0, 0), "A", font=font)
        draw.text(((100 - (box[2] - box[0])) // 2 - box[0], (100 - (box[3] - box[1])) // 2 - box[1]), "A", font=font, fill=0)
        label, confidence = self.bank.classify_rank(np.asarray(image))
        self.assertEqual(label, "A")
        self.assertGreater(confidence, 0.1)

    def test_warp_card_returns_canonical_size(self):
        frame = np.zeros((500, 500, 3), dtype=np.uint8)
        quad = np.array([[180, 90], [320, 130], [285, 390], [145, 350]], dtype=np.float32)
        warped = warp_card(frame, quad)
        self.assertIsNotNone(warped)
        self.assertEqual(warped.shape[:2], (280, 200))

    def _make_card_frame(self, rank="10", suit="♥", angle=-17):
        fonts = GlyphTemplateBank.discover_fonts(limit=40)
        font_path = next((p for p in fonts if p.name.lower() in {"dejavusans.ttf", "arial.ttf", "liberationsans-regular.ttf"}), fonts[0])
        card = Image.new("RGB", (210, 300), (250, 250, 250))
        draw = ImageDraw.Draw(card)
        rank_font = ImageFont.truetype(str(font_path), 40)
        suit_font = ImageFont.truetype(str(font_path), 42)
        color = (205, 15, 15) if suit in "♥♦" else (15, 15, 15)
        draw.rectangle((2, 2, 207, 297), outline=(10, 10, 10), width=4)
        draw.text((12, 8), rank, font=rank_font, fill=color)
        draw.text((12, 53), suit, font=suit_font, fill=color)
        rotated = card.rotate(
            angle, expand=True, resample=Image.Resampling.BICUBIC, fillcolor=(30, 95, 55)
        )
        rotated_bgr = cv2.cvtColor(np.asarray(rotated), cv2.COLOR_RGB2BGR)
        frame = np.zeros((700, 900, 3), dtype=np.uint8)
        frame[:] = (30, 95, 55)
        h, w = rotated_bgr.shape[:2]
        x, y = 320, 150
        frame[y:y + h, x:x + w] = rotated_bgr
        return frame

    def test_detects_rotated_card_rectangle_candidate(self):
        frame = self._make_card_frame()
        detector = ScreenCardDetector.__new__(ScreenCardDetector)
        detector.config = VisionConfig(processing_width=900, min_card_area=1800, max_candidates=30)
        quads = detector._find_quads(frame)
        self.assertGreaterEqual(len(quads), 1)

    def test_analyze_returns_per_mask_diagnostics_and_debug_images(self):
        frame = self._make_card_frame()
        detector = ScreenCardDetector(
            CardRecognizer(self.bank),
            VisionConfig(processing_width=900, min_card_area=1800, max_candidates=30),
        )
        detections, diagnostics, masks = detector.analyze(frame)
        self.assertEqual(len(detections), 1)
        expected_masks = {"otsu", "threshold_150", "threshold_185", "threshold_215", "edges"}
        self.assertTrue(expected_masks.issubset(set(masks) - {"working_frame"}))
        self.assertIn("fan_paper", masks)
        self.assertIn("fan_components", masks)
        self.assertEqual(set(diagnostics["masks"]), expected_masks)
        self.assertEqual(masks["working_frame"].shape[:2], tuple(diagnostics["working_shape"]))
        self.assertGreaterEqual(diagnostics["candidates_before_dedup"], 1)
        self.assertGreaterEqual(diagnostics["candidates_after_dedup"], 1)
        self.assertEqual(diagnostics["detections"], 1)
        selected = [item for item in diagnostics["candidates"] if item["status"] == "selected_for_recognition"]
        self.assertTrue(selected)
        self.assertEqual(selected[0]["recognition_status"], "recognized")

    def test_durak_click_central_rank_distinguishes_ten_from_queen(self):
        fonts = self.bank.discover_fonts(limit=90)
        preferred_names = {
            "dejavusans.ttf", "liberationsans-regular.ttf", "arial.ttf",
        }
        selected_fonts = [
            path for path in fonts
            if path.name.lower() in preferred_names
        ][:3]
        if not selected_fonts:
            selected_fonts = fonts[:1]
        self.assertTrue(selected_fonts)

        recognizer = CardRecognizer(self.bank)
        for font_path in selected_fonts:
            rank_font = ImageFont.truetype(str(font_path), 72)
            suit_font = ImageFont.truetype(str(font_path), 82)
            for rank in ("10", "Q", "9", "J"):
                with self.subTest(font=font_path.name, rank=rank):
                    card = Image.new("RGB", (200, 280), (250, 250, 250))
                    draw = ImageDraw.Draw(card)
                    rank_box = draw.textbbox((0, 0), rank, font=rank_font)
                    rank_width = rank_box[2] - rank_box[0]
                    rank_x = (200 - rank_width) // 2 - rank_box[0]
                    draw.text((rank_x, 34), rank, font=rank_font, fill=(190, 15, 15))
                    suit_box = draw.textbbox((0, 0), "♥", font=suit_font)
                    suit_width = suit_box[2] - suit_box[0]
                    suit_x = (200 - suit_width) // 2 - suit_box[0]
                    draw.text((suit_x, 145), "♥", font=suit_font, fill=(190, 15, 15))
                    bgr = cv2.cvtColor(np.asarray(card), cv2.COLOR_RGB2BGR)

                    result = recognizer.recognize(bgr, profile="durak_click")
                    self.assertEqual(result.rank, rank, msg=str(result))
                    self.assertEqual(result.suit, "H", msg=str(result))
                    self.assertGreaterEqual(result.rank_confidence, 0.55)

    def test_recognizes_all_52_synthetic_card_indices(self):
        fonts = self.bank.discover_fonts(limit=90)
        font_path = next((p for p in fonts if p.name == "DejaVuSans.ttf"), fonts[0])
        rank_font = ImageFont.truetype(str(font_path), 38)
        suit_font = ImageFont.truetype(str(font_path), 40)
        recognizer = CardRecognizer(self.bank)
        for rank in RANK_CLASSES:
            for suit, glyph in SUIT_GLYPHS.items():
                with self.subTest(rank=rank, suit=suit):
                    image = Image.new("RGB", (200, 280), (250, 250, 250))
                    draw = ImageDraw.Draw(image)
                    color = (205, 15, 15) if suit in {"H", "D"} else (15, 15, 15)
                    draw.text((8, 5), rank, font=rank_font, fill=color)
                    draw.text((8, 45), glyph, font=suit_font, fill=color)
                    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
                    result = recognizer.recognize(bgr)
                    self.assertEqual(result.rank, rank)
                    self.assertEqual(result.suit, suit)
                    self.assertGreaterEqual(result.confidence, 0.60)

    def test_classify_both_matches_independent_rank_and_suit_calls(self):
        fonts = self.bank.discover_fonts(limit=1)
        self.assertTrue(fonts)
        font = ImageFont.truetype(str(fonts[0]), 44)
        image = Image.new("RGB", (110, 110), (255, 255, 255))
        draw = ImageDraw.Draw(image)
        draw.text((12, 4), "A", font=font, fill=(205, 15, 15))
        crop = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

        feature = self.bank._feature(crop)
        expected_rank = GlyphTemplateBank._best_match(feature, self.bank.rank_matrix)
        expected_suit = GlyphTemplateBank._best_match(
            feature, self.bank.suit_matrix, allowed={"H", "D"}
        )
        combined_rank, combined_suit = self.bank.classify_both(
            crop, allowed_suits={"H", "D"}
        )
        self.assertEqual(combined_rank[0], expected_rank[0])
        self.assertAlmostEqual(combined_rank[1], expected_rank[1], places=5)
        self.assertEqual(combined_suit[0], expected_suit[0])
        self.assertAlmostEqual(combined_suit[1], expected_suit[1], places=5)
        scalar_rank = self.bank.classify_rank(crop)
        scalar_suit = self.bank.classify_suit(crop, allowed={"H", "D"})
        self.assertEqual(scalar_rank[0], expected_rank[0])
        self.assertAlmostEqual(scalar_rank[1], expected_rank[1], places=5)
        self.assertEqual(scalar_suit[0], expected_suit[0])
        self.assertAlmostEqual(scalar_suit[1], expected_suit[1], places=5)

    def test_batched_feature_classification_matches_scalar_reference(self):
        fonts = self.bank.discover_fonts(limit=1)
        self.assertTrue(fonts)
        font = ImageFont.truetype(str(fonts[0]), 44)
        image = Image.new("RGB", (110, 110), (255, 255, 255))
        draw = ImageDraw.Draw(image)
        draw.text((12, 4), "A", font=font, fill=(205, 15, 15))
        crop = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

        features = self.bank.extract_features([crop, crop, crop])
        actual = self.bank.classify_features(
            features,
            ["rank", "suit", "both"],
            [None, {"H", "D"}, {"H", "D"}],
        )
        expected_rank = GlyphTemplateBank._best_match(
            features[0], self.bank.rank_matrix
        )
        expected_suit = GlyphTemplateBank._best_match(
            features[0], self.bank.suit_matrix, allowed={"H", "D"}
        )
        self.assertEqual(actual[0][0][0], expected_rank[0])
        self.assertAlmostEqual(actual[0][0][1], expected_rank[1], places=5)
        self.assertEqual(actual[0][1], ("?", 0.0))
        self.assertEqual(actual[1][0], ("?", 0.0))
        self.assertEqual(actual[1][1][0], expected_suit[0])
        self.assertAlmostEqual(actual[1][1][1], expected_suit[1], places=5)
        self.assertEqual(actual[2][0][0], expected_rank[0])
        self.assertAlmostEqual(actual[2][0][1], expected_rank[1], places=5)
        self.assertEqual(actual[2][1][0], expected_suit[0])
        self.assertAlmostEqual(actual[2][1][1], expected_suit[1], places=5)

    def test_parallel_analysis_matches_serial_analysis(self):
        frame = self._make_card_frame(rank="10", suit="♥", angle=-17)
        detector = ScreenCardDetector(
            CardRecognizer(self.bank),
            VisionConfig(processing_width=900, min_card_area=1800, max_candidates=30),
        )
        serial, serial_diag, _ = detector.analyze(frame)
        with ThreadPoolExecutor(max_workers=4) as pool:
            parallel, parallel_diag, _ = detector.analyze(frame, executor=pool)

        self.assertEqual(
            [(item.rank, item.suit, item.bbox) for item in parallel],
            [(item.rank, item.suit, item.bbox) for item in serial],
        )
        self.assertEqual(
            parallel_diag["candidates_before_dedup"],
            serial_diag["candidates_before_dedup"],
        )
        self.assertEqual(parallel_diag["detections"], serial_diag["detections"])

    def test_overlapping_reconstructed_fan_quads_do_not_suppress_neighbours(self):
        frame = np.zeros((220, 240, 3), dtype=np.uint8)
        first_quad = ((10, 10), (180, 10), (180, 200), (10, 200))
        second_quad = ((60, 10), (230, 10), (230, 200), (60, 200))
        first = CardDetection(
            rank="6", suit="D", confidence=0.86,
            rank_confidence=0.88, suit_confidence=0.84,
            quad=first_quad, bbox=(10, 10, 180, 200), anchor=(45.0, 42.0),
        )
        second = CardDetection(
            rank="9", suit="S", confidence=0.82,
            rank_confidence=0.85, suit_confidence=0.79,
            quad=second_quad, bbox=(60, 10, 230, 200), anchor=(190.0, 42.0),
        )
        reports = [
            {
                "rank": item.rank,
                "suit": item.suit,
                "bbox": list(item.bbox),
                "card_quad": [list(point) for point in item.quad],
                "rank_bbox": [0, 0, 10, 20],
                "suit_bbox": [20, 0, 30, 20],
                "confidence": item.confidence,
                "rank_confidence": item.rank_confidence,
                "suit_confidence": item.suit_confidence,
                "angle_degrees": 0.0,
            }
            for item in (first, second)
        ]
        fan_diag = {
            "enabled": True,
            "components": 4,
            "pair_candidates": 2,
            "selected_pairs": 2,
            "accepted": 2,
            "rejected": 0,
            "candidates": reports,
        }

        detector = ScreenCardDetector.__new__(ScreenCardDetector)
        detector.config = VisionConfig()
        detector._detect_fan_indices = (
            lambda _frame, _bounds, _existing, executor=None, search_zone="hand":
            ([first, second], fan_diag, {"fan_components": np.zeros((220, 240), np.uint8)})
            if search_zone == "hand" else ([], {"zone": "table", "accepted": 0}, {})
        )
        now = 1.0
        prepared = PreparedAnalysis(
            frame=frame,
            scale=1.0,
            green_bounds_full=[0, 240],
            min_area=1.0,
            max_area=100000.0,
            masks=[],
            diagnostics={
                "frame_shape": [220, 240, 3],
                "working_shape": [220, 240],
                "masks": {},
                "candidates": [],
                "recognized": [],
                "timings_ms": {},
            },
            debug_masks={},
            analysis_started=now,
            preprocess_finished=now,
        )
        candidate_frame = CandidateAnalysis(
            prepared=prepared, selected=[], contours_finished=now
        )
        found, diagnostics, _masks = detector.recognize_candidates(candidate_frame)

        self.assertEqual({(item.rank, item.suit) for item in found}, {("6", "D"), ("9", "S")})
        self.assertEqual(diagnostics["fan_index"]["added_to_overlay"], 2)
        self.assertEqual(diagnostics["fan_index"]["duplicates_suppressed"], 0)

    def test_detects_six_overlapped_tilted_cards_from_visible_fan_indices(self):
        """The fan path must work when most of each card outline is covered."""
        fonts = GlyphTemplateBank.discover_fonts(limit=90)
        font_path = next((p for p in fonts if p.name == "DejaVuSans.ttf"), fonts[0])
        font = ImageFont.truetype(str(font_path), 36)
        canvas = Image.new("RGB", (1200, 900), (30, 95, 55))
        cards = [
            ("6", "♥", -18), ("A", "♥", -12), ("6", "♦", -6),
            ("J", "♦", 3), ("A", "♦", 10), ("8", "♣", 17),
        ]
        for index, (rank, suit, angle) in enumerate(cards):
            ink = (205, 15, 15) if suit in "♥♦" else (15, 15, 15)
            card = Image.new("RGB", (112, 86), (250, 250, 250))
            draw = ImageDraw.Draw(card)
            draw.rectangle((1, 1, 110, 84), outline=(10, 10, 10), width=2)
            draw.text((6, 3), rank, font=font, fill=ink)
            draw.text((59, 3), suit, font=font, fill=ink)
            rotated = card.rotate(
                angle, resample=Image.Resampling.BICUBIC,
                expand=True, fillcolor=(30, 95, 55),
            )
            canvas.paste(rotated, (90 + index * 100, 590 + index * 2))

        frame = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
        detector = ScreenCardDetector(
            CardRecognizer(self.bank),
            VisionConfig(processing_width=1100, min_card_area=1800, max_candidates=32),
        )
        found, fan_diag, masks = detector._detect_fan_indices(frame, [0, 1200], [])
        self.assertEqual(
            {(item.rank, item.suit) for item in found},
            {
                ("6", "H"), ("A", "H"), ("6", "D"),
                ("J", "D"), ("A", "D"), ("8", "C"),
            },
            msg=f"found={[(item.rank, item.suit, round(item.confidence, 3)) for item in found]}; diag={fan_diag}",
        )
        self.assertEqual(len(found), 6)
        self.assertEqual(fan_diag["accepted"], 6)
        self.assertGreaterEqual(fan_diag["rank_role_components"], 6)
        self.assertGreaterEqual(fan_diag["suit_role_components"], 6)
        self.assertIn("fan_components", masks)
        self.assertTrue(all(item.confidence >= 0.60 for item in found))

    def test_detects_partially_hidden_cards_in_a_steep_fan(self):
        """Deskew from each rank/suit baseline must handle a real overlapping fan."""
        fonts = GlyphTemplateBank.discover_fonts(limit=90)
        font_path = next((p for p in fonts if p.name == "DejaVuSans.ttf"), fonts[0])
        font = ImageFont.truetype(str(font_path), 36)
        canvas = Image.new("RGB", (1100, 900), (30, 95, 55))
        cards = [
            ("6", "♥", -34), ("A", "♥", -26), ("6", "♦", -16),
            ("J", "♦", 8), ("A", "♦", 22), ("8", "♣", 34),
        ]

        # Only the exposed index strip is visible. Neighbouring cards overlap
        # almost half of the previous card, as in a hand of cards on screen.
        for index, (rank, suit, angle) in enumerate(cards):
            ink = (205, 15, 15) if suit in "♥♦" else (15, 15, 15)
            card = Image.new("RGB", (112, 86), (250, 250, 250))
            draw = ImageDraw.Draw(card)
            draw.rectangle((1, 1, 110, 84), outline=(10, 10, 10), width=2)
            draw.text((6, 3), rank, font=font, fill=ink)
            draw.text((40, 3), suit, font=font, fill=ink)
            exposed_strip = card.crop((0, 0, 112, 66))
            rotated = exposed_strip.rotate(
                angle, resample=Image.Resampling.BICUBIC,
                expand=True, fillcolor=(30, 95, 55),
            )
            canvas.paste(rotated, (45 + index * 82, 565 + index * 3))

        frame = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
        detector = ScreenCardDetector(
            CardRecognizer(self.bank),
            VisionConfig(processing_width=1100, min_card_area=1800, max_candidates=32),
        )
        found, fan_diag, masks = detector._detect_fan_indices(frame, [0, 1100], [])
        expected = {
            ("6", "H"), ("A", "H"), ("6", "D"),
            ("J", "D"), ("A", "D"), ("8", "C"),
        }
        self.assertEqual(
            {(item.rank, item.suit) for item in found},
            expected,
            msg=f"found={[(item.rank, item.suit, round(item.confidence, 3)) for item in found]}; diag={fan_diag}",
        )
        self.assertEqual(len(found), 6)
        self.assertEqual(fan_diag["accepted"], 6)
        self.assertGreaterEqual(fan_diag["deskewed_pairs"], 6)
        self.assertIn("fan_components", masks)

    def test_large_text_is_not_labeled_as_a_card(self):
        frame = np.zeros((800, 1200, 3), dtype=np.uint8)
        frame[:] = (30, 95, 55)
        cv2.putText(frame, "10", (300, 300), cv2.FONT_HERSHEY_DUPLEX, 4, (255, 255, 255), 4, cv2.LINE_AA)
        detector = ScreenCardDetector(
            CardRecognizer(self.bank),
            VisionConfig(processing_width=1100, min_card_area=1800, max_candidates=32, min_confidence=0.60),
        )
        self.assertEqual(detector.detect(frame), [])

    def test_recognizes_top_right_suit_layout_for_all_52_cards(self):
        """Some game clients put the suit at the top-right, separate from the rank."""
        fonts = self.bank.discover_fonts(limit=90)
        font_path = next((p for p in fonts if p.name == "DejaVuSans.ttf"), fonts[0])
        rank_font = ImageFont.truetype(str(font_path), 38)
        suit_font = ImageFont.truetype(str(font_path), 40)
        recognizer = CardRecognizer(self.bank)
        for rank in RANK_CLASSES:
            for suit, glyph in SUIT_GLYPHS.items():
                with self.subTest(rank=rank, suit=suit):
                    image = Image.new("RGB", (200, 280), (250, 250, 250))
                    draw = ImageDraw.Draw(image)
                    color = (205, 15, 15) if suit in {"H", "D"} else (15, 15, 15)
                    draw.text((8, 5), rank, font=rank_font, fill=color)
                    draw.text((130, 5), glyph, font=suit_font, fill=color)
                    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
                    result = recognizer.recognize(bgr)
                    self.assertEqual(result.rank, rank)
                    self.assertEqual(result.suit, suit)
                    self.assertGreaterEqual(result.confidence, 0.60)

    def test_green_table_bounds_exclude_non_game_sidebar(self):
        frame = np.zeros((300, 600, 3), dtype=np.uint8)
        frame[:] = (30, 95, 55)
        frame[:, 450:] = (35, 35, 35)
        bounds = ScreenCardDetector._green_table_bounds(frame)
        self.assertIsNotNone(bounds)
        self.assertEqual(bounds[0], 0)
        self.assertGreaterEqual(bounds[1], 440)
        self.assertLessEqual(bounds[1], 460)

    def test_russian_rank_glyph_aliases(self):
        fonts = self.bank.discover_fonts(limit=90)
        font_path = next((p for p in fonts if p.name == "DejaVuSans.ttf"), fonts[0])
        rank_font = ImageFont.truetype(str(font_path), 40)
        suit_font = ImageFont.truetype(str(font_path), 42)
        aliases = {"Т": "A", "В": "J", "Д": "Q", "К": "K"}
        recognizer = CardRecognizer(self.bank)
        for glyph, expected in aliases.items():
            with self.subTest(glyph=glyph):
                image = Image.new("RGB", (200, 280), (250, 250, 250))
                draw = ImageDraw.Draw(image)
                draw.text((8, 5), glyph, font=rank_font, fill=(15, 15, 15))
                draw.text((8, 45), "♠", font=suit_font, fill=(15, 15, 15))
                result = recognizer.recognize(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
                self.assertEqual(result.rank, expected)
                self.assertEqual(result.suit, "S")

    def test_full_pipeline_recognizes_tilted_card_at_multiple_angles(self):
        recognizer = CardRecognizer(self.bank)
        config = VisionConfig(
            processing_width=900, min_card_area=1800, max_candidates=30, min_confidence=0.60
        )
        detector = ScreenCardDetector(recognizer, config)
        for angle in (-50, -40, -17, 0, 23, 42, 55, 80, 120, 180):
            with self.subTest(angle=angle):
                frame = self._make_card_frame(rank="10", suit="♥", angle=angle)
                detections = detector.detect(frame)
                self.assertEqual(len(detections), 1)
                self.assertEqual(detections[0].rank, "10")
                self.assertEqual(detections[0].suit, "H")


    def test_detects_overlapped_central_table_cards_from_exposed_indices(self):
        fonts = self.bank.discover_fonts(limit=90)
        font_path = next((p for p in fonts if p.name == "DejaVuSans.ttf"), fonts[0])
        font = ImageFont.truetype(str(font_path), 36)
        canvas = Image.new("RGB", (1200, 900), (30, 95, 55))
        cards = [
            ("6", "♥", -14), ("A", "♥", -8), ("6", "♦", -3),
            ("J", "♦", 3), ("A", "♦", 8), ("8", "♣", 14),
        ]
        for index, (rank, suit, angle) in enumerate(cards):
            ink = (205, 15, 15) if suit in "♥♦" else (15, 15, 15)
            card = Image.new("RGB", (112, 86), (250, 250, 250))
            draw = ImageDraw.Draw(card)
            draw.rectangle((1, 1, 110, 84), outline=(10, 10, 10), width=2)
            draw.text((6, 3), rank, font=font, fill=ink)
            draw.text((40, 3), suit, font=font, fill=ink)
            exposed_strip = card.crop((0, 0, 112, 66))
            rotated = exposed_strip.rotate(
                angle, resample=Image.Resampling.BICUBIC,
                expand=True, fillcolor=(30, 95, 55),
            )
            canvas.paste(rotated, (190 + index * 82, 360 + index * 2))

        frame = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
        detector = ScreenCardDetector(
            CardRecognizer(self.bank),
            VisionConfig(processing_width=1100, min_card_area=1800, max_candidates=32),
        )
        found, diagnostics, _masks = detector._detect_fan_indices(
            frame, [0, 1200], [], search_zone="table"
        )
        expected = {
            ("6", "H"), ("A", "H"), ("6", "D"),
            ("J", "D"), ("A", "D"), ("8", "C"),
        }
        self.assertEqual(
            {(item.rank, item.suit) for item in found},
            expected,
            msg=f"found={[(item.rank, item.suit) for item in found]}; diag={diagnostics}",
        )
        self.assertEqual(len(found), 6)
        self.assertTrue(all(item.zone == "table" for item in found))
        self.assertEqual(diagnostics["zone"], "table")


    def test_suit_classifier_keeps_colour_family_and_rejects_blank_crops(self):
        font_path = next(
            (path for path in self.bank.discover_fonts(limit=90) if path.name == "DejaVuSans.ttf"),
            None,
        )
        self.assertIsNotNone(font_path)
        font = ImageFont.truetype(str(font_path), 52)
        recognizer = CardRecognizer(self.bank)
        expected_families = {"S": {"S", "C"}, "C": {"S", "C"}, "H": {"H", "D"}, "D": {"H", "D"}}
        for suit, glyph in SUIT_GLYPHS.items():
            with self.subTest(suit=suit):
                colour = (205, 15, 15) if suit in {"H", "D"} else (15, 15, 15)
                image = Image.new("RGB", (96, 96), (250, 250, 250))
                ImageDraw.Draw(image).text((12, 12), glyph, font=font, fill=colour)
                bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
                found, confidence, _ratio = recognizer._classify_suit_crop(bgr)
                self.assertIn(found, expected_families[suit])
                self.assertNotEqual(found, "?")
                self.assertGreater(confidence, 0.0)

        blank = np.full((48, 48, 3), 255, dtype=np.uint8)
        self.assertIsNone(recognizer._color_family(blank))
        self.assertEqual(recognizer._classify_suit_crop(blank)[0], "?")

    def test_detector_hand_and_table_zones_are_editable_and_persisted(self):
        detector = ScreenCardDetector(CardRecognizer(self.bank), VisionConfig())
        default_rects = detector.get_zone_rectangles((1080, 1920, 3))
        self.assertEqual(default_rects["hand"][1], 734)
        self.assertEqual(default_rects["table"][1], 302)

        zones = detector.set_zones(
            hand_zone=(0.10, 0.70, 0.90, 0.96),
            table_zone=(0.15, 0.22, 0.85, 0.62),
        )
        rects = detector.get_zone_rectangles((1080, 1920, 3))
        self.assertEqual(zones["hand"], (0.10, 0.70, 0.90, 0.96))
        self.assertEqual(rects["hand"], (192, 756, 1728, 1037))
        self.assertEqual(rects["table"], (288, 238, 1632, 670))
        self.assertEqual(detector.zone_for_point(400, 900, (1080, 1920, 3)), "hand")
        self.assertEqual(detector.zone_for_point(400, 400, (1080, 1920, 3)), "table")
        self.assertIsNone(detector.zone_for_point(30, 30, (1080, 1920, 3)))

        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.ini"
            zones_path = Path(directory) / "zones.json"
            save_zones(zones_path, zones["hand"], zones["table"])
            loaded = load_config(config_path)
            self.assertTrue(loaded.zones_custom)
            self.assertEqual(loaded.hand_zone, zones["hand"])
            self.assertEqual(loaded.table_zone, zones["table"])


if __name__ == "__main__":
    unittest.main()
