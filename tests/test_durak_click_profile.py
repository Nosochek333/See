from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np

from engine.card_recognizer import CardRecognizer
from engine.config import VisionConfig, load_config
from engine.detector import (
    ScreenCardDetector,
    _classify_partial_trump_suit,
    _rotate_bbox_ccw,
)
from engine.game_ui import detect_game_ui_state
from engine.template_bank import GlyphTemplateBank


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "durak_click"


class DurakClickProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.templates = GlyphTemplateBank()
        cls.recognizer = CardRecognizer(cls.templates)

    def _read(self, name: str):
        path = FIXTURES / name
        self.assertTrue(path.is_file(), f"Missing Durak.click fixture: {path}")
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame, f"Could not load Durak.click fixture: {path}")
        return frame

    def _analyze(self, name: str):
        frame = self._read(name)
        config = VisionConfig(
            processing_width=1200,
            min_card_area=1500,
            max_candidates=48,
            min_confidence=0.55,
            hand_zone=(0.24, 0.78, 0.76, 0.985),
            table_zone=(0.22, 0.25, 0.78, 0.70),
            zones_custom=True,
        )
        detector = ScreenCardDetector(self.recognizer, config)
        detections, diagnostics, _masks = detector.analyze(frame)
        return frame, detections, diagnostics

    def test_central_turn_prompts_and_take_button_are_recognized(self):
        opening = detect_game_ui_state(self._read("new.png"))
        defending = detect_game_ui_state(self._read("screenshot-2026-12-27-22-52-33.png"))
        your_turn = detect_game_ui_state(self._read("screenshot-2026-12-27-22-52-47.png"))

        self.assertEqual(opening["prompt"], "unknown", opening)
        self.assertEqual(defending["prompt"], "defend", defending)
        self.assertTrue(defending["take_available"], defending)
        self.assertEqual(your_turn["prompt"], "your_turn", your_turn)
        self.assertFalse(your_turn["take_available"], your_turn)

    def test_flat_hand_cards_and_central_table_card_are_separated(self):
        opening_frame, opening, opening_diag = self._analyze("new.png")
        defending_frame, defending, defending_diag = self._analyze("screenshot-2026-12-27-22-52-33.png")
        your_turn_frame, your_turn, your_turn_diag = self._analyze("screenshot-2026-12-27-22-52-47.png")

        def hand_cards(items):
            return {f"{item.rank}{item.suit}" for item in items if item.zone == "hand"}

        def table_cards(items):
            return {f"{item.rank}{item.suit}" for item in items if item.zone == "table"}

        self.assertEqual(
            hand_cards(opening),
            {"KH", "10H", "JC", "6D", "AS", "QS"},
            msg=f"opening hand={hand_cards(opening)}; diagnostics={opening_diag}",
        )
        self.assertEqual(
            table_cards(defending),
            {"7C"},
            msg=f"table={table_cards(defending)}; diagnostics={defending_diag}",
        )
        self.assertEqual(
            hand_cards(defending),
            {"KH", "10H", "JC", "6D", "AS", "QS"},
            msg=f"defending hand={hand_cards(defending)}; diagnostics={defending_diag}",
        )
        self.assertEqual(
            hand_cards(your_turn),
            {"KH", "10H", "7D", "6D", "AS", "QS"},
            msg=f"your-turn hand={hand_cards(your_turn)}; diagnostics={your_turn_diag}",
        )
        for diagnostics in (opening_diag, defending_diag, your_turn_diag):
            self.assertTrue(diagnostics["fan_index"]["enabled"])
            self.assertEqual(
                diagnostics["fan_index"].get("skipped_reason"),
                "six_full_hand_cards_recognized",
                diagnostics["fan_index"],
            )
            self.assertEqual(
                diagnostics["fan_index"].get("skipped_reason"),
                "six_full_hand_cards_recognized",
                diagnostics["fan_index"],
            )

    def test_durak_click_exposed_trump_is_read_from_dark_deck(self):
        detector = ScreenCardDetector(
            self.recognizer,
            VisionConfig(
                trump_roi=(0.03, 0.16, 0.08, 0.28),
                trump_roi_legacy_fallback=False,
            ),
        )
        for name in (
            "new.png",
            "screenshot-2026-12-27-22-52-33.png",
            "screenshot-2026-12-27-22-52-47.png",
        ):
            with self.subTest(screenshot=name):
                frame = self._read(name)
                diagnostics, _debug = detector._detect_trump_suit(frame)
                expected_region = [
                    int(round(frame.shape[1] * 0.03)),
                    int(round(frame.shape[0] * 0.16)),
                    int(round(frame.shape[1] * 0.08)),
                    int(round(frame.shape[0] * 0.28)),
                ]
                self.assertEqual(diagnostics["search_region"], expected_region, diagnostics)
                self.assertEqual(
                    diagnostics["search_roi_normalized"],
                    [0.03, 0.16, 0.08, 0.28],
                    diagnostics,
                )
                self.assertFalse(diagnostics["legacy_fallback_enabled"], diagnostics)
                self.assertTrue(diagnostics["detected"], diagnostics)
                self.assertEqual(diagnostics["rank"], "7", diagnostics)
                self.assertEqual(diagnostics["suit"], "H", diagnostics)
                self.assertEqual(diagnostics["rotation_degrees"], 90, diagnostics)
                self.assertGreaterEqual(diagnostics["rank_confidence"], 0.60)
                self.assertGreaterEqual(diagnostics["suit_confidence"], 0.40)

    def test_default_trump_roi_recognizes_real_game_screenshots(self):
        config = load_config(Path(__file__).resolve().parents[1] / "config.ini")
        detector = ScreenCardDetector(self.recognizer, config)
        for name in (
            "new.png",
            "screenshot-2026-12-27-22-52-33.png",
            "screenshot-2026-12-27-22-52-47.png",
        ):
            with self.subTest(screenshot=name):
                diagnostics, _debug = detector._detect_trump_suit(self._read(name))
                self.assertEqual(
                    diagnostics["search_roi_normalized"],
                    [0.03, 0.224, 0.08, 0.392],
                )
                self.assertTrue(diagnostics["detected"], diagnostics)
                self.assertEqual(diagnostics["rank"], "7", diagnostics)
                self.assertEqual(diagnostics["suit"], "H", diagnostics)
                self.assertEqual(diagnostics["rotation_degrees"], 90, diagnostics)

    def test_live_087_trump_roi_recognizes_king_of_spades(self):
        """Regression fixture from the user's real 0.8.7 diagnostics crop."""
        roi_path = FIXTURES / "trump_roi_live_8_7.png"
        self.assertTrue(roi_path.is_file(), f"Missing live trump ROI fixture: {roi_path}")
        roi = cv2.imread(str(roi_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(roi, f"Could not load live trump ROI fixture: {roi_path}")
        self.assertEqual(roi.shape[:2], (181, 96))

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[242:423, 58:154] = roi
        config = load_config(Path(__file__).resolve().parents[1] / "config.ini")
        detector = ScreenCardDetector(self.recognizer, config)
        diagnostics, debug = detector._detect_trump_suit(frame)

        self.assertTrue(diagnostics["detected"], diagnostics)
        self.assertEqual(diagnostics["rank"], "K", diagnostics)
        self.assertEqual(diagnostics["suit"], "S", diagnostics)
        self.assertEqual(diagnostics["rotation_degrees"], 90, diagnostics)
        self.assertEqual(diagnostics["recognition_method"], "partial_shape", diagnostics)
        self.assertEqual(
            diagnostics["face_mask"]["method"], "paper_convex_hull", diagnostics
        )
        self.assertIn("trump_durak_click_face", debug)

    def test_partial_shape_fallback_is_used_when_template_pairing_fails(self):
        from unittest.mock import patch

        config = load_config(Path(__file__).resolve().parents[1] / "config.ini")
        detector = ScreenCardDetector(self.recognizer, config)
        with patch.object(self.templates, "classify_suit", return_value=("?", 0.0)):
            diagnostics, _debug = detector._detect_trump_suit(self._read("new.png"))

        self.assertTrue(diagnostics["detected"], diagnostics)
        self.assertEqual(diagnostics["rank"], "7", diagnostics)
        self.assertEqual(diagnostics["suit"], "H", diagnostics)
        self.assertEqual(diagnostics["recognition_method"], "partial_shape", diagnostics)

    def test_dark_deck_roi_does_not_fall_through_to_legacy_blue_deck_search(self):
        detector = ScreenCardDetector(self.recognizer, VisionConfig())
        expected = {
            "detected": False,
            "status": "durak_click_trump_face_missing",
            "search_region": [58, 242, 154, 423],
        }
        detector._detect_durak_click_exposed_trump = lambda _frame: (expected, {})
        diagnostics, debug = detector._detect_trump_suit(
            np.zeros((1079, 1919, 3), dtype=np.uint8)
        )
        self.assertIs(diagnostics, expected)
        self.assertEqual(debug, {})

    def test_trump_and_turn_search_windows_are_small_and_localized(self):
        frame = self._read("screenshot-2026-12-27-22-52-33.png")
        detector = ScreenCardDetector(self.recognizer, VisionConfig())
        trump, _debug = detector._detect_trump_suit(frame)
        ui = detect_game_ui_state(frame)

        self.assertIsNotNone(trump["search_region"], trump)
        tx1, ty1, tx2, ty2 = trump["search_region"]
        self.assertEqual(tx1, int(round(frame.shape[1] * 0.03)))
        self.assertEqual(ty1, int(round(frame.shape[0] * 0.224)))
        self.assertEqual(tx2, int(round(frame.shape[1] * 0.08)))
        self.assertEqual(ty2, int(round(frame.shape[0] * 0.392)))

        px1, py1, px2, py2 = ui["prompt_region"]
        self.assertLessEqual(px2 - px1, int(frame.shape[1] * 0.07))
        self.assertLessEqual(py2 - py1, int(frame.shape[0] * 0.07))
        self.assertEqual(ui["prompt"], "defend")
        self.assertTrue(ui["take_available"])

    def test_latest_trump_roi_is_shifted_down_and_enlarged(self):
        frame = np.zeros((780, 585, 3), dtype=np.uint8)
        # Simulate the exposed light card face inside the user-calibrated ROI.
        cv2.rectangle(frame, (22, 200), (44, 270), (210, 210, 210), -1)
        detector = ScreenCardDetector(self.recognizer, VisionConfig())
        diagnostics, debug = detector._detect_durak_click_exposed_trump(frame)

        expected = [
            int(round(585 * 0.03)),
            int(round(780 * 0.224)),
            int(round(585 * 0.08)),
            int(round(780 * 0.392)),
        ]
        self.assertEqual(diagnostics["search_region"], expected, diagnostics)
        self.assertEqual(
            debug["trump_durak_click_roi"].shape[:2],
            (expected[3] - expected[1], expected[2] - expected[0]),
        )

    def test_trump_roi_is_loaded_from_config_and_used_by_detector(self):
        with TemporaryDirectory() as temporary:
            config_path = Path(temporary) / "config.ini"
            config_path.write_text(
                "[trump_detection]\n"
                "roi_x1 = 0.10\n"
                "roi_y1 = 0.20\n"
                "roi_x2 = 0.70\n"
                "roi_y2 = 0.80\n"
                "legacy_fallback = false\n",
                encoding="utf-8",
            )
            config = load_config(config_path)

        self.assertEqual(config.trump_roi, (0.10, 0.20, 0.70, 0.80))
        self.assertFalse(config.trump_roi_legacy_fallback)

        frame = np.zeros((780, 585, 3), dtype=np.uint8)
        detector = ScreenCardDetector(self.recognizer, config)
        diagnostics, _debug = detector._detect_durak_click_exposed_trump(frame)
        self.assertEqual(
            diagnostics["search_region"],
            [58, 156, 410, 624],
        )
        self.assertEqual(
            diagnostics["search_roi_normalized"],
            [0.10, 0.20, 0.70, 0.80],
        )
        self.assertFalse(diagnostics["legacy_fallback_enabled"])

    def test_reversed_y_coordinates_are_sorted_for_trump_roi(self):
        with TemporaryDirectory() as temporary:
            config_path = Path(temporary) / "config.ini"
            config_path.write_text(
                "[trump_detection]\n"
                "roi_x1 = 0.03\n"
                "roi_y1 = 0.28\n"
                "roi_x2 = 0.08\n"
                "roi_y2 = 0.16\n"
                "legacy_fallback = false\n",
                encoding="utf-8",
            )
            config = load_config(config_path)
        self.assertEqual(config.trump_roi, (0.03, 0.16, 0.08, 0.28))

    def test_bundled_config_uses_the_lowered_trump_roi(self):
        config_path = Path(__file__).resolve().parents[1] / "config.ini"
        config = load_config(config_path)
        self.assertEqual(config.trump_roi, (0.03, 0.224, 0.08, 0.392))
        self.assertFalse(config.trump_roi_legacy_fallback)

    def test_partial_suit_shapes_match_the_visible_card_patterns(self):
        heart = np.zeros((80, 80), dtype=np.uint8)
        cv2.circle(heart, (24, 23), 20, 255, -1)
        cv2.circle(heart, (56, 23), 20, 255, -1)
        cv2.fillConvexPoly(
            heart, np.asarray([[5, 30], [75, 30], [40, 78]], dtype=np.int32), 255
        )

        # One complete upper petal and only the inward halves of both side petals.
        clubs = np.zeros((80, 80), dtype=np.uint8)
        cv2.circle(clubs, (40, 19), 16, 255, -1)
        cv2.circle(clubs, (21, 39), 16, 255, -1)
        cv2.circle(clubs, (59, 39), 16, 255, -1)
        clubs[:, :16] = 0
        clubs[:, 64:] = 0
        cv2.rectangle(clubs, (36, 42), (44, 75), 255, -1)

        # The visible pip is a complete triangle; its colour selects the suit.
        triangle = np.zeros((80, 80), dtype=np.uint8)
        cv2.fillConvexPoly(
            triangle, np.asarray([[40, 5], [74, 71], [6, 71]], dtype=np.int32), 255
        )

        self.assertEqual(_classify_partial_trump_suit(heart, "red")[0], "H")
        self.assertEqual(_classify_partial_trump_suit(clubs, "black")[0], "C")
        self.assertEqual(_classify_partial_trump_suit(triangle, "red")[0], "D")
        self.assertEqual(_classify_partial_trump_suit(triangle, "black")[0], "S")

        # A cropped triangle is not accepted as a fully visible spade/diamond pip.
        clipped_triangle = triangle[:40, :]
        self.assertIsNone(_classify_partial_trump_suit(clipped_triangle, "red")[0])
        self.assertIsNone(_classify_partial_trump_suit(clipped_triangle, "black")[0])

    def test_rank_bbox_rotation_supports_right_angle_card_orientations(self):
        bbox = (2, 3, 7, 9)
        self.assertEqual(_rotate_bbox_ccw(bbox, (20, 30), 90), (3, 23, 9, 28))
        self.assertEqual(_rotate_bbox_ccw(bbox, (20, 30), 180), (23, 11, 28, 17))
        self.assertEqual(_rotate_bbox_ccw(bbox, (20, 30), 270), (11, 2, 17, 7))

    def test_configured_trump_roi_wins_over_a_legacy_blue_deck_false_positive(self):
        frame = np.full((780, 585, 3), (100, 100, 100), dtype=np.uint8)
        # Pale card surface lies inside the lowered configured ROI (0.03, 0.224)-(0.08, 0.392).
        cv2.rectangle(frame, (20, 200), (44, 270), (210, 210, 210), -1)
        # An unrelated blue object would satisfy the old generic deck search.
        cv2.rectangle(frame, (0, 400), (30, 520), (255, 0, 0), -1)

        detector = ScreenCardDetector(self.recognizer, VisionConfig())
        diagnostics, _debug = detector._detect_trump_suit(frame)

        self.assertFalse(diagnostics["detected"], diagnostics)
        self.assertEqual(diagnostics["status"], "durak_click_trump_glyphs_not_paired")
        self.assertEqual(diagnostics["search_roi_normalized"], [0.03, 0.224, 0.08, 0.392])

    def test_opponent_hand_size_ocr_is_disabled(self):
        from engine.advisor import extract_vision_observation

        class NoOcrAllowed:
            def classify_rank(self, _crop):
                raise AssertionError("Opponent hand OCR must not run.")

        frame = np.zeros((780, 585, 3), dtype=np.uint8)
        result = SimpleNamespace(
            frame=frame, frame_sequence=1, detections=[], diagnostics={},
        )
        observation = extract_vision_observation(result, NoOcrAllowed())
        self.assertIsNone(observation.opponent_count)

    def test_status_prompt_selects_attacker_when_position_is_initialized(self):
        from engine.advisor import (
            CardObservation, DurakAdvisorController, VisionObservation,
            observation_card,
        )

        hand = [
            CardObservation(
                observation_card(rank, suit), 0.95,
                (index * 10, 800, index * 10 + 5, 820),
            )
            for index, (rank, suit) in enumerate(
                [("K", "H"), ("10", "H"), ("J", "C"), ("6", "D"), ("A", "S"), ("Q", "S")]
            )
        ]
        table = [
            CardObservation(observation_card("7", "C"), 0.95, (800, 370, 850, 470))
        ]
        controller = DurakAdvisorController()
        controller.update_observation(VisionObservation(
            hand=hand, table=table, trump_suit="п", trump_rank="3",
            opponent_count=6, opponent_count_confidence=0.95,
            game_prompt="defend", take_available=True, frame_sequence=1,
        ))
        state = controller.initialize(attacker="auto")
        self.assertEqual(state.attacker, "opponent")
        self.assertEqual(state.phase, "defend")


if __name__ == "__main__":
    unittest.main()
