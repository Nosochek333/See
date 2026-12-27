from __future__ import annotations

from pathlib import Path
import unittest
from types import SimpleNamespace

import cv2

from engine.advisor import (
    CardObservation,
    DurakAdvisorController,
    VisionObservation,
    detect_opponent_card_count,
    extract_vision_observation,
    observation_card,
)
from engine.template_bank import GlyphTemplateBank
from engine.evaluator import recommend
from game.cards import Card


class AdvisorMappingTests(unittest.TestCase):
    def test_maps_vision_ranks_and_suits_to_durak_notation(self):
        self.assertEqual(observation_card("A", "S"), Card("т", "п"))
        self.assertEqual(observation_card("Q", "H"), Card("д", "ч"))
        self.assertEqual(observation_card("K", "C"), Card("к", "к"))
        self.assertEqual(observation_card("10", "D"), Card("10", "б"))
        self.assertIsNone(observation_card("?", "C"))
        self.assertIsNone(observation_card("A", "?"))

    def test_extracts_hand_table_and_trump_from_one_worker_result(self):
        class Detection:
            def __init__(self, rank, suit, confidence, bbox, anchor):
                self.rank = rank
                self.suit = suit
                self.confidence = confidence
                self.bbox = bbox
                self.anchor = anchor

        frame = __import__("numpy").zeros((720, 1280, 3), dtype="uint8")
        result = SimpleNamespace(
            frame=frame,
            frame_sequence=15,
            detections=[
                Detection("A", "D", 0.94, (300, 560, 350, 640), (325, 590)),
                Detection("Q", "S", 0.90, (400, 300, 465, 420), None),
            ],
            diagnostics={
                "trump": {
                    "suit": "C", "rank": "K",
                    "confidence": 0.82, "rank_confidence": 0.72,
                }
            },
        )
        observation = extract_vision_observation(result)
        self.assertEqual([item.card for item in observation.hand], [Card("т", "б")])
        self.assertEqual([item.card for item in observation.table], [Card("д", "п")])
        self.assertEqual(observation.trump_suit, "к")
        self.assertEqual(observation.trump_rank, "к")
        self.assertEqual(observation.frame_sequence, 15)


class AdvisorStateTests(unittest.TestCase):
    def setUp(self):
        self.controller = DurakAdvisorController()
        self.hand = [
            CardObservation(Card("6", "б"), 0.91, (300, 550, 350, 630), (325, 590)),
            CardObservation(Card("7", "ч"), 0.91, (360, 550, 410, 630), (385, 590)),
            CardObservation(Card("8", "п"), 0.91, (420, 550, 470, 630), (445, 590)),
            CardObservation(Card("9", "к"), 0.91, (480, 550, 530, 630), (505, 590)),
            CardObservation(Card("10", "б"), 0.91, (540, 550, 590, 630), (565, 590)),
            CardObservation(Card("в", "ч"), 0.91, (600, 550, 650, 630), (625, 590)),
        ]

    def test_initialize_maps_visual_hand_and_trump_into_rules_engine(self):
        self.controller.update_observation(VisionObservation(
            hand=list(self.hand),
            trump_suit="к",
            trump_rank="к",
            opponent_count=5,
            opponent_count_confidence=0.9,
            frame_sequence=1,
        ))
        state = self.controller.initialize(
            trump_rank="к", opponent_count=5, deck_size=36,
            deck_count=12, variant="transfer", attacker="you",
        )
        self.assertEqual(set(state.your_hand), {item.card for item in self.hand})
        self.assertEqual(state.trump_card, Card("к", "к"))
        self.assertEqual(state.opponent_count, 5)
        self.assertEqual(state.deck_count, 12)
        self.assertEqual(state.variant, "transfer")
        self.assertEqual(state.current_player, "you")

    def test_observed_opponent_throw_in_during_my_defense_updates_engine(self):
        first_attack = CardObservation(
            Card("6", "п"), 0.92, (500, 300, 560, 420), None
        )
        self.controller.update_observation(VisionObservation(
            hand=list(self.hand),
            table=[first_attack],
            trump_suit="к",
            trump_rank="к",
            opponent_count=5,
            opponent_count_confidence=0.9,
            frame_sequence=1,
        ))
        state = self.controller.initialize(
            trump_rank="к", opponent_count=5, deck_size=36,
            deck_count=12, variant="throw", attacker="auto",
        )
        self.assertEqual(state.phase, "defend")
        self.assertEqual(state.attacker, "opponent")
        self.assertEqual(state.current_player, "you")

        second_attack = CardObservation(
            Card("6", "ч"), 0.91, (570, 300, 630, 420), None
        )
        self.controller.update_observation(VisionObservation(
            hand=list(self.hand),
            table=[first_attack, second_attack],
            trump_suit="к",
            trump_rank="к",
            opponent_count=4,
            opponent_count_confidence=0.95,
            frame_sequence=2,
        ))
        self.assertEqual(len(state.table), 2)
        self.assertEqual(state.table[1].attack, Card("6", "ч"))
        self.assertEqual(state.opponent_count, 4)
        self.assertIn(Card("6", "ч"), state.opponent_played)

    def test_observed_card_leaving_my_hand_and_appearing_on_table_is_my_attack(self):
        self.controller.update_observation(VisionObservation(
            hand=list(self.hand),
            trump_suit="к",
            trump_rank="к",
            opponent_count=5,
            opponent_count_confidence=0.9,
            frame_sequence=1,
        ))
        state = self.controller.initialize(
            trump_rank="к", opponent_count=5, deck_size=36,
            deck_count=12, variant="throw", attacker="you",
        )
        played = self.hand[0]
        self.controller.update_observation(VisionObservation(
            hand=list(self.hand[1:]),
            table=[CardObservation(played.card, 0.95, (500, 300, 560, 420), None)],
            trump_suit="к",
            trump_rank="к",
            opponent_count=5,
            opponent_count_confidence=0.9,
            frame_sequence=2,
        ))
        self.assertNotIn(played.card, state.your_hand)
        self.assertEqual(state.table[0].attack, played.card)
        self.assertEqual(state.phase, "defend")


    def test_detects_opponent_transfer_when_second_same_rank_table_card_appears(self):
        first_attack = CardObservation(
            Card("7", "п"), 0.95, (500, 300, 560, 420), (530, 320)
        )
        self.controller.update_observation(VisionObservation(
            hand=list(self.hand), table=[first_attack],
            trump_suit="к", trump_rank="к", opponent_count=5,
            opponent_count_confidence=0.95, frame_sequence=1,
        ))
        state = self.controller.initialize(
            trump_rank="к", opponent_count=5, deck_size=36,
            deck_count=12, variant="transfer", attacker="you",
        )
        # The opponent is the defender in this position and transfers with
        # another seven. The new card is visible to the right of the first.
        second = CardObservation(
            Card("7", "б"), 0.95, (570, 300, 630, 420), (600, 320)
        )
        self.controller.update_observation(VisionObservation(
            hand=list(self.hand), table=[first_attack, second],
            trump_suit="к", trump_rank="к", opponent_count=4,
            opponent_count_confidence=0.95, frame_sequence=2,
        ))
        self.assertEqual(len(state.table), 2)
        self.assertEqual(state.attacker, "opponent")
        self.assertEqual(state.defender, "you")
        self.assertEqual(state.phase, "defend")
        self.assertEqual(state.table[1].attack, Card("7", "б"))


    def test_defender_is_offered_cover_transfer_and_pickup_choices(self):
        attack = CardObservation(Card("6", "п"), 0.95, (500, 300, 560, 420), None)
        self.controller.update_observation(VisionObservation(
            hand=list(self.hand), table=[attack],
            trump_suit="к", trump_rank="к", opponent_count=5,
            opponent_count_confidence=0.95, frame_sequence=1,
        ))
        state = self.controller.initialize(
            trump_rank="к", opponent_count=5, deck_size=36,
            deck_count=12, variant="transfer", attacker="opponent",
        )
        actions = {item.action for item in recommend(state)}
        self.assertTrue({"defend", "transfer", "take"}.issubset(actions), actions)

        # Once the open card is covered, Bito becomes an explicit action.
        state.table[0].defense = Card("8", "п")
        state.phase = "after_defense"
        actions = {item.action for item in recommend(state)}
        self.assertIn("pass", actions)

    def test_bito_advances_round_and_ignores_stale_table_frames(self):
        attack = CardObservation(Card("6", "п"), 0.95, (500, 300, 560, 420), None)
        defense = CardObservation(Card("8", "п"), 0.95, (570, 300, 630, 420), None)
        self.controller.update_observation(VisionObservation(
            hand=list(self.hand), table=[attack],
            trump_suit="к", trump_rank="к", opponent_count=5,
            opponent_count_confidence=0.95, frame_sequence=1,
        ))
        state = self.controller.initialize(
            trump_rank="к", opponent_count=5, deck_size=36,
            deck_count=12, variant="throw", attacker="opponent",
        )
        state.table[0].defense = defense.card
        state.phase = "after_defense"
        previous_round = state.round_number
        self.controller.confirm_pass()
        self.assertEqual(state.round_number, previous_round + 1)
        self.assertEqual(state.table, [])
        self.assertEqual(state.phase, "attack")
        self.assertTrue(self.controller._awaiting_table_clear)

        self.controller.update_observation(VisionObservation(
            hand=list(self.hand), table=[attack, defense],
            trump_suit="к", trump_rank="к", opponent_count=5,
            opponent_count_confidence=0.95, frame_sequence=2,
        ))
        self.assertEqual(state.table, [])
        self.assertEqual(state.attacker, "you")
        self.assertTrue(self.controller._awaiting_table_clear)

        self.controller.update_observation(VisionObservation(
            hand=list(self.hand), table=[],
            trump_suit="к", trump_rank="к", opponent_count=5,
            opponent_count_confidence=0.95, frame_sequence=3,
        ))
        self.assertFalse(self.controller._awaiting_table_clear)
        self.assertEqual(state.table, [])


class ScreenshotCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = GlyphTemplateBank()

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "screenshots").is_dir(), "screenshot fixtures removed from repository")
    def test_calibrates_opponent_counter_glyph_components(self):
        image_path = Path(__file__).resolve().parents[1] / "screenshots" / "3.jpg"
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)
        height, width = frame.shape[:2]
        x1, x2 = int(width * 0.38), int(width * 0.45)
        y1, y2 = int(height * 0.25), int(height * 0.33)
        crop = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        white = ((hsv[:, :, 2] >= 165) & (hsv[:, :, 1] <= 150)).astype("uint8") * 255
        count, _labels, stats, _centres = cv2.connectedComponentsWithStats(white, 8)
        candidates = []
        for index in range(1, count):
            x, y, w, h, area = map(int, stats[index])
            if area < 4 or w < 1 or h < 3:
                continue
            glyph = crop[max(0, y - 3):min(crop.shape[0], y + h + 3),
                         max(0, x - 3):min(crop.shape[1], x + w + 3)]
            glyph = cv2.resize(glyph, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
            for angle in (0, 90, 180, 270):
                view = __import__("numpy").rot90(glyph, angle // 90).copy()
                rank, confidence = self.bank.classify_rank(view)
                candidates.append({
                    "bbox": [x + x1, y + y1, x + w + x1, y + h + y1],
                    "area": area, "size": [w, h],
                    "angle": angle, "rank": rank,
                    "confidence": round(float(confidence), 3),
                })
        candidates.sort(key=lambda item: item["confidence"], reverse=True)
        print("SCREEN_3_COUNTER_COMPONENTS", candidates[:30])
        for angle in (0, 90, 180, 270):
            view = __import__("numpy").rot90(crop, angle // 90).copy()
            rank, confidence = self.bank.classify_rank(view)
            print("SCREEN_3_COUNTER_WHOLE", angle, rank, round(float(confidence), 3))

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "screenshots").is_dir(), "screenshot fixtures removed from repository")
    def test_reads_opponent_count_from_uploaded_screen_3(self):
        image_path = Path(__file__).resolve().parents[1] / "screenshots" / "3.jpg"
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)
        count, confidence = detect_opponent_card_count(frame, self.bank)
        print("SCREEN_3_OPPONENT_COUNT", count, round(confidence, 3))
        self.assertEqual(count, 5)



if __name__ == "__main__":
    unittest.main()
