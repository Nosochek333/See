import configparser
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from engine.evaluator import (
    forecast_opponent_move, opponent_can_beat_probability, opponent_holds_any_probability,
    recommend, recommend_attack, recommend_defense, recommend_transfer,
)
from game.cards import Card, build_deck, full_card_name, parse_card, parse_cards
from game.rules import beats, can_transfer
from game.session import apply_command, parse_command, parse_turn_command
from game.state import GameState, TablePair


class CardTests(unittest.TestCase):
    def test_deck_sizes(self):
        self.assertEqual(len(build_deck(24)), 24)
        self.assertEqual(len(build_deck(36)), 36)
        self.assertEqual(len(build_deck(52)), 52)

    def test_short_notation(self):
        self.assertEqual(parse_card("тк", 36), Card("т", "к"))
        self.assertEqual(parse_card("кб", 36), Card("к", "б"))
        self.assertEqual(parse_card("10п", 36), Card("10", "п"))

    def test_full_card_name_uses_words_not_abbreviations(self):
        self.assertEqual(full_card_name(Card("в", "к")), "валет крестей")
        self.assertEqual(full_card_name(Card("10", "ч")), "десятка червей")

    def test_invalid_card_for_small_deck(self):
        with self.assertRaises(ValueError):
            parse_card("6п", 24)

    def test_duplicate_hand(self):
        with self.assertRaises(ValueError):
            parse_cards("9п 9п", 36)


class RuleTests(unittest.TestCase):
    def test_beating_rules(self):
        trump = "ч"
        self.assertTrue(beats(Card("7", "п"), Card("6", "п"), trump, 36))
        self.assertTrue(beats(Card("6", "ч"), Card("т", "п"), trump, 36))
        self.assertFalse(beats(Card("6", "б"), Card("т", "п"), trump, 36))
        self.assertFalse(beats(Card("6", "п"), Card("7", "п"), trump, 36))

    def test_transfer_can_match_any_attack_on_multicard_table(self):
        attacks = [Card("6", "п"), Card("8", "б")]
        self.assertTrue(can_transfer(Card("8", "к"), attacks))
        self.assertFalse(can_transfer(Card("9", "к"), attacks))


class SetupTests(unittest.TestCase):
    def test_enter_selects_transfer_variant_by_default(self):
        from main import ask_variant

        with patch("builtins.input", return_value=""), redirect_stdout(io.StringIO()):
            self.assertEqual(ask_variant("transfer"), "transfer")

    def test_throw_variant_can_still_be_selected_explicitly(self):
        from main import ask_variant

        with patch("builtins.input", return_value="1"), redirect_stdout(io.StringIO()):
            self.assertEqual(ask_variant("transfer"), "throw")

    def test_auto_play_recommendation_is_enabled_in_default_config(self):
        from main import load_config

        config = load_config()
        self.assertTrue(config.getboolean("engine", "auto_play_recommendation", fallback=True))
        self.assertEqual(config.get("game", "default_variant", fallback="transfer"), "transfer")

    def test_setup_does_not_ask_for_opponent_card_count(self):
        from main import setup_game

        config = configparser.ConfigParser()
        config.read_dict({"game": {
            "default_deck": "36",
            "default_variant": "transfer",
            "default_opponent_cards": "6",
        }})
        # Exactly five answers: deck, mode, own hand, trump, first attacker.
        # A sixth prompt would mean the removed opponent-count question returned.
        answers = ["", "", "6п 7п 8п 9п 10п вп", "6ч", ""]
        with patch("builtins.input", side_effect=answers), redirect_stdout(io.StringIO()):
            state = setup_game(config)

        self.assertEqual(state.variant, "transfer")
        self.assertEqual(state.opponent_count, 6)
        self.assertEqual(state.deck_count, 24)


class EngineTests(unittest.TestCase):
    def make_state(self):
        return GameState(
            deck_size=36,
            variant="throw",
            your_hand=[Card("6", "п"), Card("7", "б"), Card("т", "к")],
            opponent_count=6,
            trump_card=Card("6", "ч"),
            attacker="you",
            deck_count=27,
            defender_hand_start=6,
        )

    def test_exposed_bottom_trump_is_not_in_opponent_hand_sample(self):
        state = GameState(
            deck_size=24,
            variant="throw",
            your_hand=[Card("9", "п"), Card("9", "б"), Card("9", "к"), Card("10", "п")],
            opponent_count=1,
            trump_card=Card("т", "ч"),
            attacker="you",
            deck_count=18,
            defender_hand_start=1,
            discard={Card("9", "ч"), Card("10", "ч"), Card("в", "ч"), Card("д", "ч"), Card("к", "ч")},
        )
        # The exposed ace of trumps is the only card that could beat the ace
        # of spades, but it is still at the bottom of the stock.
        self.assertEqual(opponent_can_beat_probability(state, Card("т", "п")), 0.0)

    def test_probability_is_bounded(self):
        probability = opponent_can_beat_probability(self.make_state(), Card("6", "п"))
        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)

    def test_attack_recommendation_returns_card(self):
        recommendation = recommend_attack(self.make_state())
        self.assertIsNotNone(recommendation)
        self.assertEqual(recommendation.action, "attack")
        self.assertIn(recommendation.card, self.make_state().your_hand)

    def test_attack_defense_pass_round_flow(self):
        state = self.make_state()
        apply_command(state, parse_command("я атака 6п"))
        self.assertEqual(state.phase, "defend")
        self.assertEqual(state.current_player, "opponent")

        apply_command(state, parse_command("соперник защита 7п"))
        self.assertEqual(state.phase, "after_defense")
        self.assertEqual(state.current_player, "you")

        # Avoid interactive card-draw input in this state-transition unit test.
        state.deck_count = 0
        apply_command(state, parse_command("я пас"))
        self.assertEqual(state.phase, "attack")
        self.assertEqual(state.attacker, "opponent")
        self.assertIn(Card("6", "п"), state.discard)
        self.assertIn(Card("7", "п"), state.discard)

    def test_invalid_defense_is_rejected(self):
        state = self.make_state()
        apply_command(state, parse_command("я атака 6п"))
        with self.assertRaises(ValueError):
            apply_command(state, parse_command("соперник защита 6б"))

    def test_b_shortcut_means_defend_and_prompts_for_card(self):
        command = parse_command("б")
        self.assertEqual(command.action, "defend")
        self.assertEqual(command.cards_text, "")

    def test_short_beaten_command_with_exact_card(self):
        state = self.make_state()
        state.trump_card = Card("6", "б")
        apply_command(state, parse_command("я атака 6п"))
        command = parse_turn_command("б кб", state)
        self.assertEqual(command.action, "defend")
        self.assertEqual(command.cards_text, "кб")
        apply_command(state, command)
        self.assertEqual(state.table[0].defense, Card("к", "б"))
        self.assertEqual(state.opponent_count, 5)

    def test_bare_card_is_short_defense_command(self):
        state = self.make_state()
        state.trump_card = Card("6", "б")
        apply_command(state, parse_command("я атака 6п"))
        command = parse_turn_command("кб", state)
        self.assertEqual(command.action, "defend")
        self.assertEqual(command.cards_text, "кб")
        apply_command(state, command)
        self.assertEqual(state.phase, "after_defense")

    def test_short_take_command(self):
        state = self.make_state()
        state.deck_count = 0
        apply_command(state, parse_command("я атака 6п"))
        command = parse_command("в")
        self.assertEqual(command.action, "take")
        apply_command(state, command)
        self.assertEqual(state.opponent_count, 7)
        self.assertEqual(state.table, [])

    def test_transfer_mode(self):
        state = self.make_state()
        state.variant = "transfer"
        state.attacker = "opponent"
        state.phase = "defend"
        state.table.append(TablePair(Card("6", "п")))
        state.opponent_count = 6
        state.defender_hand_start = len(state.your_hand)
        state.your_hand.append(Card("6", "б"))
        apply_command(state, parse_command("я перевод 6б"))
        self.assertEqual(state.attacker, "you")
        self.assertEqual(state.current_player, "opponent")
        self.assertEqual(state.phase, "defend")

    def test_transfer_requires_covering_both_cards(self):
        state = self.make_state()
        state.variant = "transfer"
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "п")), TablePair(Card("6", "б"))]
        state.your_hand = [Card("7", "п")]
        recommendation = recommend_defense(state)
        self.assertIsNotNone(recommendation)
        self.assertEqual(recommendation.action, "take")

    def test_transfer_round_needs_two_defenses(self):
        state = self.make_state()
        state.variant = "transfer"
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "п"))]
        state.your_hand.append(Card("6", "б"))
        state.defender_hand_start = len(state.your_hand)

        apply_command(state, parse_command("я перевод 6б"))
        self.assertEqual(state.phase, "defend")
        self.assertEqual(state.current_player, "opponent")

        apply_command(state, parse_command("соперник защита 7п"))
        self.assertEqual(state.phase, "defend")
        self.assertEqual(state.current_player, "opponent")

        apply_command(state, parse_command("соперник защита 8б"))
        self.assertEqual(state.phase, "after_defense")
        self.assertEqual(state.current_player, "you")

    def test_opponent_cannot_play_known_card_from_my_hand(self):
        state = self.make_state()
        state.attacker = "opponent"
        with self.assertRaises(ValueError):
            apply_command(state, parse_command("соперник атака 6п"))

    def test_last_trump_drawn_by_user(self):
        state = self.make_state()
        apply_command(state, parse_command("я атака 6п"))
        apply_command(state, parse_command("соперник защита 7п"))
        state.deck_count = 1

        def draw_one(count, must_include_trump):
            self.assertEqual(count, 1)
            self.assertTrue(must_include_trump)
            return [state.trump_card]

        apply_command(state, parse_command("я пас"), draw_input=draw_one)
        self.assertIn(state.trump_card, state.your_hand)
        self.assertEqual(state.deck_count, 0)

    def test_opponent_takes_and_gets_last_trump(self):
        state = self.make_state()
        state.attacker = "opponent"
        state.phase = "defend"
        state.opponent_count = 5  # opponent already played one card
        state.table = [TablePair(Card("6", "б"))]
        state.deck_count = 1

        apply_command(state, parse_command("я беру"))
        self.assertIn(state.trump_card, state.opponent_known)
        self.assertEqual(state.opponent_count, 6)
        self.assertEqual(state.deck_count, 0)
        self.assertEqual(state.current_player, "opponent")


    def test_bare_card_on_my_turn_means_attack(self):
        state = self.make_state()
        command = parse_turn_command("6п", state)
        self.assertEqual(command.action, "attack")
        self.assertEqual(command.cards_text, "6п")
        apply_command(state, command)
        self.assertEqual(state.phase, "defend")
        self.assertEqual(state.table[0].attack, Card("6", "п"))
        self.assertEqual(state.current_player, "opponent")

    def test_b_marker_before_attack_shows_context_error(self):
        state = self.make_state()
        command = parse_turn_command("б", state)
        self.assertEqual(command.action, "shortcut_error_beaten")

    def test_opponent_defense_is_entered_as_a_bare_card(self):
        state = self.make_state()
        state.deck_count = 0
        apply_command(state, parse_turn_command("6п", state))

        exact = parse_turn_command("7п", state)
        self.assertEqual(exact.action, "defend")
        self.assertEqual(exact.actor, "opponent")
        apply_command(state, exact)

        self.assertEqual(state.phase, "after_defense")
        self.assertEqual(state.current_player, "you")
        self.assertEqual(state.table[0].defense, Card("7", "п"))
        self.assertEqual(state.opponent_count, 5)
        recommendation = recommend_attack(state)
        self.assertIsNotNone(recommendation)
        self.assertIn(recommendation.action, {"attack", "pass"})

    def test_v_after_my_attack_means_opponent_took_and_my_turn_returns(self):
        state = self.make_state()
        state.deck_count = 0
        apply_command(state, parse_turn_command("6п", state))
        command = parse_turn_command("в", state)
        self.assertEqual(command.action, "take")
        apply_command(state, command)
        self.assertEqual(state.phase, "attack")
        self.assertEqual(state.attacker, "you")
        self.assertEqual(state.current_player, "you")
        self.assertEqual(state.table, [])
        self.assertIn(Card("6", "п"), state.opponent_known)
        self.assertIsNotNone(recommend_attack(state))

    def test_dashboard_shows_full_word_recommendation(self):
        from game.terminal import render_state
        state = self.make_state()
        rendered = render_state(state)
        self.assertIn("РЕКОМЕНДАЦИЯ ENGINE:", rendered)
        self.assertIn("АТАКА —", rendered)
        self.assertNotIn("АТАКА — 6п", rendered)

    def test_recommendation_line_is_green_when_color_is_enabled(self):
        from game.terminal import render_state
        state = self.make_state()
        rendered = render_state(state, color=True)
        self.assertIn("\033[92m\033[1mРЕКОМЕНДАЦИЯ ENGINE:", rendered)
        self.assertIn("\033[0m", rendered)


    def test_defender_can_beat_opponents_attack_with_bare_card(self):
        state = self.make_state()
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("8", "п"))]
        state.your_hand.append(Card("9", "п"))
        state.defender_hand_start = len(state.your_hand)

        command = parse_turn_command("9п", state)
        self.assertEqual(command.action, "defend")
        apply_command(state, command)
        self.assertEqual(state.phase, "after_defense")
        self.assertEqual(state.current_player, "opponent")
        self.assertEqual(state.table[0].defense, Card("9", "п"))

    def test_defender_can_take_with_v_and_turn_goes_to_attacker(self):
        state = self.make_state()
        state.attacker = "opponent"
        state.phase = "defend"
        state.deck_count = 0
        state.table = [TablePair(Card("8", "п"))]
        state.defender_hand_start = len(state.your_hand)

        command = parse_turn_command("в", state)
        self.assertEqual(command.action, "take")
        apply_command(state, command)
        self.assertIn(Card("8", "п"), state.your_hand)
        self.assertEqual(state.phase, "attack")
        self.assertEqual(state.attacker, "opponent")
        self.assertEqual(state.current_player, "opponent")

    def test_multiple_attack_cards_are_resolved_one_by_one(self):
        state = self.make_state()
        apply_command(state, parse_turn_command("6п", state))
        apply_command(state, parse_turn_command("7п", state))
        self.assertEqual(state.phase, "after_defense")

        # Attacker throws a rank already visible on the table.
        apply_command(state, parse_turn_command("7б", state))
        self.assertEqual(state.phase, "defend")
        self.assertEqual(len(state.table), 2)
        self.assertEqual(state.current_player, "opponent")

        # The opponent now answers the newly-opened attack.
        apply_command(state, parse_turn_command("8б", state))
        self.assertEqual(state.phase, "after_defense")
        self.assertEqual(state.current_player, "you")
        self.assertEqual(state.table[1].defense, Card("8", "б"))


    def test_bare_card_records_opponent_opening_attack(self):
        state = self.make_state()
        state.attacker = "opponent"
        command = parse_turn_command("кб", state)
        self.assertEqual(command.action, "attack")
        self.assertEqual(command.actor, "opponent")
        apply_command(state, command)
        self.assertEqual(state.table[0].attack, Card("к", "б"))
        self.assertEqual(state.opponent_count, 5)
        self.assertEqual(state.current_player, "you")

    def test_bare_card_after_defense_records_opponent_throw(self):
        state = self.make_state()
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "п"))]
        state.your_hand = [Card("7", "п"), Card("7", "б"), Card("т", "к")]
        state.opponent_count = 5
        state.defender_hand_start = len(state.your_hand)
        apply_command(state, parse_turn_command("7п", state))
        self.assertEqual(state.phase, "after_defense")
        self.assertEqual(state.current_player, "opponent")

        command = parse_turn_command("7к", state)
        self.assertEqual(command.action, "attack")
        self.assertEqual(command.actor, "opponent")
        apply_command(state, command)
        self.assertEqual(state.table[-1].attack, Card("7", "к"))
        self.assertEqual(state.phase, "defend")
        self.assertEqual(state.current_player, "you")

    def test_transfer_allowed_on_multicard_unbeaten_table(self):
        state = self.make_state()
        state.variant = "transfer"
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "п")), TablePair(Card("8", "б"))]
        state.your_hand = [Card("6", "к"), Card("7", "п"), Card("т", "к")]
        state.opponent_count = 3  # new defender can cover all three attacks
        state.defender_hand_start = len(state.your_hand)

        command = parse_turn_command("п 6к", state)
        self.assertEqual(command.action, "transfer")
        apply_command(state, command)

        self.assertEqual(state.attacker, "you")
        self.assertEqual(state.defender, "opponent")
        self.assertEqual(len(state.table), 3)
        self.assertEqual(state.table[-1].attack, Card("6", "к"))
        self.assertEqual(state.phase, "defend")

    def test_transfer_rejected_when_new_defender_has_fewer_cards_than_table(self):
        state = self.make_state()
        state.variant = "transfer"
        state.attacker = "you"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "п")), TablePair(Card("8", "б"))]
        state.your_hand = [Card("7", "п"), Card("т", "к")]
        state.opponent_count = 6
        state.defender_hand_start = len(state.opponent_known) + state.opponent_count
        initial_table = [(pair.attack, pair.defense) for pair in state.table]

        command = parse_turn_command("п 8к", state)
        initial_hand = list(state.your_hand)
        with self.assertRaisesRegex(ValueError, "недостаточно карт.*2 в руке.*минимум 3"):
            apply_command(state, command)

        self.assertEqual([(pair.attack, pair.defense) for pair in state.table], initial_table)
        self.assertEqual(state.your_hand, initial_hand)
        self.assertEqual(state.attacker, "you")

    def test_transfer_from_attack_phase_reports_wrong_context(self):
        state = self.make_state()
        state.variant = "transfer"
        command = parse_turn_command("п 8б", state)
        with self.assertRaisesRegex(ValueError, "только в ответ на атаку"):
            apply_command(state, command)

    def test_transfer_allowed_when_an_earlier_table_card_is_already_beaten(self):
        state = self.make_state()
        state.variant = "transfer"
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [
            TablePair(Card("6", "п"), Card("7", "п")),
            TablePair(Card("9", "б")),
        ]
        state.your_hand = [Card("7", "к"), Card("т", "к")]
        state.opponent_count = 3  # enough cards for the enlarged three-card table

        apply_command(state, parse_turn_command("п 7к", state))

        self.assertEqual(state.attacker, "you")
        self.assertEqual(len(state.table), 3)
        self.assertEqual(state.table[0].defense, Card("7", "п"))
        self.assertEqual(state.table[-1].attack, Card("7", "к"))

    def test_transfer_recommendation_supports_multiple_attacks(self):
        state = self.make_state()
        state.variant = "transfer"
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "п")), TablePair(Card("8", "б"))]
        state.your_hand = [Card("6", "к"), Card("7", "п"), Card("т", "к")]
        state.opponent_count = 3
        recommendation = recommend_transfer(state)
        self.assertIsNotNone(recommendation)
        self.assertEqual(recommendation.action, "transfer")
        self.assertEqual(recommendation.card, Card("6", "к"))

    def test_transfer_not_recommended_if_new_defender_lacks_cards(self):
        state = self.make_state()
        state.variant = "transfer"
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "п")), TablePair(Card("8", "б"))]
        state.your_hand = [Card("6", "к"), Card("7", "п"), Card("т", "к")]
        state.opponent_count = 2
        self.assertIsNone(recommend_transfer(state))

    def test_transfer_not_recommended_when_one_card_cannot_cover_two_card_table(self):
        state = self.make_state()
        state.variant = "transfer"
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "п"))]
        state.your_hand = [Card("6", "к"), Card("7", "б")]
        state.opponent_count = 1

        self.assertIsNone(recommend_transfer(state))

    def test_transfer_recommendation_can_match_a_previously_beaten_table_card(self):
        state = self.make_state()
        state.variant = "transfer"
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [
            TablePair(Card("6", "п"), Card("7", "п")),
            TablePair(Card("9", "б")),
        ]
        state.your_hand = [Card("7", "к"), Card("т", "к")]
        state.opponent_count = 3
        recommendation = recommend_transfer(state)
        self.assertIsNotNone(recommendation)
        self.assertEqual(recommendation.card, Card("7", "к"))

    def test_transfer_shortcut_p_card(self):
        state = self.make_state()
        state.variant = "transfer"
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "п"))]
        state.your_hand = [Card("7", "б"), Card("т", "к"), Card("6", "б")]
        state.defender_hand_start = len(state.your_hand)
        command = parse_turn_command("п 6б", state)
        self.assertEqual(command.action, "transfer")
        self.assertEqual(command.cards_text, "6б")
        apply_command(state, command)
        self.assertEqual(state.attacker, "you")
        self.assertEqual(state.defender, "opponent")
        self.assertEqual(state.table[-1].attack, Card("6", "б"))

    def test_bito_after_exact_defense_finishes_round_and_draws(self):
        state = self.make_state()
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "п"))]
        state.your_hand = [Card("7", "п"), Card("7", "б"), Card("т", "к")]
        state.opponent_count = 5
        state.defender_hand_start = len(state.your_hand)
        state.deck_count = 5
        # User's defense is entered as a bare card. Opponent then says бито.
        apply_command(state, parse_turn_command("7п", state))
        command = parse_turn_command("бито", state)
        self.assertEqual(command.action, "pass")

        def draw_one(count, must_include_trump):
            self.assertEqual(count, 4)
            self.assertTrue(must_include_trump)
            return [Card("6", "ч"), Card("8", "ч"), Card("9", "ч"), Card("10", "ч")]

        apply_command(state, command, draw_input=draw_one)
        self.assertEqual(state.attacker, "you")
        self.assertEqual(state.phase, "attack")
        self.assertIn(Card("6", "ч"), state.your_hand)
        self.assertIn(Card("8", "ч"), state.your_hand)
        self.assertIn(Card("9", "ч"), state.your_hand)
        self.assertIn(Card("10", "ч"), state.your_hand)
        self.assertEqual(state.discard, {Card("6", "п"), Card("7", "п")})

    def test_bito_while_defending_uses_best_full_defense_and_finishes(self):
        state = self.make_state()
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "п"))]
        state.your_hand = [Card("7", "б"), Card("т", "к")]
        state.trump_card = Card("6", "б")
        state.opponent_count = 5
        state.defender_hand_start = len(state.your_hand)
        state.deck_count = 0
        command = parse_turn_command("бито", state)
        self.assertEqual(command.action, "auto_beat")
        apply_command(state, command)
        self.assertEqual(state.phase, "attack")
        self.assertEqual(state.attacker, "you")
        self.assertEqual(state.table, [])
        self.assertIn(Card("6", "п"), state.discard)
        self.assertIn(Card("7", "б"), state.discard)
        self.assertEqual(state.last_message.split(":", 1)[0], "Автозащита")

    def test_bito_auto_defense_fails_when_not_all_attacks_can_be_beaten(self):
        state = self.make_state()
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("т", "п"))]
        state.defender_hand_start = len(state.your_hand)
        command = parse_turn_command("бито", state)
        with self.assertRaisesRegex(ValueError, "Нельзя отбить все открытые карты"):
            apply_command(state, command)

    def test_bito_after_my_attack_closes_round_and_flips_attacker(self):
        state = self.make_state()
        state.deck_count = 0
        apply_command(state, parse_turn_command("6п", state))
        apply_command(state, parse_turn_command("7п", state))
        command = parse_turn_command("бито", state)
        self.assertEqual(command.action, "pass")
        apply_command(state, command)
        self.assertEqual(state.phase, "attack")
        self.assertEqual(state.attacker, "opponent")
        self.assertIn(Card("6", "п"), state.discard)
        self.assertIn(Card("7", "п"), state.discard)

    def test_opponent_transfer_is_written_as_p_card(self):
        state = self.make_state()
        state.variant = "transfer"
        state.attacker = "you"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "п"))]
        state.your_hand = [Card("7", "б"), Card("т", "к")]
        state.opponent_count = 6
        command = parse_turn_command("п 6б", state)
        self.assertEqual(command.action, "transfer")
        apply_command(state, command)
        self.assertEqual(state.attacker, "opponent")
        self.assertEqual(state.current_player, "you")
        self.assertEqual(state.phase, "defend")

    def test_user_defense_card_is_entered_without_command(self):
        state = self.make_state()
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("8", "п"))]
        state.your_hand = [Card("9", "п"), Card("7", "б"), Card("т", "к")]
        state.defender_hand_start = len(state.your_hand)
        command = parse_turn_command("9п", state)
        self.assertEqual(command.action, "defend")
        self.assertEqual(command.actor, "you")
        apply_command(state, command)
        self.assertEqual(state.table[0].defense, Card("9", "п"))


    def test_auto_bito_defends_multiple_open_attacks(self):
        state = self.make_state()
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "п")), TablePair(Card("6", "б"))]
        state.your_hand = [Card("7", "п"), Card("7", "б"), Card("9", "к")]
        state.opponent_count = 4
        state.defender_hand_start = len(state.your_hand)
        state.deck_count = 0

        apply_command(state, parse_turn_command("бито", state))

        self.assertEqual(state.phase, "attack")
        self.assertEqual(state.attacker, "you")
        self.assertEqual(state.table, [])
        self.assertIn(Card("6", "п"), state.discard)
        self.assertIn(Card("7", "п"), state.discard)
        self.assertIn(Card("6", "б"), state.discard)
        self.assertIn(Card("7", "б"), state.discard)
        self.assertEqual(state.your_hand, [Card("9", "к")])

    def test_bito_cannot_hide_opponent_defense_card(self):
        state = self.make_state()
        apply_command(state, parse_turn_command("6п", state))
        command = parse_turn_command("бито", state)
        self.assertEqual(command.action, "shortcut_error_beaten")
        self.assertEqual(state.opponent_count, 6)
        self.assertIsNone(state.table[0].defense)

    def test_auto_bito_failure_does_not_change_hand_or_table(self):
        state = self.make_state()
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("т", "п"))]
        initial_hand = list(state.your_hand)
        with self.assertRaises(ValueError):
            apply_command(state, parse_turn_command("бито", state))
        self.assertEqual(state.your_hand, initial_hand)
        self.assertIsNone(state.table[0].defense)
        self.assertEqual(state.phase, "defend")

    def test_opponent_can_throw_in_while_i_am_still_defending(self):
        state = self.make_state()
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "к"))]
        state.opponent_count = 6
        state.defender_hand_start = len(state.your_hand)

        command = parse_turn_command("6б", state)
        self.assertEqual(command.action, "attack")
        self.assertEqual(command.actor, "opponent")
        apply_command(state, command)

        self.assertEqual(state.phase, "defend")
        self.assertEqual(state.current_player, "you")
        self.assertEqual(state.opponent_count, 5)
        self.assertEqual(state.table[-1].attack, Card("6", "б"))
        self.assertIsNone(state.table[-1].defense)

    def test_opponent_throw_in_can_match_a_previously_played_rank(self):
        state = self.make_state()
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "к")), TablePair(Card("8", "ч"))]
        state.opponent_count = 6
        state.defender_hand_start = len(state.your_hand)

        command = parse_turn_command("8б", state)
        self.assertEqual(command.action, "attack")
        self.assertEqual(command.actor, "opponent")
        apply_command(state, command)

        self.assertEqual(state.phase, "defend")
        self.assertEqual(state.table[-1].attack, Card("8", "б"))
        self.assertEqual(state.opponent_count, 5)

    def test_8b_is_not_a_legal_throw_in_on_only_6k(self):
        state = self.make_state()
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "к"))]
        state.opponent_count = 6
        state.defender_hand_start = len(state.your_hand)

        command = parse_turn_command("8б", state)
        self.assertEqual(command.action, "attack")
        self.assertEqual(command.actor, "opponent")
        with self.assertRaisesRegex(ValueError, "на столе сейчас есть достоинства 6"):
            apply_command(state, command)

        self.assertEqual(len(state.table), 1)
        self.assertEqual(state.opponent_count, 6)

    def test_i_can_throw_in_while_opponent_is_still_defending(self):
        state = self.make_state()
        state.attacker = "you"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "п"))]
        state.your_hand = [Card("6", "б"), Card("7", "б"), Card("т", "к")]
        state.opponent_count = 6
        state.defender_hand_start = state.opponent_count

        command = parse_turn_command("6б", state)
        self.assertEqual(command.action, "attack")
        self.assertEqual(command.actor, "you")
        apply_command(state, command)

        self.assertEqual(state.phase, "defend")
        self.assertEqual(state.current_player, "opponent")
        self.assertNotIn(Card("6", "б"), state.your_hand)
        self.assertEqual(state.table[-1].attack, Card("6", "б"))

    def test_limit_throwing(self):
        state = self.make_state()
        state.defender_hand_start = 1
        apply_command(state, parse_command("я атака 6п"))
        apply_command(state, parse_command("соперник защита 7п"))
        with self.assertRaises(ValueError):
            apply_command(state, parse_command("я атака 7б"))

    def test_engine_automatically_commits_recommended_opening_attack(self):
        from main import apply_engine_moves

        state = self.make_state()
        from engine.evaluator import recommend_attack
        expected = recommend_attack(state)
        self.assertIsNotNone(expected)

        applied = apply_engine_moves(state)

        self.assertEqual(applied, 1)
        self.assertEqual(state.phase, "defend")
        self.assertEqual(state.current_player, "opponent")
        self.assertEqual(state.table[0].attack, expected.card)
        self.assertIn("ENGINE автоматически сыграл", state.last_message)
        self.assertIn("РЕКОМЕНДАЦИЯ ENGINE: АТАКА —", state.last_message)
        self.assertIn(full_card_name(expected.card).upper(), state.last_message)
        self.assertIn("СЛЕДУЮЩЕЕ ДЕЙСТВИЕ: введите карту защиты соперника", state.last_message)

    def test_auto_play_then_user_enters_only_opponents_response(self):
        from main import apply_engine_moves

        state = self.make_state()
        state.deck_count = 0
        applied = apply_engine_moves(state)

        self.assertEqual(applied, 1)
        self.assertEqual(state.phase, "defend")
        self.assertEqual(state.current_player, "opponent")
        played_attack = state.table[0].attack

        # The next bare card is interpreted as the opponent's defense;
        # the user does not have to repeat/confirm the engine's attack.
        response = next(
            card for card in build_deck(state.deck_size)
            if card not in state.your_hand
            and card not in state.table_cards
            and card != state.trump_card
            and beats(card, played_attack, state.trump_card.suit, state.deck_size)
        )
        command = parse_turn_command(str(response), state)
        self.assertEqual(command.actor, "opponent")
        self.assertEqual(command.action, "defend")
        apply_command(state, command)
        self.assertEqual(state.phase, "after_defense")
        self.assertEqual(state.table[0].defense, response)

    def test_engine_automatically_defends_after_opponent_attack(self):
        from main import apply_engine_moves

        state = self.make_state()
        state.attacker = "opponent"
        state.phase = "defend"
        state.table = [TablePair(Card("6", "б"))]
        state.your_hand = [Card("7", "б"), Card("8", "п"), Card("9", "к")]
        state.defender_hand_start = len(state.your_hand)

        applied = apply_engine_moves(state)

        self.assertEqual(applied, 1)
        self.assertEqual(state.table[0].defense, Card("7", "б"))
        self.assertEqual(state.current_player, "opponent")
        self.assertEqual(state.phase, "after_defense")
        self.assertIn("РЕКОМЕНДАЦИЯ ENGINE: ЗАЩИТА — СЕМЁРКА БУБЕН", state.last_message)
        self.assertIn("СЛЕДУЮЩЕЕ ДЕЙСТВИЕ: соперник может подкинуть карту", state.last_message)
        from game.terminal import render_state
        rendered = render_state(state, color=True)
        self.assertIn("\033[92m\033[1mРЕКОМЕНДАЦИЯ ENGINE: ЗАЩИТА — СЕМЁРКА БУБЕН", rendered)
        self.assertNotIn("Команды:", rendered)

    def test_draw_prints_updated_full_hand(self):
        state = self.make_state()
        state.deck_count = 2
        state.table = [TablePair(Card("6", "ч"))]
        state.phase = "defend"
        state.attacker = "opponent"

        def draw_two(count, must_include_trump):
            self.assertEqual(count, 2)
            return [Card("8", "ч"), Card("9", "ч")]

        output = io.StringIO()
        with redirect_stdout(output):
            apply_command(state, parse_command("в"), draw_input=draw_two)

        shown = output.getvalue()
        self.assertIn("Добор: 8ч 9ч", shown)
        self.assertIn("ВАША РУКА СЕЙЧАС", shown)
        self.assertIn("8ч", shown)
        self.assertIn("9ч", shown)


class RoundGuidanceTests(unittest.TestCase):
    def test_vb_is_parsed_as_jack_of_diamonds_not_take_command(self):
        state = GameState(
            deck_size=36,
            variant="transfer",
            your_hand=[Card("9", "п"), Card("8", "к"), Card("к", "п"), Card("д", "б"), Card("8", "ч")],
            opponent_count=6,
            trump_card=Card("6", "к"),
            attacker="you",
            deck_count=24,
            phase="defend",
            defender_hand_start=6,
            table=[TablePair(Card("10", "б"))],
        )
        command = parse_turn_command("вб", state)
        self.assertEqual(command.actor, "opponent")
        self.assertEqual(command.action, "defend")
        self.assertEqual(command.cards_text, "вб")

    def test_engine_asks_user_to_press_bito_after_opponent_defends(self):
        from main import apply_engine_moves

        state = GameState(
            deck_size=36,
            variant="transfer",
            your_hand=[Card("9", "п"), Card("8", "к"), Card("к", "п"), Card("д", "б"), Card("8", "ч")],
            opponent_count=6,
            trump_card=Card("6", "к"),
            attacker="you",
            deck_count=24,
            phase="defend",
            defender_hand_start=6,
            table=[TablePair(Card("10", "б"))],
        )
        with redirect_stdout(io.StringIO()):
            apply_command(state, parse_turn_command("вб", state))
            applied = apply_engine_moves(state, enabled=True)

        self.assertEqual(applied, 0)
        self.assertEqual(state.phase, "after_defense")
        self.assertEqual(state.attacker, "you")
        self.assertIn("РЕКОМЕНДАЦИЯ ENGINE: БИТО", state.last_message)
        self.assertIn("напишите «бито»", state.last_message)
        self.assertEqual(state.deck_count, 24)

        def draw_one(count, must_include_trump):
            self.assertEqual(count, 1)
            self.assertFalse(must_include_trump)
            return [Card("7", "ч")]

        with redirect_stdout(io.StringIO()):
            apply_command(state, parse_turn_command("бито", state), draw_input=draw_one)
        self.assertEqual(state.phase, "attack")
        self.assertEqual(state.attacker, "opponent")
        self.assertEqual(state.deck_count, 22)
        self.assertIn(Card("7", "ч"), state.your_hand)

    def test_round_draw_prompt_shows_current_hand_before_drawing(self):
        from main import make_draw_input

        state = GameState(
            deck_size=36,
            variant="transfer",
            your_hand=[Card("9", "п"), Card("8", "к"), Card("к", "п"), Card("д", "б"), Card("8", "ч")],
            opponent_count=6,
            trump_card=Card("6", "к"),
            attacker="you",
            deck_count=24,
        )
        stdout = io.StringIO()
        def fake_input(prompt):
            print(prompt, end="")
            return "7ч"
        with patch("builtins.input", side_effect=fake_input), redirect_stdout(stdout):
            drawn = make_draw_input(state)(1, False)

        self.assertEqual(drawn, [Card("7", "ч")])
        self.assertIn("Рука до добора (5): 9п 8к кп дб 8ч", stdout.getvalue())
        self.assertIn("Добор: 1 карту.", stdout.getvalue())

    def test_dashboard_explains_waiting_for_opponents_attack(self):
        from game.terminal import render_state

        state = GameState(
            deck_size=36,
            variant="transfer",
            your_hand=[Card("9", "п")],
            opponent_count=6,
            trump_card=Card("6", "к"),
            attacker="opponent",
            deck_count=20,
        )
        self.assertIn("Дождитесь атаки соперника и введите его карту", render_state(state))
        self.assertIn("ПРОГНОЗ СЛЕДУЮЩЕЙ АТАКИ", render_state(state))

    def test_probability_of_holding_a_rank_uses_remaining_unknown_cards(self):
        state = GameState(
            deck_size=24,
            variant="transfer",
            your_hand=[Card("9", "п")],
            opponent_count=1,
            trump_card=Card("т", "ч"),
            attacker="opponent",
            deck_count=21,
        )
        candidates = [Card("9", suit) for suit in ("п", "ч", "б", "к")]
        # One nine is in our hand, so three of 22 unknown cards are outs.
        self.assertAlmostEqual(opponent_holds_any_probability(state, candidates), 3 / 22)

    def test_known_opponent_card_makes_rank_probability_certain(self):
        state = GameState(
            deck_size=36,
            variant="transfer",
            your_hand=[Card("9", "п")],
            opponent_count=1,
            opponent_known=[Card("т", "к")],
            trump_card=Card("6", "ч"),
            attacker="opponent",
            deck_count=33,
        )
        self.assertEqual(opponent_holds_any_probability(state, [Card("т", "к")]), 1.0)
        self.assertIn("ТУЗ", forecast_opponent_move(state))

    def test_forecast_only_considers_matching_ranks_after_defense(self):
        state = GameState(
            deck_size=36,
            variant="transfer",
            your_hand=[Card("9", "п")],
            opponent_count=3,
            trump_card=Card("6", "ч"),
            attacker="opponent",
            deck_count=30,
            phase="after_defense",
            table=[TablePair(Card("10", "б"), Card("в", "б"))],
        )
        forecast = forecast_opponent_move(state)
        self.assertIn("ПРОГНОЗ ПОДКИДЫВАНИЯ", forecast)
        self.assertIn("ДЕСЯТКА", forecast)
        self.assertNotIn("шестёрка", forecast)

    def test_opponent_played_cards_are_remembered(self):
        state = GameState(
            deck_size=36,
            variant="transfer",
            your_hand=[Card("9", "п")],
            opponent_count=2,
            trump_card=Card("6", "ч"),
            attacker="opponent",
            deck_count=32,
        )
        apply_command(state, parse_turn_command("кб", state))
        self.assertEqual(state.opponent_played, [Card("к", "б")])
        self.assertEqual(state.opponent_count, 1)

    def test_previously_played_opponent_card_never_returns_to_unknown_pool(self):
        played = Card("т", "к")
        state = GameState(
            deck_size=36,
            variant="transfer",
            your_hand=[Card("9", "п")],
            opponent_count=1,
            trump_card=Card("6", "ч"),
            attacker="opponent",
            deck_count=33,
            opponent_played=[played],
        )

        self.assertEqual(opponent_holds_any_probability(state, [played]), 0.0)

    def test_engine_prefers_good_transfer_over_spending_own_defense(self):
        from main import apply_engine_moves

        state = GameState(
            deck_size=36,
            variant="transfer",
            your_hand=[Card("6", "б"), Card("7", "п"), Card("8", "к"), Card("9", "б")],
            opponent_count=5,
            opponent_known=[Card("6", "ч"), Card("7", "ч"), Card("8", "ч"), Card("9", "ч"), Card("10", "ч")],
            trump_card=Card("6", "к"),
            attacker="opponent",
            deck_count=25,
            phase="defend",
            defender_hand_start=4,
            table=[TablePair(Card("6", "п"))],
        )
        options = recommend(state)
        self.assertEqual(options[0].action, "transfer")
        self.assertEqual(options[0].card, Card("6", "б"))

        with redirect_stdout(io.StringIO()):
            applied = apply_engine_moves(state, enabled=True)
        self.assertEqual(applied, 1)
        self.assertEqual(state.attacker, "you")
        self.assertEqual(state.table[-1].attack, Card("6", "б"))
        self.assertEqual(state.current_player, "opponent")

    def test_endgame_uses_available_trump_instead_of_taking_one_attack(self):
        state = GameState(
            deck_size=36,
            variant="transfer",
            your_hand=[Card("д", "ч"), Card("в", "б")],
            opponent_count=4,
            trump_card=Card("7", "ч"),
            attacker="opponent",
            deck_count=0,
            phase="defend",
            table=[TablePair(Card("6", "п"))],
        )

        recommendation = recommend_defense(state)

        self.assertIsNotNone(recommendation)
        self.assertEqual(recommendation.action, "defend")
        self.assertEqual(recommendation.card, Card("д", "ч"))

    def test_engine_auto_defends_with_trump_instead_of_taking_in_endgame(self):
        from main import apply_engine_moves

        state = GameState(
            deck_size=36,
            variant="transfer",
            your_hand=[Card("д", "ч"), Card("в", "б")],
            opponent_count=4,
            trump_card=Card("7", "ч"),
            attacker="opponent",
            deck_count=0,
            phase="defend",
            table=[TablePair(Card("6", "п"))],
        )

        with redirect_stdout(io.StringIO()):
            applied = apply_engine_moves(state, enabled=True)

        self.assertEqual(applied, 1)
        self.assertEqual(state.table[0].defense, Card("д", "ч"))
        self.assertNotIn(Card("д", "ч"), state.your_hand)
        self.assertEqual(state.phase, "after_defense")

    def test_early_game_can_still_preserve_trump_when_pickup_is_cheaper(self):
        state = GameState(
            deck_size=36,
            variant="transfer",
            your_hand=[Card("д", "ч"), Card("в", "б")],
            opponent_count=4,
            trump_card=Card("7", "ч"),
            attacker="opponent",
            deck_count=24,
            phase="defend",
            table=[TablePair(Card("6", "п"))],
        )

        recommendation = recommend_defense(state)

        self.assertIsNotNone(recommendation)
        self.assertEqual(recommendation.action, "take")

    def test_transfer_forecast_is_hidden_when_original_attacker_lacks_cards(self):
        state = GameState(
            deck_size=36,
            variant="transfer",
            your_hand=[Card("9", "п")],  # only one card: cannot cover two after transfer
            opponent_count=3,
            trump_card=Card("6", "ч"),
            attacker="you",
            deck_count=0,
            phase="defend",
            table=[TablePair(Card("8", "б"))],
        )

        forecast = forecast_opponent_move(state)

        self.assertIsNotNone(forecast)
        self.assertNotIn("перевод", forecast.lower())

    def test_forecast_splits_equally_cheap_cards_evenly(self):
        trump = Card("6", "ч")
        jack_diamonds = Card("в", "б")
        jack_spades = Card("в", "п")
        own_card = Card("9", "п")
        visible = {trump, jack_diamonds, jack_spades, own_card}
        discard = set(build_deck(36)) - visible
        state = GameState(
            deck_size=36,
            variant="transfer",
            your_hand=[own_card],
            opponent_count=2,
            trump_card=trump,
            attacker="opponent",
            deck_count=0,
            discard=discard,
        )

        forecast = forecast_opponent_move(state)

        self.assertIn("ВАЛЕТ БУБЕН — 50.0%", forecast)
        self.assertIn("ВАЛЕТ ПИК — 50.0%", forecast)


if __name__ == "__main__":
    unittest.main()
