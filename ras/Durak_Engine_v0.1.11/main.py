from __future__ import annotations

import configparser
import os
import sys
from pathlib import Path

from game.cards import Card, full_card_name, parse_cards, parse_card
from engine.evaluator import recommend
from game.session import ParsedCommand, apply_command, parse_turn_command
from game.state import GameState
from game.terminal import render_help, render_state

ROOT = Path(__file__).resolve().parent


def load_config() -> configparser.ConfigParser:
    config = configparser.ConfigParser()
    config.read(ROOT / "config.ini", encoding="utf-8")
    return config


def ask_int(prompt: str, default: int, minimum: int, maximum: int) -> int:
    while True:
        raw = input(prompt).strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            print("Введите целое число.")
            continue
        if minimum <= value <= maximum:
            return value
        print(f"Допустимый диапазон: {minimum}–{maximum}.")


def ask_hand(deck_size: int) -> list[Card]:
    while True:
        raw = input("Ваши карты через пробел (например: 6п 7п 9к 10б вк тч): ").strip()
        try:
            cards = parse_cards(raw, deck_size)
            if not cards:
                raise ValueError("Нужно ввести хотя бы одну карту.")
            if len(cards) > 6:
                raise ValueError("В начальной позиции можно указать не больше 6 карт.")
            return cards
        except ValueError as exc:
            print(f"Ошибка: {exc}")


def ask_trump(deck_size: int, hand: list[Card]) -> Card:
    while True:
        raw = input("Открытая карта козыря (например, 6ч): ").strip()
        try:
            card = parse_card(raw, deck_size)
            if card in hand:
                raise ValueError("Открытая карта козыря не может одновременно находиться в вашей руке.")
            return card
        except ValueError as exc:
            print(f"Ошибка: {exc}")


def ask_variant(default_variant: str) -> str:
    print("\nРежим игры: 1 — подкидной, 2 — переводной")
    # Переводной — режим по умолчанию; подкидной можно выбрать вручную цифрой 1.
    default_text = "2" if default_variant == "transfer" else "1"
    while True:
        raw = input(f"Ваш выбор [1 — подкидной, 2 — переводной] [{default_text}]: ").strip() or default_text
        if raw == "1":
            return "throw"
        if raw == "2":
            return "transfer"
        print("Введите 1 или 2.")


def setup_game(config: configparser.ConfigParser) -> GameState:
    default_deck = config.getint("game", "default_deck", fallback=36)
    print("=" * 66)
    print("                 DURAK ENGINE v0.1.11")
    print("           математический помощник для Дурака")
    print("=" * 66)
    print("Колода: 1 — 24 карты, 2 — 36 карт, 3 — 52 карты")
    deck_choice_default = {24: 1, 36: 2, 52: 3}.get(default_deck, 2)
    choice = ask_int(f"Ваш выбор [{deck_choice_default}]: ", deck_choice_default, 1, 3)
    deck_size = {1: 24, 2: 36, 3: 52}[choice]

    variant = ask_variant(config.get("game", "default_variant", fallback="transfer").lower())
    hand = ask_hand(deck_size)
    trump = ask_trump(deck_size, hand)

    # Количество карт соперника не спрашиваем: используем настройку из config.ini.
    # Значение автоматически ограничивается физически возможным количеством карт.
    default_opponent = config.getint("game", "default_opponent_cards", fallback=6)
    max_opponent = max(0, deck_size - len(hand) - 1)
    opponent_count = min(max(0, default_opponent), max_opponent)
    deck_count = deck_size - len(hand) - opponent_count

    print("\nКто атакует первым? 1 — вы, 2 — соперник")
    first = ask_int("Ваш выбор [1]: ", 1, 1, 2)
    attacker = "you" if first == 1 else "opponent"
    defender = "opponent" if attacker == "you" else "you"
    state = GameState(
        deck_size=deck_size,
        variant=variant,
        your_hand=hand,
        opponent_count=opponent_count,
        trump_card=trump,
        attacker=attacker,
        deck_count=deck_count,
        defender_hand_start=opponent_count if defender == "opponent" else len(hand),
    )
    return state


def make_draw_input(state: GameState):
    def ask_cards(count: int, must_include_trump: bool):
        while True:
            requirement = f" Обязательно включите {state.trump_card} — это последняя карта колоды." if must_include_trump else ""
            current_hand = " ".join(map(str, state.your_hand)) or "—"
            if count % 100 not in range(11, 15) and count % 10 == 1:
                card_word = "карту"
            elif count % 100 not in range(11, 15) and count % 10 in (2, 3, 4):
                card_word = "карты"
            else:
                card_word = "карт"
            print(f"Добор: {count} {card_word}. Рука до добора ({len(state.your_hand)}): {current_hand}")
            raw = input(f"Введите карты добора{requirement}: ").strip()
            try:
                cards = parse_cards(raw, state.deck_size)
                if len(cards) != count:
                    raise ValueError(f"Нужно ровно {count} карт.")
                if must_include_trump and state.trump_card not in cards:
                    raise ValueError(f"Нужно включить открытую карту {state.trump_card}.")
                if not must_include_trump and state.trump_card in cards:
                    raise ValueError("Открытая карта козыря лежит в самом низу колоды и не может быть добрана раньше последней.")
                visible = set(state.your_hand) | set(state.opponent_known) | set(state.discard) | set(state.table_cards)
                if any(card in visible for card in cards):
                    raise ValueError("Среди добранных карт есть карта, уже находящаяся в известной зоне.")
                return cards
            except ValueError as exc:
                print(f"Ошибка: {exc}")
    return ask_cards


def clear_terminal(enabled: bool = True) -> None:
    """Refresh the dashboard in interactive terminals instead of stacking screens."""
    if enabled and getattr(sys.stdout, "isatty", lambda: False)():
        if os.name == "nt":
            os.system("cls")
        else:
            sys.stdout.write("\033[2J\033[H")
            sys.stdout.flush()


def _show_dashboard(state: GameState, clear_screen: bool) -> None:
    clear_terminal(clear_screen)
    use_color = getattr(sys.stdout, "isatty", lambda: False)()
    print(render_state(state, color=use_color))


def _prompt_for_state(state: GameState) -> str:
    transfer_hint = " / п карта=перевод" if state.variant == "transfer" else ""
    if state.phase == "defend":
        if state.defender == "you":
            return f"Ваша защита [карта / бито=автозащита / в=взять{transfer_hint}]> "
        return f"Защита соперника [карта / в=взял{transfer_hint}]> "
    if state.phase == "after_defense":
        if state.attacker == "you":
            return "Ваш ход [карта=подкинуть / бито=закончить раунд]> "
        return "Ход соперника [карта=подкинуть / бито=закончить раунд]> "
    if state.attacker == "you":
        return "Ваш ход [карта=атаковать]> "
    return "Ход соперника [карта=атаковать]> "



def _recommendation_label(action: str, card: Card | None) -> str:
    """Return a clear human-readable label for the engine's chosen action."""
    labels = {
        "attack": "АТАКА",
        "defend": "ЗАЩИТА",
        "transfer": "ПЕРЕВОД",
        "take": "ВЗЯТЬ ВЕСЬ СТОЛ",
        "pass": "БИТО — ЗАВЕРШИТЬ АТАКУ",
    }
    label = labels.get(action, action.upper())
    return f"{label} — {full_card_name(card).upper()}" if card is not None else label


def _next_action_guidance(state: GameState) -> str:
    """Tell the user exactly what opponent action must be entered next."""
    if state.finished:
        return "СЛЕДУЮЩЕЕ ДЕЙСТВИЕ: партия завершена."
    if state.phase == "defend" and state.defender == "opponent":
        transfer = "; «п карта» — перевод" if state.variant == "transfer" else ""
        return (
            "СЛЕДУЮЩЕЕ ДЕЙСТВИЕ: введите карту защиты соперника; «в» — он взял стол"
            f"{transfer}."
        )
    if state.phase == "attack" and state.attacker == "opponent":
        return "СЛЕДУЮЩЕЕ ДЕЙСТВИЕ: введите карту, которой соперник атакует."
    if state.phase == "after_defense" and state.attacker == "you":
        return "СЛЕДУЮЩЕЕ ДЕЙСТВИЕ: введите «бито», чтобы завершить атаку и перейти к добору."
    if state.phase == "after_defense" and state.attacker == "opponent":
        return "СЛЕДУЮЩЕЕ ДЕЙСТВИЕ: соперник может подкинуть карту или ввести «бито»."
    if state.current_player == "you":
        return "СЛЕДУЮЩЕЕ ДЕЙСТВИЕ: сейчас ваш ход; смотрите новую рекомендацию ENGINE."
    return "СЛЕДУЮЩЕЕ ДЕЙСТВИЕ: продолжайте вводить фактические ходы соперника."


def apply_engine_moves(state: GameState, draw_input=None, enabled: bool = True) -> int:
    """Automatically commit engine moves and keep the recommendation visible.

    A recommendation is logged before applying it, so the user can see which
    card/action the engine chose even though the game state is advanced
    automatically. Several defensive cards can be applied in sequence.
    """
    if not enabled:
        return 0

    applied = 0
    decision_log: list[str] = []
    while not state.finished and state.current_player == "you" and applied < 12:
        options = recommend(state)
        if not options:
            break
        best = max(options, key=lambda item: item.score)
        if best.action == "pass":
            recommendation_line = f"РЕКОМЕНДАЦИЯ ENGINE: {_recommendation_label(best.action, best.card)}."
            decision_log.append(recommendation_line)
            decision_log.append(best.explanation)
            decision_log.append("ТРЕБУЕТСЯ ВАШ ВВОД: напишите «бито», чтобы закончить атаку.")
            break
        if best.action == "attack":
            action = "attack"
            cards_text = str(best.card) if best.card else ""
            description = f"сыграл {best.card}"
        elif best.action == "defend":
            action = "defend"
            cards_text = str(best.card) if best.card else ""
            description = f"отбился картой {best.card}"
        elif best.action == "transfer":
            action = "transfer"
            cards_text = str(best.card) if best.card else ""
            description = f"перевёл картой {best.card}"
        elif best.action == "take":
            action = "take"
            cards_text = ""
            description = "взял весь стол"
        elif best.action == "pass":
            action = "pass"
            cards_text = ""
            description = "завершил атаку"
        else:
            break

        recommendation_line = f"РЕКОМЕНДАЦИЯ ENGINE: {_recommendation_label(best.action, best.card)}."
        before = (state.phase, state.attacker, len(state.table), len(state.your_hand), state.opponent_count, state.deck_count)
        apply_command(state, ParsedCommand("you", action, cards_text), draw_input=draw_input)
        decision_log.append(recommendation_line)
        decision_log.append(best.explanation)
        decision_log.append(f"ENGINE автоматически {description}.")
        after = (state.phase, state.attacker, len(state.table), len(state.your_hand), state.opponent_count, state.deck_count)
        applied += 1
        if after == before:
            break

    if decision_log:
        if not any(part.startswith("ТРЕБУЕТСЯ ВАШ ВВОД") for part in decision_log):
            decision_log.append(_next_action_guidance(state))
        state.last_message = "\n".join(part for part in decision_log if part)

    return applied


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")

    config = load_config()
    state = setup_game(config)
    clear_screen = config.getboolean("terminal", "clear_screen", fallback=True)
    auto_play = config.getboolean("engine", "auto_play_recommendation", fallback=True)
    apply_engine_moves(state, draw_input=make_draw_input(state), enabled=auto_play)
    _show_dashboard(state, clear_screen)

    while not state.finished:
        prompt = "\n" + _prompt_for_state(state)
        try:
            line = input(prompt)
        except (EOFError, KeyboardInterrupt):
            print("\nЗавершение работы.")
            return 0
        command = parse_turn_command(line, state)
        if command.action == "quit":
            print("Работа завершена.")
            return 0
        if command.action == "help":
            print(render_help())
            continue
        if command.action == "show":
            _show_dashboard(state, clear_screen)
            continue
        if command.action == "hint":
            _show_dashboard(state, clear_screen)
            continue
        if command.action == "shortcut_error_beaten":
            if state.phase == "defend" and state.defender == "opponent":
                print("Чтобы записать защиту соперника, укажите точную карту, например 9к. Без неё движок не сможет обновить скрытую руку.")
            else:
                print("«бито» доступно после открытой атаки: когда вы защищаетесь — это автозащита лучшей комбинацией и завершение раунда; после защиты — завершение раунда.")
            continue
        if command.action == "shortcut_error_v":
            print("«в» доступно только когда кто-то защищается и берёт открытый стол.")
            continue
        if command.action == "defend" and not command.cards_text:
            try:
                defender_name = "соперник" if state.current_player == "opponent" else "вы"
                response_card = input(f"Какая карта защиты у ({defender_name})? Например, кб: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nВвод отменён.")
                continue
            if not response_card:
                print("Защита не записана. Укажите точную карту, чтобы анализ оставался корректным.")
                continue
            command = type(command)(command.actor, "defend", response_card)
        try:
            draw_input = make_draw_input(state)
            apply_command(state, command, draw_input=draw_input)
            if not state.finished:
                apply_engine_moves(state, draw_input=draw_input, enabled=auto_play)
                if not state.finished:
                    _show_dashboard(state, clear_screen)
        except ValueError as exc:
            print(f"Ошибка хода: {exc}")

    print("\n" + "=" * 66)
    print("ПАРТИЯ ЗАВЕРШЕНА")
    print(state.last_message)
    print("=" * 66)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
