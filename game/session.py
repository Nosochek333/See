from __future__ import annotations

from dataclasses import dataclass

from .cards import Card, parse_card, parse_cards
from .rules import beats, can_throw, can_transfer
from .state import GameState, Player, TablePair


@dataclass(frozen=True, slots=True)
class ParsedCommand:
    actor: Player | None
    action: str
    cards_text: str


ALIASES = {
    "атака": "attack", "атакую": "attack", "подкинуть": "attack", "подкидываю": "attack",
    "защита": "defend", "бью": "defend", "отбиваюсь": "defend",
    "перевод": "transfer", "перевожу": "transfer", "п": "transfer",
    "беру": "take", "берет": "take", "взял": "take", "взять": "take", "взятькарты": "take",
    "в": "take", "б": "defend",
    "бито": "pass", "отбито": "pass", "пас": "pass", "пасую": "pass", "закончить": "pass",
    "карты": "show", "рука": "show", "подсказка": "hint", "совет": "hint",
    "помощь": "help", "выход": "quit", "стоп": "quit",
}


def parse_command(line: str) -> ParsedCommand:
    raw = line.strip().lower()
    if not raw:
        return ParsedCommand(None, "", "")
    parts = raw.split(maxsplit=2)
    actor: Player | None = None
    if parts[0] in ("я", "моя", "мой"):
        actor = "you"
        parts = parts[1:]
    elif parts[0] in ("соперник", "противник", "он", "она"):
        actor = "opponent"
        parts = parts[1:]
    if not parts:
        return ParsedCommand(actor, "", "")
    action = ALIASES.get(parts[0].replace(" ", ""), parts[0])
    cards_text = parts[1] if len(parts) > 1 else ""
    return ParsedCommand(actor, action, cards_text)


def parse_turn_command(line: str, state: GameState) -> ParsedCommand:
    """Resolve short card notation strictly from the current game phase.

    In ``attack`` and ``after_defense``, a bare card is played by the attacker.
    During ``defend``, card ownership disambiguates a defense from a throw-in:
    cards from our hand are our own play; cards outside our hand are the
    opponent's play. The rules engine then validates whether that play is legal.

    ``бито`` in ``after_defense`` closes the round. During your defense it is
    an explicit shortcut: the engine uses its cheapest complete defense and
    closes the round immediately.
    """
    raw = line.strip().lower()
    command = parse_command(line)
    if not raw or command.actor is not None:
        return command

    if raw in {"бито", "отбито", "б"}:
        if state.phase == "after_defense":
            return ParsedCommand(None, "pass", "")
        if state.phase == "defend" and state.defender == "you":
            return ParsedCommand(None, "auto_beat", "")
        return ParsedCommand(None, "shortcut_error_beaten", "")

    if raw in {"в", "беру", "взять", "взял"}:
        if state.phase == "defend":
            return ParsedCommand(None, "take", "")
        return ParsedCommand(None, "shortcut_error_v", "")

    if state.phase in ("attack", "after_defense"):
        try:
            parse_card(raw, state.deck_size)
        except ValueError:
            return command
        return ParsedCommand(state.attacker, "attack", raw)

    if state.phase == "defend":
        try:
            card = parse_card(raw, state.deck_size)
        except ValueError:
            return command

        # During a defense, the attacker may still throw in another card.
        # The card's ownership disambiguates a bare notation:
        # - a card in our hand is our defense (if we are the defender),
        #   or our throw-in (if the opponent is defending);
        # - a card not in our hand is the opponent's move.
        if state.defender == "you":
            if card in state.your_hand:
                return ParsedCommand("you", "defend", raw)
            return ParsedCommand("opponent", "attack", raw)

        if card in state.your_hand:
            return ParsedCommand("you", "attack", raw)
        return ParsedCommand("opponent", "defend", raw)

    return command


def _remove_opponent_card(state: GameState, card: Card) -> None:
    if state.opponent_count <= 0:
        raise ValueError("У соперника не осталось карт.")
    if card in state.opponent_known:
        state.opponent_known.remove(card)
    state.opponent_count -= 1


def _validate_opponent_play(state: GameState, card: Card) -> None:
    if card in state.your_hand or card in state.discard or card in state.table_cards:
        raise ValueError(f"Карта {card} уже известна в другой зоне и не может быть у соперника.")
    if card == state.trump_card and card not in state.opponent_known:
        raise ValueError("Открытый козырь ещё не был добран соперником: его нельзя разыграть раньше конца колоды.")


def _take_from_hand(state: GameState, actor: Player, card: Card) -> None:
    if actor == "you":
        if card not in state.your_hand:
            raise ValueError(f"Карты {card} нет в вашей руке.")
        state.your_hand.remove(card)
    else:
        _remove_opponent_card(state, card)
        state.opponent_played.append(card)


def _actor_must_be_current(state: GameState, actor: Player) -> None:
    if actor != state.current_player:
        expected = "вы" if state.current_player == "you" else "соперник"
        raise ValueError(f"Сейчас ходит {expected}, а не {('вы' if actor == 'you' else 'соперник')}.")


def _ensure_card_not_visible_elsewhere(state: GameState, card: Card) -> None:
    if card in state.your_hand or card in state.opponent_known or card in state.discard or card in state.table_cards:
        raise ValueError(f"Карта {card} уже находится в известной зоне. Проверьте ввод.")


def apply_command(state: GameState, command: ParsedCommand, draw_input=None) -> str:
    action = command.action
    if action in ("", "show", "hint", "help", "quit"):
        return action

    if action == "auto_beat":
        if state.phase != "defend" or state.defender != "you":
            raise ValueError("Автоматическое «бито» доступно только когда вы защищаетесь.")
        from engine.evaluator import best_defense_assignment

        open_pairs = [pair for pair in state.table if pair.defense is None]
        assignment = best_defense_assignment(state)
        if assignment is None:
            raise ValueError("Нельзя отбить все открытые карты. Введите «в», чтобы взять стол, либо укажите карту вручную.")
        if len(assignment) != len(open_pairs):
            raise ValueError("Не удалось построить полную защиту. Укажите карты защиты вручную.")
        for pair, card in zip(open_pairs, assignment):
            if card not in state.your_hand:
                raise ValueError("Внутренняя ошибка: выбранная карта защиты отсутствует в руке.")
            state.your_hand.remove(card)
            pair.defense = card
        auto_message = "Автозащита: " + ", ".join(str(card) for card in assignment) + ". "
        state.phase = "after_defense"
        # Once the user reports ``бито``, this means the attacker has stopped.
        result = apply_command(state, ParsedCommand(state.attacker, "pass", ""), draw_input=draw_input)
        state.last_message = auto_message + state.last_message
        return result

    actor = command.actor or state.current_player
    # The attacker may add cards while the defender is still deciding.
    # This is the one legal action that can belong to a non-current player.
    attacker_throw_during_defense = action in {"attack", "transfer"} and state.phase == "defend" and actor == state.attacker
    if not attacker_throw_during_defense:
        _actor_must_be_current(state, actor)

    if action == "attack":
        if state.phase not in ("attack", "defend", "after_defense"):
            raise ValueError("Сейчас нельзя атаковать: сначала нужно защититься или взять карты.")
        if state.phase == "defend" and actor != state.attacker:
            raise ValueError("Во время защиты подкидывать может только атакующий игрок.")
        if not command.cards_text:
            raise ValueError("Укажите карту: например, «я атака 9п».")
        cards = parse_cards(command.cards_text, state.deck_size)
        if len(cards) != 1:
            raise ValueError("За один раз вводится одна атакующая карта.")
        card = cards[0]
        if state.phase == "attack" and not state.table:
            pass
        elif not can_throw(card, state.table_cards):
            ranks_on_table = ", ".join(dict.fromkeys(str(table_card.rank) for table_card in state.table_cards)) or "нет"
            raise ValueError(
                f"Карту {card} нельзя подкинуть: на столе сейчас есть достоинства {ranks_on_table}. "
                "В подкидном дураке можно подкидывать только карты одного из этих достоинств."
            )
        if len(state.table) >= min(6, state.defender_hand_start):
            raise ValueError("Лимит подкидывания достигнут: больше карт, чем было у защищающегося в начале раунда, класть нельзя.")
        if actor == "opponent":
            _validate_opponent_play(state, card)
        _take_from_hand(state, actor, card)
        state.table.append(TablePair(attack=card))
        # If a throw-in happens while the defender is choosing a response,
        # keep the defend phase active and let the defender respond to every
        # still-open attack. Otherwise this begins the normal defense phase.
        if state.phase != "defend":
            state.phase = "defend"
        if attacker_throw_during_defense:
            state.last_message = f"{'Вы подкинули' if actor == 'you' else 'Соперник подкинул'} карту {card}. Защита продолжается."
        else:
            state.last_message = f"{'Вы атаковали' if actor == 'you' else 'Соперник атаковал'} картой {card}."
        return "ok"

    if action == "defend":
        if state.phase != "defend":
            raise ValueError("Сейчас нет открытой атаки для защиты.")
        if not command.cards_text:
            raise ValueError("Укажите карту защиты: например, «я защита 10п».")
        cards = parse_cards(command.cards_text, state.deck_size)
        if len(cards) != 1:
            raise ValueError("За один раз вводится одна карта защиты.")
        pair = state.open_pair
        if pair is None:
            raise ValueError("На столе нет неотбитой карты.")
        card = cards[0]
        if not beats(card, pair.attack, state.trump_card.suit, state.deck_size):
            raise ValueError(f"{card} не бьёт {pair.attack}.")
        if actor == "opponent":
            _validate_opponent_play(state, card)
        _take_from_hand(state, actor, card)
        pair.defense = card
        state.phase = "defend" if state.open_pair is not None else "after_defense"
        state.last_message = f"{'Вы отбились' if actor == 'you' else 'Соперник отбился'} картой {card}."
        return "ok"

    if action == "transfer":
        if state.variant != "transfer":
            raise ValueError("Перевод недоступен в подкидном режиме.")
        if state.phase != "defend":
            raise ValueError("Перевод возможен только в ответ на атаку, когда вы защищаетесь. Сейчас ход атакующего: введите карту без «п».")
        if not command.cards_text:
            raise ValueError("Укажите карту для перевода, например «п 8б».")
        cards = parse_cards(command.cards_text, state.deck_size)
        if len(cards) != 1 or not can_transfer(cards[0], state.table_cards):
            raise ValueError("Для перевода нужна одна карта того же достоинства, что хотя бы одна карта на столе.")
        old_attacker = state.attacker
        required_cards = len(state.table) + 1
        available_cards = state.hand_count(old_attacker)
        if available_cards < required_cards:
            raise ValueError(
                f"Перевод невозможен: у нового защищающегося недостаточно карт "
                f"({available_cards} в руке, после перевода требуется минимум {required_cards})."
            )
        card = cards[0]
        if actor == "opponent":
            _validate_opponent_play(state, card)
        _take_from_hand(state, actor, card)
        state.table.append(TablePair(attack=card))
        state.attacker = actor
        state.defender_hand_start = state.hand_count(old_attacker)
        state.phase = "defend"
        state.last_message = f"{'Вы перевели' if actor == 'you' else 'Соперник перевёл'} атаку картой {card}. Теперь защищается {'вы' if old_attacker == 'you' else 'соперник'}."
        return "ok"

    if action == "take":
        if state.phase != "defend":
            raise ValueError("Брать карты можно только во время защиты.")
        cards_to_take = list(state.table_cards)
        if actor == "you":
            state.your_hand.extend(cards_to_take)
        else:
            state.opponent_known.extend(cards_to_take)
            state.opponent_count += len(cards_to_take)
        old_attacker, old_defender = state.attacker, state.defender
        state.table.clear()
        number = len(cards_to_take)
        if number % 100 not in range(11, 15) and number % 10 == 1:
            word = "карту"
        elif number % 100 not in range(11, 15) and number % 10 in (2, 3, 4):
            word = "карты"
        else:
            word = "карт"
        state.last_message = f"{'Вы взяли' if actor == 'you' else 'Соперник взял'} {number} {word} со стола."
        _finish_round(state, next_attacker=old_attacker, draw_order=(old_attacker, old_defender), draw_input=draw_input)
        return "ok"

    if action == "pass":
        if state.phase != "after_defense" or not state.all_table_defended:
            raise ValueError("Пас возможен только после того, как все атакующие карты отбиты.")
        old_attacker, old_defender = state.attacker, state.defender
        for card in state.table_cards:
            state.discard.add(card)
        state.table.clear()
        state.last_message = "Атака успешно отбита. Карты отправлены в сброс."
        _finish_round(state, next_attacker=old_defender, draw_order=(old_attacker, old_defender), draw_input=draw_input)
        return "ok"

    raise ValueError("Неизвестная команда. Напишите «помощь».")


def _finish_round(state: GameState, next_attacker: Player, draw_order: tuple[Player, Player], draw_input=None) -> None:
    for player in draw_order:
        current_count = state.hand_count(player)
        needed = max(0, 6 - current_count)
        draw_count = min(needed, state.deck_count)
        if draw_count <= 0:
            continue

        taking_last_card = draw_count == state.deck_count and state.deck_count > 0
        trump_still_in_pack = (
            state.trump_card not in state.your_hand
            and state.trump_card not in state.opponent_known
            and state.trump_card not in state.discard
            and state.trump_card not in state.table_cards
        )

        if player == "you":
            next_name = "ВЫ" if next_attacker == "you" else "СОПЕРНИК"
            print(f"\nРАУНД ЗАВЕРШЁН · СЛЕДУЮЩИМ АТАКУЕТ: {next_name}")
            drawn: list[Card] = []
            if draw_input is not None:
                drawn = draw_input(draw_count, taking_last_card and trump_still_in_pack)
            if len(drawn) != draw_count:
                raise ValueError(f"Нужно ввести ровно {draw_count} карт добора.")
            for card in drawn:
                _ensure_card_not_visible_elsewhere(state, card)
            if taking_last_card and trump_still_in_pack and state.trump_card not in drawn:
                raise ValueError(f"Вы забираете последнюю карту колоды: открытый козырь {state.trump_card} тоже должен быть среди добранных карт.")
            state.your_hand.extend(drawn)
            print("\nДобор: " + (" ".join(map(str, drawn)) if drawn else "—"))
            print(f"ВАША РУКА СЕЙЧАС ({len(state.your_hand)}): " + " ".join(map(str, state.your_hand)))
        else:
            if taking_last_card and trump_still_in_pack:
                state.opponent_known.append(state.trump_card)
            state.opponent_count += draw_count

        state.deck_count -= draw_count

    state.attacker = next_attacker
    state.phase = "attack"
    state.defender_hand_start = state.hand_count(state.defender)
    state.round_number += 1

    if next_attacker == "you":
        state.last_message += " Следующий ход — ваша атака: движок автоматически выполнит рекомендованную карту."
    else:
        state.last_message += " Следующий ход — атака соперника: введите карту, которой он сходит."

    if state.deck_count == 0:
        if not state.your_hand and state.opponent_count > 0:
            state.finished = True
            state.last_message += " Вы вышли из игры: победа!"
        elif state.opponent_count == 0 and state.your_hand:
            state.finished = True
            state.last_message += " Соперник вышел из игры: вы проиграли."
        elif not state.your_hand and state.opponent_count == 0:
            state.finished = True
            state.last_message += " У обоих закончились карты одновременно: ничья."
