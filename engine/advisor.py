from __future__ import annotations

from dataclasses import dataclass, field
import ctypes
import logging
from typing import Any, Iterable

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk

from game.cards import Card, full_card_name
from game.session import ParsedCommand, apply_command
from game.state import GameState, TablePair
from .evaluator import forecast_opponent_move, recommend


logger = logging.getLogger("card_screen_vision.advisor")

VISION_RANK_TO_DURAK = {
    "A": "т", "J": "в", "Q": "д", "K": "к",
    "Т": "т", "В": "в", "Д": "д", "К": "к",
}
VISION_SUIT_TO_DURAK = {
    "S": "п", "H": "ч", "D": "б", "C": "к",
}


@dataclass(frozen=True)
class CardObservation:
    card: Card
    confidence: float
    bbox: tuple[int, int, int, int]
    anchor: tuple[float, float] | None = None


@dataclass
class VisionObservation:
    width: int = 0
    height: int = 0
    hand: list[CardObservation] = field(default_factory=list)
    table: list[CardObservation] = field(default_factory=list)
    trump_suit: str | None = None
    trump_rank: str | None = None
    trump_confidence: float = 0.0
    opponent_count: int | None = None
    opponent_count_confidence: float = 0.0
    game_prompt: str | None = None
    game_prompt_confidence: float = 0.0
    take_available: bool = False
    frame_sequence: int = 0
    warnings: list[str] = field(default_factory=list)


def _rank_to_engine(value: str) -> str | None:
    rank = str(value).strip().upper()
    if rank in VISION_RANK_TO_DURAK:
        return VISION_RANK_TO_DURAK[rank]
    if rank in {"2", "3", "4", "5", "6", "7", "8", "9", "10"}:
        return rank
    return None


def _suit_to_engine(value: str) -> str | None:
    return VISION_SUIT_TO_DURAK.get(str(value).strip().upper())


def observation_card(rank: str, suit: str) -> Card | None:
    engine_rank = _rank_to_engine(rank)
    engine_suit = _suit_to_engine(suit)
    if not engine_rank or not engine_suit:
        return None
    return Card(engine_rank, engine_suit)


def detect_opponent_card_count(frame: np.ndarray, templates) -> tuple[int | None, float]:
    """Read the small white card-count digit from the opponent's green nameplate."""
    if frame is None or frame.size == 0:
        return None, 0.0
    height, width = frame.shape[:2]
    # The Yandex table places the count inside the lower green half of the
    # opponent nameplate near the horizontal centre of a 16:9 game viewport.
    # The digit "5" is immediately to the LEFT of the word "КАРТ".
    # Keep the crop tightly on that glyph; the previous wider crop included
    # the K/A letters and the classifier occasionally returned "10".
    x1, x2 = int(width * 0.394), int(width * 0.414)
    y1, y2 = int(height * 0.274), int(height * 0.309)
    crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
    if crop.size == 0:
        return None, 0.0

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white = (
        (hsv[:, :, 2] >= 165)
        & (hsv[:, :, 1] <= 150)
    ).astype(np.uint8) * 255
    white = cv2.morphologyEx(
        white, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 3)),
    )
    count, _labels, stats, _centres = cv2.connectedComponentsWithStats(white, 8)
    candidates: list[tuple[int, int, int, int, int]] = []
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        if area < 5 or w < 2 or h < 5:
            continue
        if w > crop.shape[1] * 0.85 or h > crop.shape[0] * 0.95:
            continue
        candidates.append((area, x, y, w, h))
    if not candidates:
        return None, 0.0

    # Select the largest isolated glyph, not the adjacent "КАРТ" label.
    candidates.sort(key=lambda item: item[0], reverse=True)
    _area, x, y, w, h = candidates[0]
    pad = 3
    x1c, y1c = max(0, x - pad), max(0, y - pad)
    x2c = min(crop.shape[1], x + w + pad)
    y2c = min(crop.shape[0], y + h + pad)
    glyph = crop[y1c:y2c, x1c:x2c]
    # The number is rendered in a bold sans-serif UI font and may be too small
    # at native resolution. Upscale with a smooth interpolator before HOG.
    glyph = cv2.resize(glyph, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    try:
        rank, confidence = templates.classify_rank(glyph)
    except Exception:
        logger.debug("Не удалось распознать число карт соперника", exc_info=True)
        return None, 0.0
    if rank.isdigit():
        number = int(rank)
        if 0 <= number <= 36 and confidence >= 0.48:
            return number, float(confidence)

    # Durak.click in the current dark-table layout does not print the opponent
    # count beside the name. Count the exposed top corners of the overlapping
    # card backs instead. Their bright gray checkerboard borders form separate
    # peaks across a narrow horizontal projection.
    fan_x1, fan_x2 = int(width * 0.40), int(width * 0.55)
    fan_y1, fan_y2 = int(height * 0.18), int(height * 0.26)
    fan = frame[fan_y1:fan_y2, fan_x1:fan_x2]
    if fan.size:
        gray_fan = cv2.cvtColor(fan, cv2.COLOR_BGR2GRAY)
        top_band = gray_fan[:max(1, int(gray_fan.shape[0] * 0.65)), :]
        projection = np.count_nonzero(top_band >= 45, axis=0).astype(np.float32)
        smooth = cv2.GaussianBlur(
            projection.reshape(1, -1), (1, 3), 0
        ).reshape(-1)
        min_distance = max(4, int(round(width / 1919.0 * 6)))
        candidates = [
            (float(smooth[index]), index)
            for index in range(1, len(smooth) - 1)
            if smooth[index] >= smooth[index - 1]
            and smooth[index] > smooth[index + 1]
            and smooth[index] >= max(4.0, top_band.shape[0] * 0.07)
        ]
        selected: list[tuple[float, int]] = []
        for strength, position in sorted(candidates, reverse=True):
            if all(abs(position - old_position) >= min_distance
                   for _old_strength, old_position in selected):
                selected.append((strength, position))
        fan_count = len(selected)
        if 2 <= fan_count <= 12:
            weakest_peak = min(strength for strength, _position in selected)
            fan_confidence = min(0.82, 0.50 + weakest_peak / 45.0)
            return fan_count, float(fan_confidence)

    return None, float(confidence)


def extract_vision_observation(result, templates=None) -> VisionObservation:
    """Separate the player's hand, visible table cards and exposed trump from a frame."""
    frame = getattr(result, "frame", None)
    if frame is None or getattr(frame, "size", 0) == 0:
        return VisionObservation()
    height, width = frame.shape[:2]
    observation = VisionObservation(
        width=width,
        height=height,
        frame_sequence=int(getattr(result, "frame_sequence", 0) or 0),
    )
    hand_candidates: list[CardObservation] = []
    table_candidates: list[CardObservation] = []

    for detection in getattr(result, "detections", []) or []:
        card = observation_card(detection.rank, detection.suit)
        if card is None:
            continue
        confidence = float(detection.confidence)
        bbox = tuple(int(value) for value in detection.bbox)
        anchor = detection.anchor
        item = CardObservation(card, confidence, bbox, anchor)
        zone = str(getattr(detection, "zone", "unknown") or "unknown")
        if zone == "hand":
            hand_candidates.append(item)
        elif zone == "table":
            table_candidates.append(item)
        elif zone == "unknown":
            # Backward compatibility for integrations without zone metadata.
            if anchor is not None and float(anchor[1]) >= height * 0.66:
                hand_candidates.append(item)
            elif anchor is None:
                centre_y = (bbox[1] + bbox[3]) * 0.5
                if height * 0.20 <= centre_y <= height * 0.68:
                    table_candidates.append(item)

    def unique_best(items: Iterable[CardObservation]) -> list[CardObservation]:
        best: dict[Card, CardObservation] = {}
        for item in items:
            old = best.get(item.card)
            if old is None or item.confidence > old.confidence:
                best[item.card] = item
        return sorted(best.values(), key=lambda item: (
            item.anchor[0] if item.anchor is not None else (item.bbox[0] + item.bbox[2]) / 2
        ))

    observation.hand = unique_best(hand_candidates)[:6]
    observation.table = unique_best(table_candidates)

    diagnostics = getattr(result, "diagnostics", {}) or {}
    ui_state = diagnostics.get("game_ui", {}) or {}
    observation.game_prompt = (
        ui_state.get("prompt")
        if ui_state.get("prompt") in {"your_turn", "defend"}
        else None
    )
    observation.game_prompt_confidence = float(ui_state.get("confidence", 0.0) or 0.0)
    observation.take_available = bool(ui_state.get("take_available", False))
    if observation.game_prompt == "your_turn":
        observation.warnings.append("Подсказка интерфейса: «Ваш ход!» (зелёный сигнал).")
    elif observation.game_prompt == "defend":
        observation.warnings.append("Подсказка интерфейса: «Бейтесь!» (красный сигнал).")
    if observation.take_available:
        observation.warnings.append("На экране доступна кнопка «Беру».")
    trump = diagnostics.get("trump", {}) or {}
    observation.trump_suit = _suit_to_engine(trump.get("suit") or "")
    observation.trump_rank = _rank_to_engine(trump.get("rank") or "")
    observation.trump_confidence = min(
        float(trump.get("confidence", 0.0) or 0.0),
        float(trump.get("rank_confidence", trump.get("confidence", 0.0)) or 0.0),
    )
    if not observation.trump_suit:
        observation.warnings.append("Масть открытого козыря пока не распознана.")
    elif not observation.trump_rank:
        observation.warnings.append("Масть козыря распознана, но достоинство ещё нужно подтвердить.")

    if templates is not None:
        count, confidence = detect_opponent_card_count(frame, templates)
        observation.opponent_count = count
        observation.opponent_count_confidence = confidence
    if observation.opponent_count is None:
        observation.warnings.append("Число карт соперника не распознано автоматически.")
    if not observation.hand:
        observation.warnings.append("Карты руки пока не распознаны.")
    elif len(observation.hand) < 6:
        observation.warnings.append(
            f"В руке распознано {len(observation.hand)} из 6 карт. Проверьте веер перед расчётом хода."
        )
    return observation


class DurakAdvisorController:
    """Bridge between the visual card stream and the original Durak rules engine.

    This helper never clicks the game or plays a card. It only tracks clear
    visual events, updates the engine's public position and produces advice.
    Ambiguous round endings remain manual confirmations in the panel.
    """

    def __init__(self) -> None:
        self.state: GameState | None = None
        self.observation = VisionObservation()
        self.status = "Ожидаю распознавания игрового стола."
        self.last_recommendations = []
        self._last_processed_sequence = -1
        self._manual_deck_count = False
        self._last_hand: set[Card] = set()
        self._last_table: set[Card] = set()
        self._awaiting_table_clear = False

    def update_observation(self, observation: VisionObservation) -> None:
        self.observation = observation
        if observation.frame_sequence == self._last_processed_sequence:
            return
        self._last_processed_sequence = observation.frame_sequence
        if self.state is None:
            self.status = "Ожидаю распознавания руки, козыря и карт соперника."
            return
        self._reconcile_live_changes()
        self._sync_turn_from_ui()
        # The number printed on the UI is the post-action count. Apply it after
        # reconstructing visible plays, otherwise the same card would be
        # subtracted once by the rules engine and a second time by the OCR.
        if (
            observation.opponent_count is not None
            and observation.opponent_count_confidence >= 0.52
        ):
            self.state.opponent_count = max(
                0, min(self.state.deck_size, observation.opponent_count)
            )
            if not self._manual_deck_count:
                self.state.deck_count = max(
                    0,
                    self.state.deck_size - len(self.state.your_hand)
                    - self.state.opponent_count - len(self.state.table_cards)
                    - len(self.state.discard),
                )
            self.recalculate()

    def initialize(
        self,
        *,
        deck_size: int = 36,
        deck_count: int | None = None,
        variant: str = "transfer",
        attacker: str = "auto",
        trump_rank: str | None = None,
        opponent_count: int | None = None,
    ) -> GameState:
        hand = [item.card for item in self.observation.hand]
        table = [item.card for item in self.observation.table]
        trump_suit = self.observation.trump_suit
        # Live recognition always wins; optional arguments remain only for
        # compatibility with engine-level tests and integrations.
        rank = self.observation.trump_rank or _rank_to_engine(trump_rank)
        opponent_count = (
            self.observation.opponent_count
            if self.observation.opponent_count is not None else opponent_count
        )
        if not hand:
            raise ValueError("Не вижу вашу руку. Убедитесь, что веер находится в кадре.")
        if len(hand) != len(set(hand)):
            raise ValueError("В распознанной руке обнаружены повторяющиеся карты.")
        if not trump_suit:
            raise ValueError("Не распознана масть открытого козыря.")
        if not rank:
            raise ValueError("Не удалось распознать достоинство открытого козыря.")
        if opponent_count is None:
            raise ValueError("Не удалось автоматически определить количество карт соперника.")
        if not 0 <= opponent_count <= 36:
            raise ValueError("Распознанное количество карт соперника вне диапазона 0–36.")

        trump_card = Card(rank, trump_suit)
        if trump_card in hand:
            raise ValueError("Открытый козырь не может одновременно находиться в вашей руке.")
        if trump_card in table:
            raise ValueError("Открытый козырь уже отмечен на столе; проверьте его распознавание.")

        if attacker == "auto":
            # The new web client exposes the current action as a central prompt.
            # Use it only when the prompt clearly distinguishes an opening turn
            # from a defense; otherwise retain the original table-based fallback.
            if table and (
                self.observation.game_prompt == "defend"
                or self.observation.take_available
            ):
                attacker = "opponent"
            elif not table and self.observation.game_prompt == "your_turn":
                attacker = "you"
            else:
                attacker = "opponent" if table else "you"
        if attacker not in {"you", "opponent"}:
            raise ValueError("Неизвестный атакующий игрок.")

        visible_table = set(table)
        self._manual_deck_count = deck_count is not None
        inferred_deck_count = max(
            0, deck_size - len(hand) - opponent_count - len(visible_table)
        )
        if deck_count is None:
            deck_count = inferred_deck_count
            self.status = (
                "Позиция загружена; остаток колоды оценён без учёта неизвестного сброса."
            )
        if not 0 <= deck_count <= deck_size:
            raise ValueError(f"Количество карт в колоде должно быть от 0 до {deck_size}.")
        self.state = GameState(
            deck_size=deck_size,
            variant=variant,
            your_hand=list(hand),
            opponent_count=opponent_count,
            trump_card=trump_card,
            attacker=attacker,
            deck_count=deck_count,
            defender_hand_start=(
                len(hand) if attacker == "opponent" else opponent_count
            ),
        )
        if table:
            self.state.table = [TablePair(attack=card) for card in table]
            self.state.phase = "defend"
        else:
            self.state.phase = "attack"
        self._last_hand = set(hand)
        self._last_table = visible_table
        self.status = "Позиция загружена. Движок анализирует лучший ход."
        self.recalculate()
        return self.state

    def _position_key(self) -> tuple[Any, ...] | None:
        state = self.state
        if state is None:
            return None
        return (
            state.deck_size, state.variant, tuple(sorted(map(str, state.your_hand))),
            state.opponent_count, str(state.trump_card), state.attacker,
            state.deck_count, tuple(sorted(map(str, state.opponent_known))),
            tuple(sorted(map(str, state.opponent_played))),
            tuple(sorted(map(str, state.discard))),
            tuple((str(pair.attack), str(pair.defense) if pair.defense else None) for pair in state.table),
            state.phase, state.defender_hand_start, state.finished,
        )

    def recalculate(self) -> list:
        if self.state is None:
            self.last_recommendations = []
            self._cached_position_key = None
            return self.last_recommendations
        position_key = self._position_key()
        if position_key == getattr(self, "_cached_position_key", None):
            return self.last_recommendations
        try:
            self.last_recommendations = recommend(self.state)
            self.status = (
                "Расчёт обновлён."
                if self.state.current_player == "you"
                else "Ожидается ход соперника."
            )
        except Exception as exc:
            logger.exception("Ошибка расчёта позиции")
            self.last_recommendations = []
            self.status = f"Ошибка расчёта: {exc}"
        self._cached_position_key = position_key
        return self.last_recommendations

    def _sync_turn_from_ui(self) -> None:
        """Apply only unambiguous Durak.click turn prompts to the two-player model."""
        state = self.state
        if state is None or self._awaiting_table_clear:
            return

        prompt = self.observation.game_prompt
        take_available = self.observation.take_available
        expected_attacker = None
        expected_phase = None

        if state.table and (prompt == "defend" or take_available):
            expected_attacker = "opponent"
            expected_phase = "defend"
        elif not state.table and prompt == "your_turn":
            expected_attacker = "you"
            expected_phase = "attack"

        if expected_attacker is None:
            return
        if state.attacker == expected_attacker and state.phase == expected_phase:
            return

        state.attacker = expected_attacker
        state.phase = expected_phase
        state.defender_hand_start = state.hand_count(state.defender)
        self.status = (
            "Роль хода уточнена по подсказке интерфейса: "
            + ("нужно защищаться." if expected_attacker == "opponent" else "ваша атака.")
        )
        self._cached_position_key = None
        self.recalculate()

    def _reconcile_live_changes(self) -> None:
        state = self.state
        if state is None:
            return
        observed_hand = {item.card for item in self.observation.hand}
        observed_table = {item.card for item in self.observation.table}

        # After Bito/take, the table can remain visible for a few captured
        # frames. Do not replay those stale cards as a new attack/transfer.
        if self._awaiting_table_clear:
            if observed_table:
                additions = observed_hand - set(state.your_hand)
                known = (
                    set(state.your_hand) | set(state.table_cards) | set(state.discard)
                    | set(state.opponent_known) | set(state.opponent_played)
                )
                if additions:
                    state.your_hand.extend(card for card in sorted(additions, key=str) if card not in known)
                self._last_hand = observed_hand
                self._last_table = observed_table
                return
            self._awaiting_table_clear = False

        removed_from_hand = set(state.your_hand) - observed_hand
        new_table_items = [
            item for item in self.observation.table
            if item.card not in set(state.table_cards)
        ]
        new_table_cards = {item.card for item in new_table_items}

        # If a card disappears from our hand and appears face-up at once, it is
        # our play. Match by identity first; don't assume only one card changed.
        own_visible = [item for item in new_table_items if item.card in removed_from_hand]
        for item in sorted(own_visible, key=lambda value: value.bbox[0]):
            card = item.card
            if state.current_player != "you":
                continue
            action = "attack"
            if state.phase == "defend" and state.defender == "you":
                action = (
                    "transfer"
                    if state.variant == "transfer"
                    and any(card.rank == table_card.rank for table_card in state.table_cards)
                    else "defend"
                )
            self._apply_visible_action("you", action, card)

        # Re-evaluate the pending difference after own plays have been applied.
        state_table = set(state.table_cards)
        opponent_items = [
            item for item in new_table_items
            if item.card not in state.your_hand and item.card not in state_table
        ]
        opponent_items.sort(key=lambda value: value.bbox[0])

        # An opponent that is currently defending can transfer instead of
        # covering. Detect the same-rank card first, before a batch of table
        # deltas can change the phase and confuse the remaining event.
        transfer_item = None
        if (
            state.phase == "defend"
            and state.defender == "opponent"
            and state.variant == "transfer"
            and state.hand_count(state.attacker) >= len(state.table) + 1
        ):
            table_ranks = {card.rank for card in state.table_cards}
            transfer_item = next(
                (item for item in opponent_items if item.card.rank in table_ranks),
                None,
            )
        if transfer_item is not None:
            self._apply_visible_action("opponent", "transfer", transfer_item.card)
            opponent_items = [item for item in opponent_items if item is not transfer_item]

        for item in opponent_items:
            card = item.card
            if card in state.your_hand or card in state.table_cards:
                continue
            # If the opponent is attacking, a newly visible card is an attack
            # or throw-in. If the opponent is defending, it must be a cover.
            if state.phase == "defend" and state.defender == "opponent":
                action = "defend"
            elif state.attacker == "opponent" and state.phase in {"attack", "defend", "after_defense"}:
                action = "attack"
            else:
                continue
            self._apply_visible_action("opponent", action, card)

        # Cards newly appearing in our hand usually represent a draw or taking
        # the table. Reconcile only cards absent from every known game zone.
        current_known = (
            set(state.your_hand) | set(state.table_cards) | set(state.discard)
            | set(state.opponent_known) | set(state.opponent_played)
        )
        additions = observed_hand - set(state.your_hand)
        if additions:
            state.your_hand.extend(sorted(
                (card for card in additions if card not in current_known), key=str
            ))

        # A disappeared table is not automatically classified as Bito or pickup:
        # the button/visible hand delta confirms which of those two outcomes occurred.
        if state.table and not observed_table:
            self.status = "Стол исчез. Подтвердите «Бито» или «Взял стол» в панели."
        self._last_hand = observed_hand
        self._last_table = observed_table
        if not self._manual_deck_count:
            state.deck_count = max(
                0,
                state.deck_size - len(state.your_hand) - state.opponent_count
                - len(state.table_cards) - len(state.discard),
            )
        self.recalculate()

    def _apply_visible_action(self, actor: str, action: str, card: Card) -> None:
        if self.state is None:
            return
        try:
            apply_command(
                self.state,
                ParsedCommand(actor, action, str(card)),
                draw_input=lambda count, _must_include: [],
            )
            self.status = f"Зафиксировано: {'вы' if actor == 'you' else 'соперник'} — {card}."
        except ValueError as exc:
            self.status = f"Нужна проверка хода {card}: {exc}"
            logger.info("Визуальный ход не применён: %s", exc)
        self.recalculate()

    def confirm_pass(self) -> None:
        if self.state is None:
            return
        state = self.state
        if state.phase not in {"defend", "after_defense"} or not state.all_table_defended:
            self.status = "«Бито» возможно только после того, как все атаки закрыты."
            return
        state.phase = "after_defense"
        # Apply the legal round-ending state change without asking the console
        # for cards. The live hand tracker supplies any cards drawn on screen.
        old_attacker, old_defender = state.attacker, state.defender
        state.discard.update(state.table_cards)
        state.table.clear()
        state.attacker = old_defender
        state.phase = "attack"
        state.defender_hand_start = state.hand_count(state.defender)
        state.round_number += 1
        self._awaiting_table_clear = True
        self._last_table = set(self.observation.table)
        self.status = f"Подтверждено «бито». Следующий атакующий: {state.attacker}."
        self.recalculate()

    def confirm_take(self, actor: str) -> None:
        if self.state is None:
            return
        state = self.state
        if state.phase != "defend":
            self.status = "Взять стол можно только во время защиты."
            return
        cards = state.table_cards[:]
        state.table.clear()
        if actor == "you":
            state.your_hand.extend(card for card in cards if card not in state.your_hand)
            state.attacker = "opponent"
        else:
            state.opponent_count += len(cards)
            state.attacker = "you"
        state.phase = "attack"
        state.round_number += 1
        state.defender_hand_start = state.hand_count(state.defender)
        self._awaiting_table_clear = True
        self._last_table = set(self.observation.table)
        self.status = f"{'Вы' if actor == 'you' else 'Соперник'} взял стол."
        self.recalculate()

    def reset(self) -> None:
        self.state = None
        self._cached_position_key = None
        self._manual_deck_count = False
        self._last_hand.clear()
        self._last_table.clear()
        self._awaiting_table_clear = False
        self.status = "Позиция сброшена. Наблюдение продолжается."
        self.last_recommendations = []


class DurakAdvisorPanel:
    """Compact interactive helper window pinned to the left of the desktop."""

    def __init__(self, overlay_root: tk.Misc, templates) -> None:
        self.controller = DurakAdvisorController()
        self.templates = templates
        self.latest_result = None
        self.latest_observation = VisionObservation()
        self._last_sequence = -1
        self.window = tk.Toplevel(overlay_root)
        self.window.title("Durak AI — лучший ход")
        self.window.geometry("390x790+8+70")
        self.window.minsize(340, 620)
        self.window.attributes("-topmost", True)
        self.window.attributes("-alpha", 0.94)
        self.window.configure(bg="#101820")
        self.window.protocol("WM_DELETE_WINDOW", self.hide)
        try:
            # The adviser must not be captured and recognized as part of the game.
            user32 = ctypes.windll.user32
            hwnd = self.window.winfo_id()
            if not user32.SetWindowDisplayAffinity(hwnd, 0x00000011):
                logger.warning(
                    "Windows не смогла исключить панель Durak AI из захвата (код %d)",
                    ctypes.get_last_error(),
                )
        except Exception:
            logger.warning("Не удалось исключить панель Durak AI из захвата.", exc_info=True)
        self._build()
        self._accent_phase = 0
        self.window.after(180, self._animate_accent)

    def _animate_accent(self) -> None:
        """Subtle pulse on the recommendation card; never blocks vision updates."""
        try:
            if not self.window.winfo_exists():
                return
            palette = ("#1e8e70", "#2dbf91", "#48e0ad", "#2dbf91")
            color = palette[self._accent_phase % len(palette)]
            self._accent_phase += 1
            if hasattr(self, "best_frame"):
                self.best_frame.configure(highlightbackground=color)
            if hasattr(self, "best_label"):
                self.best_label.configure(fg=color)
            self.window.after(420, self._animate_accent)
        except tk.TclError:
            return

    @staticmethod
    def _bind_button_hover(button, normal: str, hover: str) -> None:
        button.configure(cursor="hand2")
        button.bind("<Enter>", lambda _event: button.configure(bg=hover))
        button.bind("<Leave>", lambda _event: button.configure(bg=normal))

    def _build(self) -> None:
        bg = "#0b1220"
        card_bg = "#142333"
        accent = "#42e6ad"
        text = "#f3f8fc"
        muted = "#9bb0c2"

        header = tk.Frame(self.window, bg=bg)
        header.pack(fill="x", padx=12, pady=(12, 4))
        tk.Label(
            header, text="✦ DURAK AI", bg=bg, fg=accent,
            font=("Segoe UI", 19, "bold"),
        ).pack(anchor="w")
        tk.Label(
            header, text="Зрение + вероятностный расчёт", bg=bg, fg=muted,
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        self.status_var = tk.StringVar(value=self.controller.status)
        tk.Label(
            self.window, textvariable=self.status_var, bg=card_bg, fg=text,
            justify="left", wraplength=348, anchor="w", padx=9, pady=8,
        ).pack(fill="x", padx=12, pady=7)

        self.hand_var = tk.StringVar(value="—")
        self.table_var = tk.StringVar(value="—")
        self.trump_var = tk.StringVar(value="—")
        self.opponent_var = tk.StringVar(value="—")
        self.stock_var = tk.StringVar(value="—")
        for title, variable in (
            ("ВАША РУКА", self.hand_var),
            ("СТОЛ", self.table_var),
            ("КОЗЫРЬ", self.trump_var),
            ("КАРТЫ СОПЕРНИКА", self.opponent_var),
            ("КОЛОДА", self.stock_var),
        ):
            frame = tk.Frame(self.window, bg=card_bg)
            frame.pack(fill="x", padx=12, pady=3)
            tk.Label(
                frame, text=title, bg=card_bg, fg=muted,
                font=("Segoe UI", 8, "bold"),
            ).pack(anchor="w", padx=8, pady=(5, 0))
            tk.Label(
                frame, textvariable=variable, bg=card_bg, fg=text,
                justify="left", anchor="w", wraplength=348,
                font=("Segoe UI", 10, "bold"), padx=8, pady=4,
            ).pack(fill="x")

        settings = tk.LabelFrame(
            self.window, text="Настройка позиции", bg=bg, fg=muted,
            font=("Segoe UI", 9, "bold"), bd=1, relief="groove",
        )
        settings.pack(fill="x", padx=12, pady=7)

        self.deck_size_var = tk.StringVar(value="36")
        self.deck_count_var = tk.StringVar(value="")
        self.variant_var = tk.StringVar(value="transfer")
        self.attacker_var = tk.StringVar(value="auto")

        tk.Label(
            settings,
            text="Козырь и карты соперника определяются автоматически.",
            bg=bg, fg=muted, justify="left", wraplength=330,
        ).pack(fill="x", padx=7, pady=5)

        row = tk.Frame(settings, bg=bg)
        row.pack(fill="x", padx=7, pady=4)
        tk.Label(row, text="Колода / режим", bg=bg, fg=text).pack(side="left")
        ttk.Combobox(
            row, textvariable=self.deck_size_var, values=("24", "36", "52"),
            width=5, state="readonly",
        ).pack(side="right")
        ttk.Combobox(
            row, textvariable=self.variant_var,
            values=("transfer", "throw"), width=9, state="readonly",
        ).pack(side="right", padx=5)

        row = tk.Frame(settings, bg=bg)
        row.pack(fill="x", padx=7, pady=4)
        tk.Label(row, text="Карт в колоде (необязательно)", bg=bg, fg=text).pack(side="left")
        tk.Entry(
            row, textvariable=self.deck_count_var, width=6,
            bg="#263640", fg=text, insertbackground=text,
            relief="flat", justify="center",
        ).pack(side="right")

        row = tk.Frame(settings, bg=bg)
        row.pack(fill="x", padx=7, pady=4)
        tk.Label(row, text="Кто атакует", bg=bg, fg=text).pack(side="left")
        ttk.Combobox(
            row, textvariable=self.attacker_var,
            values=("auto", "opponent", "you"), width=12, state="readonly",
        ).pack(side="right")

        actions = tk.Frame(self.window, bg=bg)
        actions.pack(fill="x", padx=12, pady=4)
        create_button = tk.Button(
            actions, text="СФОРМИРОВАТЬ ПОЗИЦИЮ",
            command=self.initialize, bg="#16865e", fg="white",
            activebackground="#239b63", relief="flat",
            font=("Segoe UI", 9, "bold"), pady=8,
        )
        create_button.pack(fill="x", pady=3)
        self._bind_button_hover(create_button, "#16865e", "#20a879")
        reset_button = tk.Button(
            actions, text="СБРОСИТЬ ПОЗИЦИЮ",
            command=self.reset, bg="#26394a", fg=text,
            activebackground="#334a57", relief="flat", pady=6,
        )
        reset_button.pack(fill="x", pady=3)
        self._bind_button_hover(reset_button, "#26394a", "#354e62")

        best = tk.LabelFrame(
            self.window, text="✦ ЛУЧШИЙ ХОД", bg=card_bg, fg=accent,
            font=("Segoe UI", 10, "bold"), bd=0, relief="flat",
            highlightthickness=2, highlightbackground="#1e8e70",
        )
        best.pack(fill="both", expand=True, padx=12, pady=7)
        self.best_frame = best
        self.best_var = tk.StringVar(value="Позиция ещё не сформирована.")
        self.best_label = tk.Label(
            best, textvariable=self.best_var, bg=card_bg, fg=accent,
            justify="left", anchor="nw", wraplength=348,
            font=("Segoe UI", 14, "bold"), padx=11, pady=10,
        )
        self.best_label.pack(fill="x")
        self.explanation_var = tk.StringVar(value="")
        tk.Label(
            best, textvariable=self.explanation_var, bg=card_bg, fg=text,
            justify="left", anchor="nw", wraplength=318,
            font=("Segoe UI", 9), padx=9, pady=4,
        ).pack(fill="x")
        self.actions_var = tk.StringVar(value="")
        tk.Label(
            best, textvariable=self.actions_var, bg=card_bg, fg="#c6d6e2",
            justify="left", anchor="nw", wraplength=318,
            font=("Segoe UI", 9, "bold"), padx=9, pady=5,
        ).pack(fill="x")

        buttons = tk.Frame(self.window, bg=bg)
        buttons.pack(fill="x", padx=12, pady=(1, 10))
        self.pass_button = tk.Button(
            buttons, text="БИТО", command=self.confirm_pass,
            bg="#16865e", fg="white", relief="flat", width=10,
        )
        self.pass_button.pack(side="left", padx=2)
        self.your_take_button = tk.Button(
            buttons, text="Я ВЗЯЛ", command=lambda: self.confirm_take("you"),
            bg="#3b4550", fg="white", relief="flat", width=10,
        )
        self.your_take_button.pack(side="left", padx=2)
        self.opponent_take_button = tk.Button(
            buttons, text="СОПЕРНИК ВЗЯЛ",
            command=lambda: self.confirm_take("opponent"),
            bg="#3b4550", fg="white", relief="flat",
        )
        self.opponent_take_button.pack(side="left", padx=2)

    def update(self, result) -> None:
        if result is None or getattr(result, "frame", None) is None:
            return
        sequence = int(getattr(result, "frame_sequence", 0) or 0)
        if sequence == self._last_sequence:
            return
        self._last_sequence = sequence
        self.latest_result = result
        self.latest_observation = extract_vision_observation(result, self.templates)
        self.controller.update_observation(self.latest_observation)
        self._refresh()

    def initialize(self) -> None:
        try:
            state = self.controller.initialize(
                deck_size=int(self.deck_size_var.get()),
                deck_count=(
                    int(self.deck_count_var.get())
                    if self.deck_count_var.get().strip() else None
                ),
                variant=self.variant_var.get(),
                attacker=self.attacker_var.get(),
            )
            self.status_var.set(self.controller.status)
            logger.info(
                "Durak позиция создана: рука=%s; стол=%s; козырь=%s; соперник=%d; колода=%d; атакующий=%s",
                ",".join(map(str, state.your_hand)),
                ",".join(map(str, state.table_cards)),
                state.trump_card,
                state.opponent_count,
                state.deck_count,
                state.attacker,
            )
            self._refresh()
        except (ValueError, TypeError) as exc:
            self.status_var.set(f"Позиция не сформирована: {exc}")

    def confirm_pass(self) -> None:
        self.controller.confirm_pass()
        self._refresh()

    def confirm_take(self, actor: str) -> None:
        self.controller.confirm_take(actor)
        self._refresh()

    def reset(self) -> None:
        self.controller.reset()
        self._refresh()

    def hide(self) -> None:
        self.window.withdraw()

    def show(self) -> None:
        self.window.deiconify()
        self.window.lift()

    def _refresh(self) -> None:
        obs = self.latest_observation
        self.hand_var.set("  ".join(str(item.card) for item in obs.hand) or "—")
        self.table_var.set("  ".join(str(item.card) for item in obs.table) or "—")
        trump_text = "НЕ РАСПОЗНАН"
        if obs.trump_suit:
            suit_name = {
                "п": "ПИКИ", "ч": "ЧЕРВИ", "б": "БУБНЫ", "к": "КРЕСТИ",
            }.get(obs.trump_suit, obs.trump_suit.upper())
            if obs.trump_rank:
                try:
                    trump_text = full_card_name(Card(obs.trump_rank, obs.trump_suit)).upper()
                except (KeyError, ValueError):
                    trump_text = f"{obs.trump_rank}{obs.trump_suit}"
            else:
                trump_text = f"МАСТЬ: {suit_name}"
        self.trump_var.set(trump_text)
        self.opponent_var.set(
            str(obs.opponent_count)
            if obs.opponent_count is not None
            else "НЕ РАСПОЗНАН"
        )

        state = self.controller.state
        if state is None:
            self.stock_var.set("—")
            self.best_var.set("Ожидаю распознавания карт, козыря и соперника.")
            self.explanation_var.set("\n".join(obs.warnings))
            self.actions_var.set("")
            self.pass_button.configure(state="disabled")
            self.your_take_button.configure(state="disabled")
            self.opponent_take_button.configure(state="disabled")
            self.status_var.set(self.controller.status)
            return

        self.pass_button.configure(
            state="normal" if state.table and state.all_table_defended else "disabled"
        )
        self.your_take_button.configure(
            state="normal" if state.table and state.phase == "defend" and state.defender == "you" else "disabled"
        )
        self.opponent_take_button.configure(
            state="normal" if state.table and state.phase == "defend" and state.defender == "opponent" else "disabled"
        )

        self.opponent_var.set(str(state.opponent_count))
        self.stock_var.set(f"{state.deck_count} карт")
        self.status_var.set(self.controller.status)
        options = self.controller.recalculate()
        if not options:
            self.best_var.set(
                "ОЖИДАНИЕ ХОДА СОПЕРНИКА"
                if state.current_player == "opponent"
                else "НЕТ ДОСТУПНОГО ХОДА"
            )
            self.explanation_var.set(
                forecast_opponent_move(state) or "Проверьте распознанную позицию."
            )
            self.actions_var.set("ДОСТУПНЫЕ ДЕЙСТВИЯ: ожидание.")
            return

        best = options[0]
        action_names = {
            "attack": "АТАКА",
            "defend": "ЗАЩИТА",
            "transfer": "ПЕРЕВОД",
            "take": "ВЗЯТЬ СТОЛ",
            "pass": "ЗАВЕРШИТЬ АТАКУ",
        }
        card_text = f" — {full_card_name(best.card).upper()}" if best.card else ""
        best_action_text = action_names.get(best.action, best.action.upper()) + card_text
        if (
            best.action == "defend" and best.card is not None
            and best.card.suit == state.trump_card.suit
        ):
            best_action_text = f"ЗАЩИТИТЬ КОЗЫРЕМ — {full_card_name(best.card).upper()}"
        self.best_var.set(best_action_text)
        probability = (
            f"\nВероятность по модели: {best.probability * 100:.1f}%"
            if best.probability is not None else ""
        )
        warnings_text = "\n".join(obs.warnings)
        trump_note = ""
        if (
            best.action == "defend" and best.card is not None
            and best.card.suit == state.trump_card.suit
        ):
            trump_note = f"\n\nКОЗЫРНАЯ КАРТА ДЛЯ ОТБОЯ: {full_card_name(best.card).upper()}."
        self.explanation_var.set(
            best.explanation + trump_note + probability
            + (f"\n\nПРОВЕРКА: {warnings_text}" if warnings_text else "")
        )
        action_names = {
            "attack": "АТАКОВАТЬ",
            "defend": "ЗАЩИТИТЬ",
            "transfer": "ПЕРЕВЕСТИ",
            "take": "ВЗЯТЬ",
            "pass": "БИТО",
        }
        action_lines = [
            f"• {action_names.get(item.action, item.action.upper())}"
            + (f" — {full_card_name(item.card).upper()}" if item.card else "")
            for item in options
        ]
        self.actions_var.set("ДОСТУПНЫЕ ДЕЙСТВИЯ:\n" + "\n".join(action_lines))

