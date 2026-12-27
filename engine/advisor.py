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
    frame_sequence: int = 0
    game_turn: str | None = None
    game_turn_confidence: float = 0.0
    warnings: list[str] = field(default_factory=list)


def _rank_to_engine(value: str) -> str | None:
    rank = str(value).strip().upper()
    if rank in VISION_RANK_TO_DURAK:
        return VISION_RANK_TO_DURAK[rank]
    if rank in {"2", "3", "4", "5", "6", "7", "8", "9", "10"}:
        return rank
    return None


def _suit_to_engine(value: str) -> str | None:
    token = str(value).strip().upper()
    if token in VISION_SUIT_TO_DURAK:
        return VISION_SUIT_TO_DURAK[token]
    return token.lower() if token.lower() in {"п", "ч", "б", "к"} else None


def observation_card(rank: str, suit: str) -> Card | None:
    engine_rank = _rank_to_engine(rank)
    engine_suit = _suit_to_engine(suit)
    if not engine_rank or not engine_suit:
        return None
    return Card(engine_rank, engine_suit)


def detect_durak_click_turn_state(frame: np.ndarray) -> tuple[str | None, float]:
    """Read the coloured action prompt used by the flat-card Durak.click layout.

    The game places "Ваш ход!" in green and "Бейтесь!" in red near the centre
    of the playfield. Colour is used instead of OCR so this stays lightweight
    and does not add a Tesseract/runtime dependency.
    """
    if frame is None or frame.size == 0 or frame.ndim < 2:
        return None, 0.0

    height, width = frame.shape[:2]
    x1, x2 = int(width * 0.38), int(width * 0.62)
    y1, y2 = int(height * 0.53), int(height * 0.68)
    crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
    if crop.size == 0:
        return None, 0.0

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    green = (
        (hue >= 32) & (hue <= 95)
        & (saturation >= 75) & (value >= 105)
    )
    red = (
        ((hue <= 12) | (hue >= 168))
        & (saturation >= 75) & (value >= 105)
    )
    green_count = int(np.count_nonzero(green))
    red_count = int(np.count_nonzero(red))
    required = max(22, int(crop.shape[0] * crop.shape[1] * 0.0008))

    if green_count >= required and green_count >= red_count * 1.45:
        return "your_turn", min(0.99, 0.55 + green_count / 500.0)
    if red_count >= required and red_count >= green_count * 1.45:
        return "defend", min(0.99, 0.55 + red_count / 500.0)
    return None, 0.0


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
    return None, float(confidence)


def extract_vision_observation(result, templates=None) -> VisionObservation:
    """Separate the player's hand, visible table cards and exposed trump from a frame."""
    frame = getattr(result, "frame", None)
    if frame is None or getattr(frame, "size", 0) == 0:
        return VisionObservation()
    height, width = frame.shape[:2]
    game_turn, game_turn_confidence = detect_durak_click_turn_state(frame)
    observation = VisionObservation(
        width=width,
        height=height,
        frame_sequence=int(getattr(result, "frame_sequence", 0) or 0),
        game_turn=game_turn,
        game_turn_confidence=game_turn_confidence,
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
        if anchor is not None and float(anchor[1]) >= height * 0.66:
            hand_candidates.append(item)
        else:
            # The newer Durak.click layout places complete cards in a straight
            # row at the bottom of the screen. Those detections have no fan
            # anchor, so classify them by the centre of their full-card box.
            centre_y = (bbox[1] + bbox[3]) * 0.5
            if centre_y >= height * 0.68:
                hand_candidates.append(item)
            elif height * 0.20 <= centre_y <= height * 0.68:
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

    observation.hand = unique_best(hand_candidates)
    observation.table = unique_best(table_candidates)

    diagnostics = getattr(result, "diagnostics", {}) or {}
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

    if templates is not None and observation.game_turn is None:
        # The legacy counter crop belongs to the older Yandex layout. The
        # Durak.click board has a different HUD, so do not read an unrelated
        # glyph as the opponent's hand size when its action marker is visible.
        count, confidence = detect_opponent_card_count(frame, templates)
        observation.opponent_count = count
        observation.opponent_count_confidence = confidence
    if observation.opponent_count is None:
        observation.warnings.append("Число карт соперника не распознано — проверьте его в панели.")
    if not observation.hand:
        observation.warnings.append("Карты руки пока не распознаны.")
    elif any(item.confidence < 0.72 for item in observation.hand):
        observation.warnings.append(
            "Есть карты с низкой уверенностью. Проверьте достоинство и масть каждой карты."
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

    def update_observation(self, observation: VisionObservation) -> None:
        self.observation = observation
        if observation.frame_sequence == self._last_processed_sequence:
            return
        self._last_processed_sequence = observation.frame_sequence
        if self.state is None:
            if observation.game_turn == "your_turn":
                self.status = "Сайт показывает: ваш ход — можно атаковать. Проверьте позицию и сформируйте её."
            elif observation.game_turn == "defend":
                self.status = "Сайт показывает: нужно защищаться или взять стол. Проверьте карту на столе."
            else:
                self.status = "Проверьте карты, козырь и число соперника, затем сформируйте позицию."
            return
        self._sync_game_turn()
        self._reconcile_live_changes()
        if (
            observation.game_turn == "defend"
            and not observation.table
            and not self.state.table
        ):
            self.status = "Сайт просит защищаться, но карта на столе пока не распознана."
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
        trump_rank: str,
        opponent_count: int,
        deck_size: int = 36,
        deck_count: int | None = None,
        variant: str = "transfer",
        attacker: str = "auto",
        trump_suit: str | None = None,
    ) -> GameState:
        hand = [item.card for item in self.observation.hand]
        table = [item.card for item in self.observation.table]
        # An explicit panel selection overrides imperfect/unsupported visual
        # detection; otherwise use the detected suit as before.
        manual_tokens = str(trump_suit or "").strip().split(maxsplit=1)
        manual_suit = manual_tokens[0] if manual_tokens else ""
        trump_suit = _suit_to_engine(manual_suit) or self.observation.trump_suit
        rank = _rank_to_engine(trump_rank)
        if not hand:
            raise ValueError("Не вижу вашу руку. Убедитесь, что веер находится в кадре.")
        if len(hand) != len(set(hand)):
            raise ValueError("В распознанной руке обнаружены повторяющиеся карты.")
        if not trump_suit:
            raise ValueError("Не распознана масть открытого козыря.")
        if not rank:
            raise ValueError("Укажите достоинство открытого козыря.")
        if not 0 <= opponent_count <= 36:
            raise ValueError("Количество карт соперника должно быть от 0 до 36.")

        trump_card = Card(rank, trump_suit)
        if trump_card in hand:
            raise ValueError("Открытый козырь не может одновременно находиться в вашей руке.")
        if trump_card in table:
            raise ValueError("Открытый козырь уже отмечен на столе; проверьте его распознавание.")

        if attacker == "auto":
            # Durak.click explicitly marks the active action. Prefer that
            # signal over guessing from card coordinates; keep the old fallback
            # for other sites and screenshots without a readable status label.
            if self.observation.game_turn == "defend":
                attacker = "opponent"
            elif self.observation.game_turn == "your_turn":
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

    def _sync_game_turn(self) -> None:
        state = self.state
        if state is None:
            return

        marker = self.observation.game_turn
        if marker == "defend" and self.observation.table:
            state.attacker = "opponent"
            state.phase = "defend"
            state.defender_hand_start = state.hand_count("you")
            self._cached_position_key = None
        elif marker == "your_turn" and not self.observation.table and not state.table:
            state.attacker = "you"
            state.phase = "attack"
            state.defender_hand_start = state.hand_count("opponent")
            self._cached_position_key = None

    def _reconcile_live_changes(self) -> None:
        state = self.state
        if state is None:
            return
        observed_hand = {item.card for item in self.observation.hand}
        observed_table = {item.card for item in self.observation.table}
        removed_from_hand = state.your_hand and (set(state.your_hand) - observed_hand)
        new_table_cards = observed_table - set(state.table_cards)

        # A single removed card plus a new face-up card is a clear own move.
        if len(removed_from_hand) == 1 and len(new_table_cards) == 1:
            card = next(iter(removed_from_hand))
            if card in new_table_cards and state.current_player == "you":
                action = "attack"
                if state.phase == "defend" and state.defender == "you":
                    action = (
                        "transfer"
                        if state.variant == "transfer"
                        and any(card.rank == item.rank for item in state.table_cards)
                        else "defend"
                    )
                self._apply_visible_action("you", action, card)

        # A new face-up table card not belonging to our hand is a visible
        # opponent play. During our defence the attacker may throw in another
        # card even though the current player remains the defender.
        state_table = set(state.table_cards)
        for card in sorted(observed_table - state_table, key=str):
            if card in state.your_hand:
                continue
            opponent_attack_during_our_defence = (
                state.phase == "defend" and state.attacker == "opponent"
            )
            if state.current_player != "opponent" and not opponent_attack_during_our_defence:
                continue
            action = "attack"
            if state.phase == "defend" and state.defender == "opponent":
                action = "defend"
            self._apply_visible_action("opponent", action, card)

        # Additions to our hand usually represent a draw. Reconcile only cards
        # absent from every known game zone to avoid silently duplicating cards.
        current_known = (
            set(state.your_hand) | set(state.table_cards) | set(state.discard)
            | set(state.opponent_known) | set(state.opponent_played)
        )
        additions = observed_hand - set(state.your_hand)
        if additions and all(card not in current_known for card in additions):
            state.your_hand.extend(sorted(additions, key=str))

        # Table disappearance is intentionally not guessed as "бито" or "взял":
        # the panel asks for a one-click confirmation because these outcomes have
        # different effects on discard, hand sizes and card probabilities.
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
        if state.phase != "after_defense" or not state.all_table_defended:
            self.status = "«Бито» возможно только после полной защиты."
            return
        # Apply the legal round-ending state change without asking the console
        # for cards. The live hand tracker supplies any cards drawn on screen.
        old_attacker, old_defender = state.attacker, state.defender
        state.discard.update(state.table_cards)
        state.table.clear()
        state.attacker = old_defender
        state.phase = "attack"
        state.defender_hand_start = state.hand_count(state.defender)
        state.round_number += 1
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
        self.status = f"{'Вы' if actor == 'you' else 'Соперник'} взял стол."
        self.recalculate()

    def reset(self) -> None:
        self.state = None
        self._cached_position_key = None
        self._manual_deck_count = False
        self._last_hand.clear()
        self._last_table.clear()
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
        self.window.geometry("360x740+8+80")
        self.window.minsize(320, 560)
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

    def _build(self) -> None:
        bg = "#101820"
        card_bg = "#1b2a34"
        accent = "#36d399"
        text = "#edf4f7"
        muted = "#9bb0ba"

        header = tk.Frame(self.window, bg=bg)
        header.pack(fill="x", padx=12, pady=(12, 4))
        tk.Label(
            header, text="DURAK AI", bg=bg, fg=accent,
            font=("Segoe UI", 17, "bold"),
        ).pack(anchor="w")
        tk.Label(
            header, text="Зрение + вероятностный расчёт", bg=bg, fg=muted,
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        self.turn_var = tk.StringVar(value="СТАТУС ИГРЫ: ожидаю")
        tk.Label(
            self.window, textvariable=self.turn_var, bg=bg, fg=accent,
            justify="left", anchor="w", padx=12,
            font=("Segoe UI", 10, "bold"),
        ).pack(fill="x", pady=(5, 0))

        self.status_var = tk.StringVar(value=self.controller.status)
        tk.Label(
            self.window, textvariable=self.status_var, bg=card_bg, fg=text,
            justify="left", wraplength=324, anchor="w", padx=9, pady=8,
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
                justify="left", anchor="w", wraplength=318,
                font=("Segoe UI", 10, "bold"), padx=8, pady=4,
            ).pack(fill="x")

        settings = tk.LabelFrame(
            self.window, text="Настройка позиции", bg=bg, fg=muted,
            font=("Segoe UI", 9, "bold"), bd=1, relief="groove",
        )
        settings.pack(fill="x", padx=12, pady=7)

        self.trump_rank_var = tk.StringVar(value="?")
        self.trump_suit_var = tk.StringVar(value="?")
        self.opponent_count_var = tk.StringVar(value="6")
        self.deck_size_var = tk.StringVar(value="36")
        self.deck_count_var = tk.StringVar(value="")
        self.variant_var = tk.StringVar(value="transfer")
        self.attacker_var = tk.StringVar(value="auto")

        row = tk.Frame(settings, bg=bg)
        row.pack(fill="x", padx=7, pady=4)
        tk.Label(row, text="Масть козыря", bg=bg, fg=text).pack(side="left")
        ttk.Combobox(
            row, textvariable=self.trump_suit_var,
            values=("п пики", "ч червы", "б бубны", "к крести"),
            width=11, state="readonly",
        ).pack(side="right")

        row = tk.Frame(settings, bg=bg)
        row.pack(fill="x", padx=7, pady=4)
        tk.Label(row, text="Ранг козыря", bg=bg, fg=text).pack(side="left")
        ttk.Combobox(
            row, textvariable=self.trump_rank_var,
            values=("6", "7", "8", "9", "10", "в", "д", "к", "т"),
            width=6, state="readonly",
        ).pack(side="right")

        row = tk.Frame(settings, bg=bg)
        row.pack(fill="x", padx=7, pady=4)
        tk.Label(row, text="Карт у соперника", bg=bg, fg=text).pack(side="left")
        tk.Spinbox(
            row, from_=0, to=36, textvariable=self.opponent_count_var,
            width=6, font=("Segoe UI", 10),
        ).pack(side="right")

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
        tk.Button(
            actions, text="СФОРМИРОВАТЬ ПОЗИЦИЮ",
            command=self.initialize, bg="#18794e", fg="white",
            activebackground="#239b63", relief="flat",
            font=("Segoe UI", 9, "bold"), pady=7,
        ).pack(fill="x", pady=2)
        tk.Button(
            actions, text="СБРОСИТЬ ПОЗИЦИЮ",
            command=self.reset, bg="#263640", fg=text,
            activebackground="#334a57", relief="flat", pady=5,
        ).pack(fill="x", pady=2)

        best = tk.LabelFrame(
            self.window, text="ЛУЧШИЙ ХОД", bg=card_bg, fg=accent,
            font=("Segoe UI", 10, "bold"), bd=1, relief="groove",
        )
        best.pack(fill="both", expand=True, padx=12, pady=7)
        self.best_var = tk.StringVar(value="Позиция ещё не сформирована.")
        tk.Label(
            best, textvariable=self.best_var, bg=card_bg, fg=accent,
            justify="left", anchor="nw", wraplength=318,
            font=("Segoe UI", 13, "bold"), padx=9, pady=8,
        ).pack(fill="x")
        self.explanation_var = tk.StringVar(value="")
        tk.Label(
            best, textvariable=self.explanation_var, bg=card_bg, fg=text,
            justify="left", anchor="nw", wraplength=318,
            font=("Segoe UI", 9), padx=9, pady=4,
        ).pack(fill="x")

        buttons = tk.Frame(self.window, bg=bg)
        buttons.pack(fill="x", padx=12, pady=(1, 10))
        tk.Button(
            buttons, text="БИТО", command=self.confirm_pass,
            bg="#245c4b", fg="white", relief="flat", width=10,
        ).pack(side="left", padx=2)
        tk.Button(
            buttons, text="Я ВЗЯЛ", command=lambda: self.confirm_take("you"),
            bg="#3b4550", fg="white", relief="flat", width=10,
        ).pack(side="left", padx=2)
        tk.Button(
            buttons, text="СОПЕРНИК ВЗЯЛ",
            command=lambda: self.confirm_take("opponent"),
            bg="#3b4550", fg="white", relief="flat",
        ).pack(side="left", padx=2)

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
            opponent_count = int(self.opponent_count_var.get())
            state = self.controller.initialize(
                trump_rank=self.trump_rank_var.get(),
                opponent_count=opponent_count,
                deck_size=int(self.deck_size_var.get()),
                deck_count=(
                    int(self.deck_count_var.get())
                    if self.deck_count_var.get().strip() else None
                ),
                variant=self.variant_var.get(),
                attacker=self.attacker_var.get(),
                trump_suit=self.trump_suit_var.get(),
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
        trump_text = "—"
        if obs.trump_suit:
            rank = obs.trump_rank or self.trump_rank_var.get()
            if rank and rank != "?":
                try:
                    trump_text = full_card_name(Card(rank, obs.trump_suit)).upper()
                except (KeyError, ValueError):
                    trump_text = f"{rank}{obs.trump_suit}"
            else:
                trump_text = f"МАСТЬ: {obs.trump_suit}"
            if obs.trump_confidence:
                trump_text += f"  ({obs.trump_confidence * 100:.0f}%)"
        self.trump_var.set(trump_text)
        suit_names = {"п": "п пики", "ч": "ч червы", "б": "б бубны", "к": "к крести"}
        if obs.trump_suit and self.trump_suit_var.get() == "?":
            self.trump_suit_var.set(suit_names.get(obs.trump_suit, obs.trump_suit))
        if obs.trump_rank and self.trump_rank_var.get() == "?":
            self.trump_rank_var.set(obs.trump_rank)

        if obs.game_turn == "your_turn":
            self.turn_var.set("САЙТ: ВАШ ХОД — АТАКА")
        elif obs.game_turn == "defend":
            self.turn_var.set("САЙТ: НУЖНО ЗАЩИЩАТЬСЯ / ВЗЯТЬ")
        elif self.controller.state is not None:
            state_for_turn = self.controller.state
            if state_for_turn.phase == "defend" and state_for_turn.defender == "you":
                self.turn_var.set("ДВИЖОК: ВАША ЗАЩИТА")
            elif state_for_turn.current_player == "you":
                self.turn_var.set("ДВИЖОК: ВАША АТАКА")
            else:
                self.turn_var.set("ДВИЖОК: ХОД СОПЕРНИКА")
        else:
            self.turn_var.set("СТАТУС ИГРЫ: не распознан")
        self.opponent_var.set(
            str(obs.opponent_count)
            if obs.opponent_count is not None
            else self.opponent_count_var.get() + " (ручное значение)"
        )
        if obs.opponent_count is not None and self.controller.state is None:
            self.opponent_count_var.set(str(obs.opponent_count))

        state = self.controller.state
        if state is None:
            self.stock_var.set("—")
            self.best_var.set("Проверьте поля и нажмите «Сформировать позицию».")
            self.explanation_var.set("\n".join(obs.warnings))
            self.status_var.set(self.controller.status)
            return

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
        self.best_var.set(action_names.get(best.action, best.action.upper()) + card_text)
        probability = (
            f"\nВероятность по модели: {best.probability * 100:.1f}%"
            if best.probability is not None else ""
        )
        warnings_text = "\n".join(obs.warnings)
        self.explanation_var.set(
            best.explanation + probability
            + (f"\n\nПРОВЕРКА: {warnings_text}" if warnings_text else "")
        )

