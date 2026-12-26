from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

SUITS = ("п", "ч", "б", "к")
SUIT_NAMES = {"п": "пики", "ч": "червы", "б": "бубны", "к": "крести"}
RANKS_24 = ("9", "10", "в", "д", "к", "т")
RANKS_36 = ("6", "7", "8", "9", "10", "в", "д", "к", "т")
RANKS_52 = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "в", "д", "к", "т")
RANK_NAMES = {
    "2": "двойка",
    "3": "тройка",
    "4": "четвёрка",
    "5": "пятёрка",
    "6": "шестёрка",
    "7": "семёрка",
    "8": "восьмёрка",
    "9": "девятка",
    "10": "десятка",
    "в": "валет",
    "д": "дама",
    "к": "король",
    "т": "туз",
}
SUIT_FULL_NAMES = {"п": "пик", "ч": "червей", "б": "бубен", "к": "крестей"}


@dataclass(frozen=True, slots=True)
class Card:
    rank: str
    suit: str

    def __str__(self) -> str:
        return f"{self.rank}{self.suit}"

    @property
    def rank_name(self) -> str:
        return RANK_NAMES.get(self.rank, self.rank)

    @property
    def suit_name(self) -> str:
        return SUIT_NAMES[self.suit]


def rank_order(deck_size: int) -> tuple[str, ...]:
    if deck_size == 24:
        return RANKS_24
    if deck_size == 36:
        return RANKS_36
    if deck_size == 52:
        return RANKS_52
    raise ValueError(f"Неподдерживаемый размер колоды: {deck_size}")


def build_deck(deck_size: int) -> list[Card]:
    return [Card(rank, suit) for rank in rank_order(deck_size) for suit in SUITS]


def parse_card(token: str, deck_size: int | None = None) -> Card:
    value = token.strip().lower().replace("ё", "е")
    if len(value) < 2:
        raise ValueError(f"Неверная запись карты: {token!r}")

    if value.startswith("10"):
        rank, suit = "10", value[2:]
    else:
        rank, suit = value[:-1], value[-1]

    if rank not in RANKS_52 or suit not in SUITS:
        raise ValueError(f"Неизвестная карта: {token!r}. Пример: 9п, 10б, вк, тк.")
    card = Card(rank, suit)
    if deck_size is not None and card not in build_deck(deck_size):
        raise ValueError(f"Карты {card} нет в колоде на {deck_size} карты.")
    return card


def parse_cards(value: str, deck_size: int) -> list[Card]:
    parts = [part for part in re.split(r"[\s,;]+", value.strip()) if part]
    cards = [parse_card(part, deck_size) for part in parts]
    if len(cards) != len(set(cards)):
        raise ValueError("Одна и та же карта указана несколько раз.")
    return cards


def card_value(card: Card, deck_size: int) -> int:
    return rank_order(deck_size).index(card.rank)


def format_cards(cards: Iterable[Card]) -> str:
    values = list(cards)
    return " ".join(map(str, values)) if values else "—"


def full_card_name(card: Card) -> str:
    """Return a readable Russian card name, without compact rank/suit codes."""
    return f"{RANK_NAMES.get(card.rank, card.rank)} {SUIT_FULL_NAMES[card.suit]}"
