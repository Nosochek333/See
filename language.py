from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LanguagePack:
    code: str
    name: str
    ranks: dict[str, str]
    suits: dict[str, str]

    def card_name(self, rank: str, suit: str) -> str:
        rank_name = self.ranks.get(rank, rank)
        suit_name = self.suits.get(suit, suit)
        if self.code == "ru":
            return f"{rank_name} {suit_name}"
        return f"{rank_name} of {suit_name}"


RU = LanguagePack(
    code="ru",
    name="Русский",
    ranks={
        "A": "Туз", "2": "2", "3": "3", "4": "4", "5": "5",
        "6": "6", "7": "7", "8": "8", "9": "9", "10": "10",
        "J": "Валет", "Q": "Дама", "K": "Король",
    },
    suits={"S": "пик", "H": "червей", "D": "бубен", "C": "крестей"},
)


def choose_language(*, version: str = "", print_fn=print) -> LanguagePack:
    """The application is Russian-only; no language prompt is shown."""
    suffix = f" v{version}" if version else ""
    print_fn(f"РАСПОЗНАВАНИЕ ИГРАЛЬНЫХ КАРТ{suffix}")
    print_fn("Язык интерфейса и подписей: русский.")
    return RU
