from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .cards import Card

Player = Literal["you", "opponent"]
Phase = Literal["attack", "defend", "after_defense"]


@dataclass(slots=True)
class TablePair:
    attack: Card
    defense: Card | None = None


@dataclass(slots=True)
class GameState:
    deck_size: int
    variant: str
    your_hand: list[Card]
    opponent_count: int
    trump_card: Card
    attacker: Player
    deck_count: int
    opponent_known: list[Card] = field(default_factory=list)
    opponent_played: list[Card] = field(default_factory=list)
    discard: set[Card] = field(default_factory=set)
    table: list[TablePair] = field(default_factory=list)
    phase: Phase = "attack"
    defender_hand_start: int = 6
    round_number: int = 1
    finished: bool = False
    last_message: str = "Партия готова к началу."

    @property
    def defender(self) -> Player:
        return "opponent" if self.attacker == "you" else "you"

    @property
    def current_player(self) -> Player:
        return self.defender if self.phase == "defend" else self.attacker

    @property
    def table_attacks(self) -> list[Card]:
        return [pair.attack for pair in self.table]

    @property
    def table_cards(self) -> list[Card]:
        result: list[Card] = []
        for pair in self.table:
            result.append(pair.attack)
            if pair.defense is not None:
                result.append(pair.defense)
        return result

    @property
    def all_table_defended(self) -> bool:
        return bool(self.table) and all(pair.defense is not None for pair in self.table)

    @property
    def open_pair(self) -> TablePair | None:
        return next((pair for pair in self.table if pair.defense is None), None)

    def hand_count(self, player: Player) -> int:
        return len(self.your_hand) if player == "you" else self.opponent_count
