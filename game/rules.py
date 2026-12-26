from __future__ import annotations

from .cards import Card, card_value


def beats(defense: Card, attack: Card, trump_suit: str, deck_size: int) -> bool:
    """Return whether defense legally beats attack in Durak."""
    if defense.suit == attack.suit:
        return card_value(defense, deck_size) > card_value(attack, deck_size)
    return defense.suit == trump_suit and attack.suit != trump_suit


def can_throw(card: Card, table_cards: list[Card]) -> bool:
    return any(card.rank == table_card.rank for table_card in table_cards)


def can_transfer(card: Card, table_cards: list[Card]) -> bool:
    """A transfer card must match the rank of a card already on the table.

    The caller separately checks that the current player is defending and
    that the new defender has enough cards for the enlarged table.
    """
    return any(card.rank == table_card.rank for table_card in table_cards)
