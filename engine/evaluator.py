from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb
import random

from game.cards import Card, RANK_NAMES, build_deck, card_value, full_card_name, rank_order
from game.rules import beats, can_throw, can_transfer
from game.state import GameState


DEFAULT_SAMPLES = 4000
EXACT_FORECAST_COMBINATIONS = 30000


@dataclass(frozen=True, slots=True)
class Recommendation:
    action: str
    card: Card | None
    score: float
    probability: float | None
    explanation: str


def _probability_at_least_one(total: int, successes: int, draws: int) -> float:
    """Hypergeometric probability of drawing at least one success."""
    if draws <= 0 or successes <= 0 or total <= 0:
        return 0.0
    draws = min(draws, total)
    if total - successes < draws:
        return 1.0
    return 1.0 - (comb(total - successes, draws) / comb(total, draws))


def _unseen_cards(state: GameState) -> list[Card]:
    known = set(state.your_hand)
    known.update(state.opponent_known)
    # Keep the complete opponent play history excluded even after a card has
    # left the table. Normally these cards are also in discard, but the history
    # is the authoritative record that they can never return to a hidden hand.
    known.update(state.opponent_played)
    known.update(state.discard)
    known.update(state.table_cards)
    # The exposed trump card is visibly at the bottom of the stock. Until it is
    # drawn, it cannot belong to the opponent's hidden hand.
    if state.trump_card not in known:
        known.add(state.trump_card)
    return [card for card in build_deck(state.deck_size) if card not in known]


def _card_cost(card: Card, state: GameState) -> float:
    """Approximate strategic cost of spending a card (higher = more precious).

    Trumps are valuable while the stock is being drawn because they are flexible
    answers in later rounds. Once the stock is empty, keeping a trump forever
    has no value: reducing the hand and avoiding a pickup become more important.
    The old fixed +9 trump premium caused the engine to pick up even a single
    beatable attack in the endgame.
    """
    rank = card_value(card, state.deck_size)
    cost = 1.0 + rank * 0.9
    if card.suit == state.trump_card.suit:
        stock_factor = min(1.0, max(0.0, state.deck_count / 18.0))
        early_game_premium = 9.0 + rank * 0.35
        endgame_premium = 0.55 + rank * 0.08
        cost += endgame_premium + (early_game_premium - endgame_premium) * stock_factor
    return cost


def _pickup_cost(state: GameState) -> float:
    """Estimate the strategic cost of taking the table.

    Picking up is especially damaging once the stock is empty: there are no
    replacement cards coming, and every card taken directly increases the
    hand that must be emptied to win. The penalty also rises when taking would
    leave us with at least as many cards as the opponent.
    """
    table_count = len(state.table_cards)
    cost = 7.0 + table_count * 2.15 + max(0, len(state.your_hand) - 4) * 0.8
    if state.deck_count == 0:
        cost += 5.0 + table_count * 1.5
        hand_after_pickup = len(state.your_hand) + table_count
        cards_behind = hand_after_pickup - state.opponent_count
        if cards_behind >= 0:
            cost += min(7.0, 1.5 * (cards_behind + 1))
        elif cards_behind >= -2:
            cost += 2.0
    return cost


def _transfer_is_legally_possible(state: GameState) -> bool:
    """Whether the current defender could transfer this table by the rules.

    The original attacker becomes the new defender. They need at least one
    card for every card already on the table plus the new transfer card.
    Checking the count before estimating a transfer prevents phantom transfer
    threats when the other player has too few cards.
    """
    return (
        state.variant == "transfer"
        and state.phase == "defend"
        and bool(state.table)
        and state.hand_count(state.attacker) >= len(state.table) + 1
    )


def _stable_seed(state: GameState, attack: Card) -> int:
    visible = sorted(
        str(card)
        for card in state.your_hand + state.opponent_known + state.opponent_played + state.table_cards
    )
    visible += sorted(str(card) for card in state.discard)
    source = "|".join([
        str(state.deck_size), str(state.trump_card), str(state.opponent_count),
        str(state.deck_count), str(attack), *visible,
    ])
    return sum((index + 1) * ord(char) for index, char in enumerate(source))


def _sampled_response_cost(state: GameState, attack: Card, samples: int = DEFAULT_SAMPLES) -> tuple[float, float]:
    """Return (probability of a legal answer, expected cheapest answer cost).

    Hidden opponent cards are sampled uniformly from all currently unseen cards.
    The opponent is modelled as choosing its cheapest legal response. The fixed
    seed makes repeated analysis of the same position reproducible.
    """
    known_answers = [
        card for card in state.opponent_known
        if beats(card, attack, state.trump_card.suit, state.deck_size)
    ]
    hidden_count = max(0, state.opponent_count - len(state.opponent_known))
    unseen = _unseen_cards(state)
    outs = sum(1 for card in unseen if beats(card, attack, state.trump_card.suit, state.deck_size))
    probability = 1.0 if known_answers else _probability_at_least_one(len(unseen), outs, hidden_count)

    if hidden_count <= 0 or not unseen or outs == 0:
        return probability, min((_card_cost(card, state) for card in known_answers), default=0.0)

    sample_count = max(1, min(samples, 5000))
    rng = random.Random(_stable_seed(state, attack))
    total_cost = 0.0
    response_count = 0
    for _ in range(sample_count):
        sampled_hand = rng.sample(unseen, min(hidden_count, len(unseen)))
        legal = list(known_answers)
        legal.extend(
            card for card in sampled_hand
            if beats(card, attack, state.trump_card.suit, state.deck_size)
        )
        if legal:
            response_count += 1
            total_cost += min(_card_cost(card, state) for card in legal)

    conditional_cost = total_cost / response_count if response_count else 0.0
    return probability, conditional_cost



def _best_cover_assignment(hand: list[Card], attacks: list[Card], state: GameState) -> list[Card] | None:
    """Return the cheapest distinct defense-card assignment in attack order."""
    if len(hand) < len(attacks):
        return None
    options: list[tuple[int, list[tuple[int, Card]]]] = []
    for attack_index, attack in enumerate(attacks):
        legal = [
            (index, card) for index, card in enumerate(hand)
            if beats(card, attack, state.trump_card.suit, state.deck_size)
        ]
        if not legal:
            return None
        options.append((attack_index, legal))
    options.sort(key=lambda item: len(item[1]))
    best_cost = float("inf")
    best_assignment: list[Card | None] = [None] * len(attacks)

    def search(position: int, used: set[int], total_cost: float, assignment: list[Card | None]) -> None:
        nonlocal best_cost, best_assignment
        if total_cost >= best_cost:
            return
        if position == len(options):
            best_cost = total_cost
            best_assignment = list(assignment)
            return
        attack_index, legal_options = options[position]
        for hand_index, card in legal_options:
            if hand_index not in used:
                used.add(hand_index)
                assignment[attack_index] = card
                search(position + 1, used, total_cost + _card_cost(card, state), assignment)
                assignment[attack_index] = None
                used.remove(hand_index)

    search(0, set(), 0.0, [None] * len(attacks))
    if best_cost == float("inf"):
        return None
    return [card for card in best_assignment if card is not None]


def best_defense_assignment(state: GameState) -> list[Card] | None:
    """Return the engine's cheapest complete defense for the player's hand.

    Cards are returned in the same order as currently open attacks. This is
    also used by the terminal's ``бито`` shortcut when the user confirms that
    they successfully defended the whole table using the recommended line.
    """
    if state.phase != "defend" or state.defender != "you":
        return None
    open_attacks = [pair.attack for pair in state.table if pair.defense is None]
    if not open_attacks:
        return []
    return _best_cover_assignment(state.your_hand, open_attacks, state)


def _min_cover_cost(hand: list[Card], attacks: list[Card], state: GameState) -> float | None:
    assignment = _best_cover_assignment(hand, attacks, state)
    if assignment is None:
        return None
    return sum(_card_cost(card, state) for card in assignment)


def _sampled_cover_all(state: GameState, attacks: list[Card], samples: int = DEFAULT_SAMPLES) -> tuple[float, float]:
    """Estimate chance of covering every attack and expected cheapest defense cost."""
    known = list(state.opponent_known)
    hidden_count = max(0, state.opponent_count - len(known))
    unseen = _unseen_cards(state)
    if len(known) + hidden_count < len(attacks):
        return 0.0, 0.0
    if hidden_count == 0:
        cost = _min_cover_cost(known, attacks, state)
        return (1.0, cost) if cost is not None else (0.0, 0.0)
    sample_count = max(1, min(samples, 5000))
    source = "|".join([
        str(state.deck_size), str(state.trump_card), str(state.opponent_count), str(state.deck_count),
        *map(str, attacks), *sorted(map(str, known)),
        *sorted(map(str, state.your_hand)), *sorted(map(str, state.opponent_played)),
        *sorted(map(str, state.discard)),
    ])
    rng = random.Random(sum((i + 1) * ord(ch) for i, ch in enumerate(source)))
    covered = 0
    total_cost = 0.0
    for _ in range(sample_count):
        sampled = known + rng.sample(unseen, min(hidden_count, len(unseen)))
        cost = _min_cover_cost(sampled, attacks, state)
        if cost is not None:
            covered += 1
            total_cost += cost
    conditional_cost = total_cost / covered if covered else 0.0
    return covered / sample_count, conditional_cost

def opponent_can_beat_probability(state: GameState, attack: Card) -> float:
    """Exact hypergeometric chance of at least one legal answer under random-hand assumptions."""
    known_answers = any(
        beats(card, attack, state.trump_card.suit, state.deck_size)
        for card in state.opponent_known
    )
    if known_answers:
        return 1.0
    hidden_count = max(0, state.opponent_count - len(state.opponent_known))
    unseen = _unseen_cards(state)
    outs = sum(
        1 for card in unseen
        if beats(card, attack, state.trump_card.suit, state.deck_size)
    )
    return _probability_at_least_one(len(unseen), outs, hidden_count)


def opponent_holds_any_probability(state: GameState, candidates: list[Card]) -> float:
    """Exact chance that the opponent currently holds at least one candidate card.

    Known opponent cards are treated as certain. Unknown cards are distributed
    uniformly across the opponent's hidden hand and the remaining stock.
    Cards in our hand, on the table, in the discard and the exposed bottom trump
    are removed from the unknown pool.
    """
    target = set(candidates)
    if not target:
        return 0.0
    if any(card in target for card in state.opponent_known):
        return 1.0
    hidden_count = max(0, state.opponent_count - len(state.opponent_known))
    unseen = _unseen_cards(state)
    outs = sum(card in target for card in unseen)
    return _probability_at_least_one(len(unseen), outs, hidden_count)


def _sampled_opponent_card_choices(
    state: GameState,
    allowed_ranks: set[str] | None,
    samples: int = DEFAULT_SAMPLES,
) -> list[tuple[Card | None, float]]:
    """Estimate the next card selected by a simple lowest-cost opponent policy.

    This is explicitly a policy model, not a claim about the hidden opponent's
    real strategy. Each sample deals a possible hidden hand, then the modeled
    opponent chooses its cheapest legal card; ties are broken randomly.
    ``None`` represents passing with ``бито`` because no legal throw-in exists.
    """
    known = list(state.opponent_known)
    hidden_count = max(0, state.opponent_count - len(known))
    unseen = _unseen_cards(state)
    if hidden_count > len(unseen):
        hidden_count = len(unseen)

    seed_card = state.table[0].attack if state.table else state.trump_card
    rng = random.Random(_stable_seed(state, seed_card) + 173)
    counts: dict[Card | None, float] = {}

    combination_count = comb(len(unseen), hidden_count) if hidden_count <= len(unseen) else 0
    if combination_count and combination_count <= EXACT_FORECAST_COMBINATIONS:
        # In small endgame positions, enumerate every possible hidden hand.
        # This gives exact probabilities under the uniform-hand assumption.
        sampled_hands = combinations(unseen, hidden_count)
        sample_count = combination_count
    else:
        # Larger positions use reproducible Monte Carlo to keep dashboard
        # refreshes responsive.
        sample_count = max(1, min(samples, 5000))
        sampled_hands = (rng.sample(unseen, min(hidden_count, len(unseen))) for _ in range(sample_count))

    for hidden_hand in sampled_hands:
        sampled_hand = known + list(hidden_hand)
        candidates = [
            card for card in sampled_hand
            if allowed_ranks is None or card.rank in allowed_ranks
        ]
        if not candidates:
            counts[None] = counts.get(None, 0.0) + 1.0
        else:
            cheapest = min(_card_cost(card, state) for card in candidates)
            equally_cheap = [card for card in candidates if abs(_card_cost(card, state) - cheapest) < 1e-9]
            # Do not randomly break ties between equally cheap cards. Split
            # the sample's probability evenly; otherwise 4,000 random tie
            # breaks can misleadingly turn a mathematically equal 50/50 into
            # values such as 51.9/48.1.
            share = 1.0 / len(equally_cheap)
            for card in equally_cheap:
                counts[card] = counts.get(card, 0.0) + share

    return [(card, count / sample_count) for card, count in sorted(counts.items(), key=lambda item: (-item[1], str(item[0] or "")))[:3]]


def forecast_opponent_move(state: GameState) -> str | None:
    """Show a probability-based forecast of the opponent's next legal response.

    In attack/throw-in phases the forecast simulates a simple opponent policy:
    choose the lowest-cost legal card. During defense it reports the exact or
    sampled chances to cover the open attacks and the chance to transfer.
    Percentages depend on random allocation of currently unknown cards.
    """
    if state.current_player != "opponent":
        return None

    if state.phase == "defend" and state.defender == "opponent":
        open_attacks = [pair.attack for pair in state.table if pair.defense is None]
        if not open_attacks:
            return "ПРОГНОЗ: открытых атак для защиты нет."
        p_all, _ = _sampled_cover_all(state, open_attacks)
        p_first = opponent_can_beat_probability(state, open_attacks[0])
        result = (
            f"ПРОГНОЗ ОТВЕТА: первая атака — защита с вероятностью {p_first * 100:.1f}%; "
            f"все {len(open_attacks)} открытые атаки — {p_all * 100:.1f}%"
        )
        if _transfer_is_legally_possible(state):
            ranks = {card.rank for card in state.table_cards}
            transfer_cards = [card for card in build_deck(state.deck_size) if card.rank in ranks]
            p_transfer = opponent_holds_any_probability(state, transfer_cards)
            result += f"; подходящая карта для перевода — {p_transfer * 100:.1f}%"
        return result + "."

    if state.phase in ("attack", "after_defense") and state.attacker == "opponent":
        allowed_ranks = (
            {card.rank for card in state.table_cards}
            if state.phase == "after_defense" and state.table_cards
            else None
        )
        distribution = _sampled_opponent_card_choices(state, allowed_ranks)
        if not distribution:
            return "ПРОГНОЗ: соперник не может сделать допустимый ход."
        choices: list[str] = []
        for card, probability in distribution:
            action = "бито" if card is None else full_card_name(card).upper()
            choices.append(f"{action} — {probability * 100:.1f}%")
        lead = "ПРОГНОЗ СЛЕДУЮЩЕЙ АТАКИ" if state.phase == "attack" else "ПРОГНОЗ ПОДКИДЫВАНИЯ"
        return (
            f"{lead}: " + "; ".join(choices)
            + ". Модель предполагает, что соперник выбирает самую дешёвую допустимую карту."
        )

    return None


def recommend_attack(state: GameState) -> Recommendation | None:
    if state.phase not in ("attack", "after_defense") or state.attacker != "you":
        return None

    if state.phase == "attack" and not state.table:
        candidates = list(state.your_hand)
    else:
        candidates = [card for card in state.your_hand if can_throw(card, state.table_cards)]

    if not candidates:
        return Recommendation(
            action="pass",
            card=None,
            score=0.0,
            probability=None,
            explanation="Нет карты подходящего достоинства для подкидывания. Завершайте атаку.",
        )

    if len(state.table) >= min(6, state.defender_hand_start):
        return Recommendation(
            action="pass",
            card=None,
            score=0.0,
            probability=None,
            explanation="Достигнут лимит подкидывания: нельзя превысить число карт защищающегося в начале раунда.",
        )

    options: list[Recommendation] = []
    for card in candidates:
        p_can_defend, expected_answer_cost = _sampled_response_cost(state, card)
        own_cost = _card_cost(card, state)
        no_answer_pressure = (1.0 - p_can_defend) * 4.0
        score = p_can_defend * expected_answer_cost + no_answer_pressure - own_cost * (1.0 + (1.0 - p_can_defend) * 0.5)
        options.append(Recommendation(
            action="attack",
            card=card,
            score=score,
            probability=p_can_defend,
            explanation=(
                f"Вероятность ответа соперника: {p_can_defend * 100:.1f}%; "
                f"средняя цена самого дешёвого ответа при наличии ответа: {expected_answer_cost:.1f}; "
                f"цена вашей карты: {own_cost:.1f}. Monte Carlo: до {DEFAULT_SAMPLES} выборок скрытой руки."
            ),
        ))

    best = max(options, key=lambda item: (item.score, -(card_value(item.card, state.deck_size) if item.card else 0)))
    if state.phase == "after_defense" and best.score <= 0.0:
        return Recommendation(
            action="pass",
            card=None,
            score=0.0,
            probability=None,
            explanation=(
                f"Подкидывание оценивается хуже сохранения карты (лучший вариант {best.card}: "
                f"оценка {best.score:.1f}). Рациональнее завершить атаку."
            ),
        )
    return best


def recommend_defense(state: GameState) -> Recommendation | None:
    if state.phase != "defend" or state.defender != "you":
        return None
    pair = state.open_pair
    if pair is None:
        return None

    open_pairs = [item for item in state.table if item.defense is None]
    open_attacks = [item.attack for item in open_pairs]
    assignment = _best_cover_assignment(state.your_hand, open_attacks, state)
    pickup_cost = _pickup_cost(state)
    if assignment is None:
        return Recommendation(
            action="take",
            card=None,
            score=-pickup_cost,
            probability=None,
            explanation=(
                f"Нельзя закрыть все {len(open_attacks)} открытые атаки разными картами из руки. "
                f"Оценка взятия стола: {pickup_cost:.1f}."
            ),
        )

    best = assignment[0]
    total_cost = sum(_card_cost(card, state) for card in assignment)
    if total_cost > pickup_cost:
        return Recommendation(
            action="take",
            card=None,
            score=-pickup_cost,
            probability=None,
            explanation=(
                f"Полная защита всех {len(open_attacks)} атак потребует карт общей условной ценой "
                f"{total_cost:.1f}; модель оценивает взятие стола дешевле ({pickup_cost:.1f})."
            ),
        )

    return Recommendation(
        action="defend",
        card=best,
        score=-total_cost,
        probability=None,
        explanation=(
            f"Карта {full_card_name(best)} — первый ход в самой дешёвой полной комбинации защиты "
            f"всех {len(open_attacks)} открытых атак (общая цена {total_cost:.1f})."
        ),
    )


def recommend_transfer(state: GameState) -> Recommendation | None:
    if state.phase != "defend" or state.defender != "you" or not _transfer_is_legally_possible(state):
        return None
    # Translation may add a card to a multi-card table, including one where
    # some earlier attacks have already been beaten. The original attacker
    # becomes the new defender and must have enough cards for the enlarged table.
    candidates = [
        card for card in state.your_hand
        if can_transfer(card, state.table_cards)
    ]
    if not candidates:
        return None
    options: list[Recommendation] = []
    for card in candidates:
        open_attacks = [pair.attack for pair in state.table if pair.defense is None]
        p_cover, expected_cost = _sampled_cover_all(state, open_attacks + [card])
        own_cost = _card_cost(card, state)
        # If the opponent cannot cover, they must pick up the table. If they
        # can, forcing them to spend their cheapest covering cards is a benefit.
        pickup_pressure = 8.0 + len(state.table_cards) * 2.0
        opponent_burden = p_cover * expected_cost + (1.0 - p_cover) * pickup_pressure
        score = opponent_burden - own_cost
        options.append(Recommendation(
            action="transfer",
            card=card,
            score=score,
            probability=p_cover,
            explanation=(
                f"После перевода соперник сможет полностью защититься с вероятностью {p_cover * 100:.1f}%. "
                f"Ожидаемая нагрузка на соперника: {opponent_burden:.1f}; "
                f"стоимость карты перевода: {own_cost:.1f}. Учитываются уже раскрытые карты."
            ),
        ))
    return max(options, key=lambda item: item.score)


def recommend(state: GameState) -> list[Recommendation]:
    results: list[Recommendation] = []

    # Once every visible attack is covered, always expose the explicit Bito
    # confirmation, even though the next formal turn belongs to the attacker.
    if state.table and state.all_table_defended:
        results.append(Recommendation(
            action="pass", card=None, score=0.0, probability=None,
            explanation="Все карты на столе закрыты. Нажми «БИТО», когда соперник закончил подкидывать.",
        ))
        if state.current_player != "you":
            return results

    if state.current_player != "you":
        return results
    if state.phase == "defend":
        defense = recommend_defense(state)
        transfer = recommend_transfer(state)
        if defense:
            results.append(defense)
        if transfer:
            results.append(transfer)
        # Show pickup as an explicit alternative even when a cheap full
        # defence exists; the user can compare both legal decisions.
        if state.defender == "you" and state.table and not any(
            item.action == "take" for item in results
        ):
            results.append(Recommendation(
                action="take", card=None, score=-_pickup_cost(state), probability=None,
                explanation=f"Можно взять весь стол ({len(state.table_cards)} карт), вместо траты карт на защиту.",
            ))
        results.sort(key=lambda item: item.score, reverse=True)
        return results
    attack = recommend_attack(state)
    if attack:
        results.append(attack)
    return results
