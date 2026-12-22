"""Hand classification and scoring/unscored/held card partitioning."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from .cards import ActiveConfidant, Card, HandPartition, Rank, Suit

CONFIDANT_RADIATIO = 15
CONFIDANT_CLEMENCY = 18
CONFIDANT_ALLIANCE = 20
CONFIDANT_LEAP_OF_FAITH = 29
CONFIDANT_ENSEMBLE = 31


@dataclass(frozen=True)
class RuleModifiers:
    radiatio: bool = False
    clemency: bool = False
    alliance: bool = False
    leap_of_faith: bool = False
    ensemble: bool = False

    @classmethod
    def from_confidants(cls, confidants: Sequence[ActiveConfidant]) -> RuleModifiers:
        ids = {c.confidant_id for c in confidants}
        return cls(
            radiatio=CONFIDANT_RADIATIO in ids,
            clemency=CONFIDANT_CLEMENCY in ids,
            alliance=CONFIDANT_ALLIANCE in ids,
            leap_of_faith=CONFIDANT_LEAP_OF_FAITH in ids,
            ensemble=CONFIDANT_ENSEMBLE in ids,
        )


@dataclass(frozen=True)
class HandEvaluation:
    hand_name: str
    hand_type: int
    partition: HandPartition
    contained_hands: frozenset[str]


def _find_flush_indices(played: Sequence[Card], modifiers: RuleModifiers) -> list[int]:
    required = 4 if modifiers.clemency else 5
    best: list[int] = []
    for suit in (Suit.ROSE, Suit.FEATHER, Suit.SNOWFLAKE, Suit.MOON):
        matched = [
            idx
            for idx, card in enumerate(played)
            if card.matches_suit(suit, alliance=modifiers.alliance)
        ]
        if len(matched) >= required and len(matched) > len(best):
            best = matched
    return best


def _find_straight_indices(played: Sequence[Card], modifiers: RuleModifiers) -> list[int]:
    required = 4 if modifiers.clemency else 5
    max_gap = 2 if modifiers.leap_of_faith else 1

    # Map rank values (supporting Ace as both 14 and 1) to card indices.
    rank_to_indices: dict[int, list[int]] = {}
    for idx, card in enumerate(played):
        if card.is_chaos:
            continue
        rank_to_indices.setdefault(int(card.rank), []).append(idx)
        if card.rank is Rank.ACE:
            rank_to_indices.setdefault(1, []).append(idx)

    distinct_values = sorted(rank_to_indices.keys())
    if len(distinct_values) < required:
        return []

    best_chain: list[int] = []
    n = len(distinct_values)
    for start in range(n):
        chain = [distinct_values[start]]
        for nxt in range(start + 1, n):
            diff = distinct_values[nxt] - chain[-1]
            if 1 <= diff <= max_gap:
                # Prevent Ace from appearing as both 1 and 14 in the same straight.
                if distinct_values[nxt] == 14 and 1 in chain:
                    continue
                chain.append(distinct_values[nxt])
            elif diff > max_gap:
                break
        if len(chain) >= required:
            # Take highest-ranking suffix if longer than required, or keep all if <= 5.
            candidate = chain[-5:]
            if len(candidate) > len(best_chain) or (
                len(candidate) == len(best_chain) and candidate[-1] > best_chain[-1]
            ):
                best_chain = candidate

    if not best_chain:
        return []

    chosen: list[int] = []
    seen_cards: set[int] = set()
    for rank_val in best_chain:
        for idx in rank_to_indices[rank_val]:
            if idx not in seen_cards:
                chosen.append(idx)
                seen_cards.add(idx)
                break
    return sorted(chosen)


def _rank_groups(played: Sequence[Card]) -> list[tuple[int, Rank, list[int]]]:
    by_rank: dict[Rank, list[int]] = {}
    for idx, card in enumerate(played):
        if card.is_chaos:
            continue
        by_rank.setdefault(card.rank, []).append(idx)
    groups = [(len(idxs), rank, idxs) for rank, idxs in by_rank.items()]
    groups.sort(key=lambda item: (item[0], int(item[1])), reverse=True)
    return groups


def evaluate_hand(
    played_cards: Sequence[Card],
    held_cards: Sequence[Card] = (),
    *,
    modifiers: RuleModifiers | None = None,
) -> HandEvaluation:
    """Classify 1..5 played cards and partition into scoring, unscored, and held."""
    if not (1 <= len(played_cards) <= 5):
        raise ValueError(f"Must play between 1 and 5 cards, got {len(played_cards)}")

    mods = modifiers or RuleModifiers()
    groups = _rank_groups(played_cards)
    counts = [g[0] for g in groups]

    flush_indices = _find_flush_indices(played_cards, mods)
    straight_indices = _find_straight_indices(played_cards, mods)

    has_flush = bool(flush_indices)
    has_straight = bool(straight_indices)
    has_four = bool(counts) and counts[0] >= 4
    has_three = bool(counts) and counts[0] >= 3
    has_full_house = len(counts) >= 2 and counts[0] >= 3 and counts[1] >= 2
    has_two_pair = len(counts) >= 2 and counts[0] >= 2 and counts[1] >= 2
    has_one_pair = bool(counts) and counts[0] >= 2

    contained: set[str] = {"High Card"}
    if has_one_pair:
        contained.add("One Pair")
    if has_two_pair:
        contained.add("Two Pair")
    if has_three:
        contained.add("Three of a Kind")
    if has_full_house:
        contained.add("Full House")
    if has_four:
        contained.add("Four of a Kind")
    if has_straight:
        contained.add("Straight")
    if has_flush:
        contained.add("Flush")
    if has_straight and has_flush:
        contained.add("Straight Flush")

    if has_straight and has_flush:
        hand_name, hand_type = "Straight Flush", 4
        scoring_idx_set = set(flush_indices) | set(straight_indices)
    elif has_four:
        hand_name, hand_type = "Four of a Kind", 5
        scoring_idx_set = set(groups[0][2][:4])
    elif has_full_house:
        hand_name, hand_type = "Full House", 6
        scoring_idx_set = set(groups[0][2][:3]) | set(groups[1][2][:2])
    elif has_flush:
        hand_name, hand_type = "Flush", 7
        scoring_idx_set = set(flush_indices)
    elif has_straight:
        hand_name, hand_type = "Straight", 8
        scoring_idx_set = set(straight_indices)
    elif has_three:
        hand_name, hand_type = "Three of a Kind", 9
        scoring_idx_set = set(groups[0][2][:3])
    elif has_two_pair:
        hand_name, hand_type = "Two Pair", 10
        scoring_idx_set = set(groups[0][2][:2]) | set(groups[1][2][:2])
    elif has_one_pair:
        hand_name, hand_type = "One Pair", 11
        scoring_idx_set = set(groups[0][2][:2])
    else:
        hand_name, hand_type = "High Card", 12
        if groups:
            scoring_idx_set = {groups[0][2][0]}
        else:
            scoring_idx_set = set()

    # Chaos cards always score; Radiatio causes every played card to score.
    for idx, card in enumerate(played_cards):
        if card.is_chaos or mods.radiatio:
            scoring_idx_set.add(idx)

    scoring_cards = tuple(
        card for idx, card in enumerate(played_cards) if idx in scoring_idx_set
    )
    unscored_cards = tuple(
        card for idx, card in enumerate(played_cards) if idx not in scoring_idx_set
    )

    return HandEvaluation(
        hand_name=hand_name,
        hand_type=hand_type,
        partition=HandPartition(
            scoring_cards=scoring_cards,
            unscored_played_cards=unscored_cards,
            held_cards=tuple(held_cards),
        ),
        contained_hands=frozenset(contained),
    )


def suit_counts(cards: Sequence[Card]) -> Counter[Suit]:
    return Counter(card.suit for card in cards if not card.is_chaos)
