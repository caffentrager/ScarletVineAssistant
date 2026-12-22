"""Exhaustive 1-to-5-card play combination enumeration."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import combinations
from math import comb

from .cards import Card


def count_play_combinations(
    hand_size: int,
    *,
    min_cards: int = 1,
    max_cards: int = 5,
) -> int:
    """Return the exact number of 1..5 card plays from a hand of size `hand_size`.

    Roadmap verification targets:
    - 8 cards -> 218
    - 9 cards -> 381
    - 10 cards -> 637
    """
    if hand_size < 0:
        raise ValueError(f"hand_size must be >= 0, got {hand_size}")
    upper = min(hand_size, max_cards)
    if upper < min_cards:
        return 0
    return sum(comb(hand_size, k) for k in range(min_cards, upper + 1))


def iter_play_combinations(
    hand: Sequence[Card],
    *,
    min_cards: int = 1,
    max_cards: int = 5,
) -> Iterator[tuple[tuple[Card, ...], tuple[Card, ...]]]:
    """Yield `(played_cards, held_cards)` for every valid play subset of `hand`."""
    n = len(hand)
    upper = min(n, max_cards)
    indices = range(n)
    for k in range(min_cards, upper + 1):
        for chosen in combinations(indices, k):
            chosen_set = set(chosen)
            played = tuple(hand[i] for i in chosen)
            held = tuple(hand[i] for i in indices if i not in chosen_set)
            yield played, held
