"""Non-replacement discard simulation (exact enumeration or fixed-seed Monte Carlo)."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from math import comb

from scarlet_vine.data import ScarletGambitDataset, load_dataset
from scarlet_vine.rules import (
    ActiveConfidant,
    Card,
    PlayContext,
    RuleModifiers,
    ScoringAssumptions,
    Suit,
    score_play,
)

# Confidants whose effects only apply outside hand-scoring (hand size, discards, economy, deck-add).
_NON_SCORING_CONFIDANT_IDS: frozenset[int] = frozenset({17, 21, 25, 39, 43, 48, 49, 50, 52, 53, 57})

# Fast O(1) hand-family bonuses used during Stage 1 screening so Confidant synergies steer discards!
# Maps confidant_id -> (included_hand_name, chips_add, mult_add, mult_mul)
_CONFIDANT_HAND_EFFECTS: dict[int, tuple[str, float, float, float]] = {
    5: ("One Pair", 0.0, 8.0, 1.0),
    6: ("Three of a Kind", 0.0, 12.0, 1.0),
    7: ("Two Pair", 0.0, 10.0, 1.0),
    8: ("Straight", 0.0, 12.0, 1.0),
    9: ("Flush", 0.0, 10.0, 1.0),
    10: ("One Pair", 50.0, 0.0, 1.0),
    11: ("Three of a Kind", 80.0, 0.0, 1.0),
    12: ("Two Pair", 60.0, 0.0, 1.0),
    13: ("Straight", 60.0, 0.0, 1.0),
    14: ("Flush", 60.0, 0.0, 1.0),
    19: ("Flush", 0.0, 0.0, 7.0),
    30: ("Straight", 0.0, 0.0, 8.0),
}

_HAND_INCLUDES: dict[str, tuple[str, ...]] = {
    "Straight Flush": ("Straight Flush", "Straight", "Flush"),
    "Four of a Kind": ("Four of a Kind", "Three of a Kind", "One Pair"),
    "Full House": ("Full House", "Three of a Kind", "One Pair"),
    "Flush": ("Flush",),
    "Straight": ("Straight",),
    "Three of a Kind": ("Three of a Kind", "One Pair"),
    "Two Pair": ("Two Pair", "One Pair"),
    "One Pair": ("One Pair",),
    "High Card": ("High Card",),
}


@dataclass(frozen=True)
class DiscardRecommendation:
    rank: int
    discard_indices: tuple[int, ...]
    discard_cards: tuple[Card, ...]
    keep_cards: tuple[Card, ...]
    clear_probability: float
    expected_best_score: float
    method: str  # "exact" or "monte_carlo"
    sample_count: int
    pace_probability: float = 0.0


def _build_hand_bonus_table(
    confidants: Sequence[ActiveConfidant],
) -> dict[str, tuple[float, float, float]]:
    """Precompute `(chips_add, mult_add, mult_mul)` per played hand type for fast screening."""
    table: dict[str, tuple[float, float, float]] = {}
    for hand_name, included in _HAND_INCLUDES.items():
        c_add = 0.0
        m_add = 0.0
        m_mul = 1.0
        for owned in confidants:
            eff = _CONFIDANT_HAND_EFFECTS.get(owned.confidant_id)
            if eff is not None and eff[0] in included:
                c_add += eff[1]
                m_add += eff[2]
                m_mul *= eff[3]
            elif owned.confidant_id == 40:
                m_add += 3.0 * len(confidants)
        table[hand_name] = (c_add, m_add, m_mul)
    return table


def _fast_best_score(
    cards: Sequence[Card],
    hand_levels: dict[str, int],
    ds: ScarletGambitDataset,
    bonuses: dict[str, tuple[float, float, float]],
    modifiers: RuleModifiers,
) -> int:
    """Fast O(1) evaluator supporting hand levels, Confidant hand bonuses, Clemency, Alliance, Leap of Faith."""

    def _eval(hand_name: str, card_chips: int) -> int:
        b_ch, b_mu = ds.hand_by_name(hand_name).values_at_level(hand_levels.get(hand_name, 1))
        c_add, m_add, m_mul = bonuses[hand_name]
        return round((b_ch + card_chips + c_add) * (b_mu + m_add) * m_mul)

    best = 0
    req = 4 if modifiers.clemency else 5
    max_gap = 2 if modifiers.leap_of_faith else 1

    # Flush / Straight Flush
    for suit in (Suit.ROSE, Suit.FEATHER, Suit.SNOWFLAKE, Suit.MOON):
        scards = [c for c in cards if c.matches_suit(suit, alliance=modifiers.alliance)]
        if len(scards) >= req:
            top_f = sorted(scards, key=lambda x: x.card_chips, reverse=True)[:5]
            best = max(best, _eval("Flush", sum(c.card_chips for c in top_f)))
            svals = sorted({int(c.rank) for c in scards} | ({1} if any(int(c.rank) == 14 for c in scards) else set()))
            for st in range(len(svals)):
                chain = [svals[st]]
                for nxt in range(st + 1, len(svals)):
                    d = svals[nxt] - chain[-1]
                    if 1 <= d <= max_gap:
                        if svals[nxt] == 14 and 1 in chain:
                            continue
                        chain.append(svals[nxt])
                    elif d > max_gap:
                        break
                if len(chain) >= req:
                    seq = [14 if r == 1 else r for r in chain[-5:]]
                    sf_chips = sum(11 if r == 14 else (10 if r >= 10 else r) for r in seq)
                    best = max(best, _eval("Straight Flush", sf_chips))

    # Rank groups
    by_rank: dict[int, list[Card]] = {}
    for c in cards:
        if not c.is_chaos:
            by_rank.setdefault(int(c.rank), []).append(c)
    groups = sorted(by_rank.items(), key=lambda kv: (len(kv[1]), kv[0]), reverse=True)
    c0 = len(groups[0][1]) if groups else 0
    c1 = len(groups[1][1]) if len(groups) > 1 else 0

    if c0 >= 4:
        best = max(best, _eval("Four of a Kind", sum(c.card_chips for c in groups[0][1][:4])))
    if c0 >= 3 and c1 >= 2:
        best = max(
            best,
            _eval(
                "Full House",
                sum(c.card_chips for c in groups[0][1][:3]) + sum(c.card_chips for c in groups[1][1][:2]),
            ),
        )
    if c0 >= 3:
        best = max(best, _eval("Three of a Kind", sum(c.card_chips for c in groups[0][1][:3])))
    if c0 >= 2 and c1 >= 2:
        best = max(
            best,
            _eval(
                "Two Pair",
                sum(c.card_chips for c in groups[0][1][:2]) + sum(c.card_chips for c in groups[1][1][:2]),
            ),
        )
    if c0 >= 2:
        best = max(best, _eval("One Pair", sum(c.card_chips for c in groups[0][1][:2])))
    if c0 >= 1:
        best = max(best, _eval("High Card", groups[0][1][0].card_chips))

    # Straight (handles Ace low and Leap of Faith)
    vals = sorted({int(c.rank) for c in cards if not c.is_chaos} | ({1} if any(int(c.rank) == 14 for c in cards if not c.is_chaos) else set()))
    best_st_chips = -1
    for st in range(len(vals)):
        chain = [vals[st]]
        for nxt in range(st + 1, len(vals)):
            d = vals[nxt] - chain[-1]
            if 1 <= d <= max_gap:
                if vals[nxt] == 14 and 1 in chain:
                    continue
                chain.append(vals[nxt])
            elif d > max_gap:
                break
        if len(chain) >= req:
            seq = [14 if r == 1 else r for r in chain[-5:]]
            st_chips = sum(11 if r == 14 else (10 if r >= 10 else r) for r in seq)
            if st_chips > best_st_chips:
                best_st_chips = st_chips
    if best_st_chips >= 0:
        best = max(best, _eval("Straight", best_st_chips))

    return best


def _top_candidate_plays(
    cards: Sequence[Card],
    modifiers: RuleModifiers,
) -> list[tuple[tuple[Card, ...], tuple[Card, ...]]]:
    """Extract <= 8 strong candidate plays (one per achievable hand family) instead of all 218."""
    n = len(cards)
    candidates: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()

    def _add(idxs: Sequence[int]) -> None:
        key = tuple(sorted(idxs))
        if 1 <= len(key) <= 5 and key not in seen:
            seen.add(key)
            candidates.append(key)

    by_rank: dict[int, list[int]] = {}
    for i, c in enumerate(cards):
        if not c.is_chaos:
            by_rank.setdefault(int(c.rank), []).append(i)
    groups = sorted(by_rank.items(), key=lambda kv: (len(kv[1]), kv[0]), reverse=True)

    if groups:
        g0 = groups[0][1]
        if len(g0) >= 4:
            _add(g0[:4])
        if len(groups) >= 2 and len(g0) >= 3 and len(groups[1][1]) >= 2:
            _add(g0[:3] + groups[1][1][:2])
        if len(g0) >= 3:
            _add(g0[:3])
        if len(groups) >= 2 and len(g0) >= 2 and len(groups[1][1]) >= 2:
            _add(g0[:2] + groups[1][1][:2])
        if len(g0) >= 2:
            _add(g0[:2])
        _add([g0[0]])

    req = 4 if modifiers.clemency else 5
    for suit in (Suit.ROSE, Suit.FEATHER, Suit.SNOWFLAKE, Suit.MOON):
        matched = [i for i, c in enumerate(cards) if c.matches_suit(suit, alliance=modifiers.alliance)]
        if len(matched) >= req:
            matched.sort(key=lambda i: cards[i].card_chips, reverse=True)
            _add(matched[:5])

    max_gap = 2 if modifiers.leap_of_faith else 1
    rank_to_idx: dict[int, int] = {}
    for i, c in enumerate(cards):
        if c.is_chaos:
            continue
        rv = int(c.rank)
        rank_to_idx.setdefault(rv, i)
        if rv == 14:
            rank_to_idx.setdefault(1, i)
    dvals = sorted(rank_to_idx.keys())
    best_chain: list[int] = []
    for st in range(len(dvals)):
        chain = [dvals[st]]
        for nxt in range(st + 1, len(dvals)):
            diff = dvals[nxt] - chain[-1]
            if 1 <= diff <= max_gap:
                if dvals[nxt] == 14 and 1 in chain:
                    continue
                chain.append(dvals[nxt])
            elif diff > max_gap:
                break
        if len(chain) >= req and len(chain[-5:]) >= len(best_chain):
            best_chain = chain[-5:]
    if best_chain:
        _add([rank_to_idx[rv] for rv in best_chain])

    out: list[tuple[tuple[Card, ...], tuple[Card, ...]]] = []
    for idxs in candidates:
        idx_set = set(idxs)
        played = tuple(cards[i] for i in idxs)
        held = tuple(cards[i] for i in range(n) if i not in idx_set)
        out.append((played, held))
    return out


def _best_score_for_hand(
    cards: Sequence[Card],
    *,
    plain_fast: bool,
    hand_levels: dict[str, int],
    bonuses: dict[str, tuple[float, float, float]],
    confidants: Sequence[ActiveConfidant],
    modifiers: RuleModifiers,
    context: PlayContext,
    assumptions: ScoringAssumptions,
    ds: ScarletGambitDataset,
) -> int:
    if plain_fast:
        return _fast_best_score(cards, hand_levels, ds, bonuses, modifiers)
    best = 0
    for played, held in _top_candidate_plays(cards, modifiers):
        sc = score_play(
            played,
            held,
            confidants=confidants,
            context=context,
            assumptions=assumptions,
            dataset=ds,
        ).total_score
        if sc > best:
            best = sc
    return best


def recommend_discards(
    hand: Sequence[Card],
    remaining_deck: Sequence[Card],
    *,
    target_score: int,
    per_play_goal: int | None = None,
    confidants: Sequence[ActiveConfidant] = (),
    context: PlayContext | None = None,
    assumptions: ScoringAssumptions | None = None,
    seed: int = 42,
    exact_limit: int = 1200,
    screen_samples: int = 250,
    refine_samples: int = 2000,
    max_discard: int = 5,
    top_k: int = 3,
    dataset: ScarletGambitDataset | None = None,
) -> list[DiscardRecommendation]:
    """Recommend best 1..5 card discard sets via non-replacement draws from `remaining_deck`.

    Uses exact enumeration when `comb(len(remaining_deck), k) <= exact_limit`,
    otherwise fixed-seed Monte Carlo sampling without replacement.
    """
    n_hand = len(hand)
    n_deck = len(remaining_deck)
    if n_hand == 0 or n_deck == 0:
        return []

    ds = dataset or load_dataset()
    ctx = context or PlayContext()
    cfg = assumptions or ScoringAssumptions()
    hand_levels = dict(ctx.hand_levels)
    modifiers = RuleModifiers.from_confidants(confidants)
    bonuses = _build_hand_bonus_table(confidants)
    pace_target = per_play_goal if per_play_goal is not None else target_score

    has_scoring_confidant = any(
        c.confidant_id not in _NON_SCORING_CONFIDANT_IDS or c.edition is not None
        for c in confidants
    )
    has_special_card = any(
        c.insignia is not None or c.edition is not None or c.bonus_chips != 0
        for c in (*hand, *remaining_deck)
    )
    plain_fast = (not has_scoring_confidant) and (not has_special_card)
    upper_k = min(max_discard, n_hand, n_deck)

    # Stage 1: fast Confidant-aware screening of all 1..upper_k discard subsets.
    rng_screen = random.Random(seed)
    shared_draws = [rng_screen.sample(remaining_deck, upper_k) for _ in range(screen_samples)]

    scored_candidates: list[tuple[float, float, float, tuple[int, ...]]] = []
    for k in range(1, upper_k + 1):
        for disc_idxs in combinations(range(n_hand), k):
            disc_set = set(disc_idxs)
            keep = [hand[i] for i in range(n_hand) if i not in disc_set]
            clears = 0
            paces = 0
            total_sc = 0
            for draw in shared_draws:
                sc = _fast_best_score(keep + draw[:k], hand_levels, ds, bonuses, modifiers)
                if sc >= target_score:
                    clears += 1
                if sc >= pace_target:
                    paces += 1
                total_sc += sc
            scored_candidates.append(
                (
                    clears / len(shared_draws),
                    paces / len(shared_draws),
                    total_sc / len(shared_draws),
                    disc_idxs,
                )
            )

    def _rank_key(clear_p: float, pace_p: float, exp_sc: float, n_disc: int) -> tuple:
        # When 1-shot clear is realistic (>=20%), weigh clear probability heavily;
        # on high-goal rounds (e.g. 1500+), maximize pace probability and expected score!
        primary = clear_p if clear_p >= 0.20 else 0.0
        return (primary, pace_p, exp_sc, clear_p, -n_disc)

    scored_candidates.sort(
        key=lambda item: _rank_key(item[0], item[1], item[2], len(item[3])),
        reverse=True,
    )
    shortlist = [item[3] for item in scored_candidates[: max(top_k * 2, 5)]]

    # Stage 2: exact evaluation (when small enough) or fixed-seed Monte Carlo with full scoring.
    eff_refine = refine_samples if plain_fast else min(refine_samples, 250)
    rng_refine = random.Random(seed + 1009)
    refine_draws = [rng_refine.sample(remaining_deck, upper_k) for _ in range(eff_refine)]

    refined: list[tuple[float, float, float, str, int, tuple[int, ...]]] = []
    for disc_idxs in shortlist:
        disc_set = set(disc_idxs)
        keep = [hand[i] for i in range(n_hand) if i not in disc_set]
        k = len(disc_idxs)
        total_combos = comb(n_deck, k)

        if total_combos <= exact_limit and (plain_fast or total_combos <= 250):
            clears = 0
            paces = 0
            total_sc = 0
            for draw in combinations(remaining_deck, k):
                sc = _best_score_for_hand(
                    keep + list(draw),
                    plain_fast=plain_fast,
                    hand_levels=hand_levels,
                    bonuses=bonuses,
                    confidants=confidants,
                    modifiers=modifiers,
                    context=ctx,
                    assumptions=cfg,
                    ds=ds,
                )
                if sc >= target_score:
                    clears += 1
                if sc >= pace_target:
                    paces += 1
                total_sc += sc
            refined.append(
                (
                    clears / total_combos,
                    paces / total_combos,
                    total_sc / total_combos,
                    "exact",
                    total_combos,
                    disc_idxs,
                )
            )
        else:
            clears = 0
            paces = 0
            total_sc = 0
            for draw in refine_draws:
                sc = _best_score_for_hand(
                    keep + draw[:k],
                    plain_fast=plain_fast,
                    hand_levels=hand_levels,
                    bonuses=bonuses,
                    confidants=confidants,
                    modifiers=modifiers,
                    context=ctx,
                    assumptions=cfg,
                    ds=ds,
                )
                if sc >= target_score:
                    clears += 1
                if sc >= pace_target:
                    paces += 1
                total_sc += sc
            refined.append(
                (
                    clears / eff_refine,
                    paces / eff_refine,
                    total_sc / eff_refine,
                    "monte_carlo",
                    eff_refine,
                    disc_idxs,
                )
            )

    refined.sort(
        key=lambda item: _rank_key(item[0], item[1], item[2], len(item[5])),
        reverse=True,
    )
    out: list[DiscardRecommendation] = []
    for rank_idx, (prob, pace_p, exp_sc, method, n_samples, disc_idxs) in enumerate(
        refined[:top_k], start=1
    ):
        disc_set = set(disc_idxs)
        out.append(
            DiscardRecommendation(
                rank=rank_idx,
                discard_indices=disc_idxs,
                discard_cards=tuple(hand[i] for i in disc_idxs),
                keep_cards=tuple(hand[i] for i in range(n_hand) if i not in disc_set),
                clear_probability=round(prob, 4),
                expected_best_score=round(exp_sc, 1),
                method=method,
                sample_count=n_samples,
                pace_probability=round(pace_p, 4),
            )
        )
    return out
