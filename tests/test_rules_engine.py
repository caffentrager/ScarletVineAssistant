"""Rule engine tests covering ROADMAP.md Section 2 verification criteria."""

from __future__ import annotations

import pytest

from scarlet_vine.rules import (
    ActiveConfidant,
    Card,
    EditionType,
    EncoreRetriggerScope,
    InsigniaType,
    PlayContext,
    RuleModifiers,
    SacrificeStackingMode,
    ScoringAssumptions,
    count_play_combinations,
    evaluate_hand,
    iter_play_combinations,
    score_play,
    standard_deck,
)


def _cards(*keys: str) -> tuple[Card, ...]:
    return tuple(Card.from_deck_key(k) for k in keys)


@pytest.mark.parametrize(
    ("hand_size", "expected_count"),
    [
        (8, 218),
        (9, 381),
        (10, 637),
    ],
)
def test_play_combination_counts_match_roadmap(hand_size: int, expected_count: int) -> None:
    hand = standard_deck()[:hand_size]
    assert count_play_combinations(hand_size) == expected_count

    enumerated = list(iter_play_combinations(hand))
    assert len(enumerated) == expected_count
    seen_plays: set[tuple[str, ...]] = set()
    for played, held in enumerated:
        assert 1 <= len(played) <= 5
        assert len(played) + len(held) == hand_size
        play_keys = tuple(c.deck_key for c in played)
        assert play_keys not in seen_plays
        seen_plays.add(play_keys)


def test_partition_separates_scoring_unscored_and_held_cards() -> None:
    played = _cards("Rose-K", "Moon-K", "Feather-9", "Snowflake-4", "Rose-2")
    held = _cards("Moon-A", "Feather-Q", "Snowflake-7")

    ev = evaluate_hand(played, held)
    assert ev.hand_name == "One Pair"
    assert [c.deck_key for c in ev.partition.scoring_cards] == ["Rose-K", "Moon-K"]
    assert [c.deck_key for c in ev.partition.unscored_played_cards] == [
        "Feather-9",
        "Snowflake-4",
        "Rose-2",
    ]
    assert [c.deck_key for c in ev.partition.held_cards] == [
        "Moon-A",
        "Feather-Q",
        "Snowflake-7",
    ]

    # Radiatio (#15): every card played counts toward score.
    ev_rad = evaluate_hand(played, held, modifiers=RuleModifiers(radiatio=True))
    assert len(ev_rad.partition.scoring_cards) == 5
    assert len(ev_rad.partition.unscored_played_cards) == 0


def test_chaos_card_always_scores_without_forming_rank_or_suit() -> None:
    chaos = Card.from_deck_key("Rose-2", insignia=InsigniaType.CHAOS)
    played = (Card.from_deck_key("Moon-A"), chaos)
    ev = evaluate_hand(played)
    assert ev.hand_name == "High Card"
    assert ev.partition.scoring_cards == played
    assert ev.partition.unscored_played_cards == ()

    res = score_play(played)
    # High Card Lv.1 (10 x 1) + Ace (+11) + Chaos (+50) = 71 x 1
    assert res.chips == 71
    assert res.mult == 1
    assert res.total_score == 71


def test_all_nine_hands_and_rule_modifiers() -> None:
    cases = [
        (_cards("Rose-10", "Rose-J", "Rose-Q", "Rose-K", "Rose-A"), "Straight Flush"),
        (_cards("Rose-A", "Rose-2", "Rose-3", "Rose-4", "Rose-5"), "Straight Flush"),
        (_cards("Rose-9", "Feather-9", "Snowflake-9", "Moon-9", "Rose-2"), "Four of a Kind"),
        (_cards("Rose-8", "Feather-8", "Snowflake-8", "Moon-3", "Rose-3"), "Full House"),
        (_cards("Moon-A", "Moon-J", "Moon-9", "Moon-6", "Moon-2"), "Flush"),
        (_cards("Rose-5", "Feather-6", "Snowflake-7", "Moon-8", "Rose-9"), "Straight"),
        (_cards("Rose-7", "Feather-7", "Snowflake-7", "Moon-K", "Rose-2"), "Three of a Kind"),
        (_cards("Rose-Q", "Feather-Q", "Snowflake-5", "Moon-5", "Rose-A"), "Two Pair"),
        (_cards("Rose-J", "Feather-J", "Snowflake-9", "Moon-4", "Rose-2"), "One Pair"),
        (_cards("Rose-A", "Feather-10", "Snowflake-8", "Moon-5", "Rose-2"), "High Card"),
    ]
    for played, expected in cases:
        assert evaluate_hand(played).hand_name == expected

    # Clemency (#18): 4-card Flush & 4-card Straight.
    four_flush = _cards("Rose-A", "Rose-9", "Rose-6", "Rose-2", "Moon-K")
    assert evaluate_hand(four_flush, modifiers=RuleModifiers(clemency=True)).hand_name == "Flush"

    # Alliance (#20): Snowflake & Rose share suit; Moon & Feather share suit.
    mixed_red = _cards("Snowflake-A", "Rose-J", "Snowflake-8", "Rose-5", "Snowflake-2")
    assert evaluate_hand(mixed_red, modifiers=RuleModifiers(alliance=True)).hand_name == "Flush"

    # Leap of Faith (#29): 1-rank leeway in Straights.
    gapped_straight = _cards("Rose-2", "Feather-4", "Snowflake-6", "Moon-7", "Rose-9")
    assert (
        evaluate_hand(gapped_straight, modifiers=RuleModifiers(leap_of_faith=True)).hand_name
        == "Straight"
    )

    # Morph insignia counts as any suit.
    morph_flush = (
        *_cards("Feather-A", "Feather-Q", "Feather-8", "Feather-3"),
        Card.from_deck_key("Moon-5", insignia=InsigniaType.MORPH),
    )
    assert evaluate_hand(morph_flush).hand_name == "Flush"


def test_hand_level_and_confidant_slot_order_trace() -> None:
    flush = _cards("Rose-A", "Rose-K", "Rose-9", "Rose-6", "Rose-2")
    held = (Card.from_deck_key("Moon-4", insignia=InsigniaType.LURK),)
    ctx = PlayContext(hand_levels={"Flush": 3})

    # Family Crown (#9: +10 Integrity) BEFORE Family Ties (#19: x7 Integrity)
    order_add_then_mul = score_play(
        flush,
        held,
        confidants=(ActiveConfidant(9), ActiveConfidant(19)),
        context=ctx,
    )
    # Family Ties (#19: x7 Integrity) BEFORE Family Crown (#9: +10 Integrity)
    order_mul_then_add = score_play(
        flush,
        held,
        confidants=(ActiveConfidant(19), ActiveConfidant(9)),
        context=ctx,
    )

    # Flush Lv.3: chips = 50 + 2*15 = 80, mult = 6 + 2*3 = 12
    # Cards: 11 + 10 + 9 + 6 + 2 = 38 -> chips = 118
    # Held Lurk: mult = 12 * 1.5 = 18
    # Order A: (18 + 10) * 7 = 196 -> 118 * 196 = 23128
    # Order B: (18 * 7) + 10 = 136 -> 118 * 136 = 16048
    assert order_add_then_mul.chips == 118
    assert order_add_then_mul.mult == 196
    assert order_add_then_mul.total_score == 23128

    assert order_mul_then_add.chips == 118
    assert order_mul_then_add.mult == 136
    assert order_mul_then_add.total_score == 16048

    stages = [s.stage for s in order_add_then_mul.steps]
    assert stages[0] == "hand_level"
    assert "held_card" in stages
    assert stages.index("held_card") < stages.index("confidant")


def test_sacrifice_stacking_separated_by_assumption() -> None:
    played = (
        Card.from_deck_key("Rose-9", insignia=InsigniaType.SACRIFICE),
        Card.from_deck_key("Moon-9", insignia=InsigniaType.SACRIFICE),
    )
    # One Pair Lv.1: 30 chips, 2 mult; two 9s -> 48 chips.
    res_mul = score_play(
        played,
        assumptions=ScoringAssumptions(sacrifice_stacking=SacrificeStackingMode.MULTIPLICATIVE),
    )
    res_add = score_play(
        played,
        assumptions=ScoringAssumptions(sacrifice_stacking=SacrificeStackingMode.ADDITIVE_BONUS),
    )
    res_cap = score_play(
        played,
        assumptions=ScoringAssumptions(sacrifice_stacking=SacrificeStackingMode.SINGLE_CAP),
    )

    assert res_mul.mult == 8.0  # 2 * 2 * 2
    assert res_add.mult == 6.0  # 2 * (1 + 2)
    assert res_cap.mult == 4.0  # 2 * 2 (capped once)
    assert res_mul.total_score > res_add.total_score > res_cap.total_score


def test_encore_retrigger_separated_by_assumption() -> None:
    # Single Face card (King) with Seize (+30 Chips) + Grand Debut (#33: Face +6 Integrity) + Encore (#34)
    played = (Card.from_deck_key("Rose-K", insignia=InsigniaType.SEIZE, edition=EditionType.FEAR),)
    confs = (ActiveConfidant(33), ActiveConfidant(34))

    res_full = score_play(
        played,
        confidants=confs,
        assumptions=ScoringAssumptions(
            encore_retrigger_scope=EncoreRetriggerScope.FULL_CARD_AND_ON_SCORE_CONFIDANTS
        ),
    )
    res_card_only = score_play(
        played,
        confidants=confs,
        assumptions=ScoringAssumptions(
            encore_retrigger_scope=EncoreRetriggerScope.CARD_EFFECTS_ONLY
        ),
    )
    res_base_only = score_play(
        played,
        confidants=confs,
        assumptions=ScoringAssumptions(
            encore_retrigger_scope=EncoreRetriggerScope.BASE_CHIPS_ONLY
        ),
    )

    # High Card Lv.1: 10 chips, 1 mult. King=10, Seize=30, Fear=50.
    # Full: chips = 10 + 2*(10+30+50) = 190, mult = 1 + 2*6 = 13
    assert (res_full.chips, res_full.mult) == (190.0, 13.0)
    # Card effects only: chips = 10 + 2*(10+30+50) = 190, mult = 1 + 6 = 7
    assert (res_card_only.chips, res_card_only.mult) == (190.0, 7.0)
    # Base chips only: chips = 10 + (10+30+50) + 10 = 110, mult = 1 + 6 = 7
    assert (res_base_only.chips, res_base_only.mult) == (110.0, 7.0)


def test_unresolved_placeholder_emits_warning_and_override_applies() -> None:
    played = _cards("Rose-K")
    res_warn = score_play(played, confidants=(ActiveConfidant(35),))
    assert any("Coronation" in w for w in res_warn.warnings)
    assert res_warn.mult == 1.0

    res_override = score_play(
        played,
        confidants=(ActiveConfidant(35),),
        assumptions=ScoringAssumptions(placeholder_overrides={"coronation_x": 2.0}),
    )
    assert res_override.warnings == ()
    assert res_override.mult == 2.0
