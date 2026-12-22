"""Rule engine for Scarlet Vine Match (combinations, hand evaluation, scoring)."""

from .cards import (
    ActiveConfidant,
    Card,
    EditionType,
    HandPartition,
    InsigniaType,
    Rank,
    Suit,
    standard_deck,
)
from .combinations import count_play_combinations, iter_play_combinations
from .hands import HandEvaluation, RuleModifiers, evaluate_hand
from .scoring import (
    EncoreRetriggerScope,
    PlayContext,
    SacrificeStackingMode,
    ScoreResult,
    ScoreStep,
    ScoringAssumptions,
    score_play,
)

__all__ = [
    "ActiveConfidant",
    "Card",
    "EditionType",
    "EncoreRetriggerScope",
    "HandEvaluation",
    "HandPartition",
    "InsigniaType",
    "PlayContext",
    "Rank",
    "RuleModifiers",
    "SacrificeStackingMode",
    "ScoreResult",
    "ScoreStep",
    "ScoringAssumptions",
    "Suit",
    "count_play_combinations",
    "evaluate_hand",
    "iter_play_combinations",
    "score_play",
    "standard_deck",
]
