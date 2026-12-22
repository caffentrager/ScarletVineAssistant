"""Exhaustive play evaluation and ranking for Scarlet Vine Match."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from scarlet_vine.data import ScarletGambitDataset, load_dataset
from scarlet_vine.rules import (
    ActiveConfidant,
    Card,
    InsigniaType,
    PlayContext,
    ScoreResult,
    ScoringAssumptions,
    iter_play_combinations,
    score_play,
)


@dataclass(frozen=True)
class PlayRecommendation:
    rank: int
    result: ScoreResult
    clears_target: bool | None
    target_margin: int | None
    sacrifice_cards_played: int


def recommend_plays(
    hand: Sequence[Card],
    *,
    confidants: Sequence[ActiveConfidant] = (),
    context: PlayContext | None = None,
    assumptions: ScoringAssumptions | None = None,
    target_score: int | None = None,
    top_k: int = 5,
    preserve_sacrifice_when_clearing: bool = True,
    dataset: ScarletGambitDataset | None = None,
) -> list[PlayRecommendation]:
    """Evaluate all 1..5 card plays from `hand` and return the top `top_k` options."""
    if not hand:
        return []
    ds = dataset or load_dataset()
    ctx = context or PlayContext()
    cfg = assumptions or ScoringAssumptions()

    evaluated: list[tuple[ScoreResult, int]] = []
    for played, held in iter_play_combinations(hand):
        res = score_play(
            played,
            held,
            confidants=confidants,
            context=ctx,
            assumptions=cfg,
            dataset=ds,
        )
        sac_count = sum(
            1 for c in res.partition.scoring_cards if c.insignia is InsigniaType.SACRIFICE
        )
        evaluated.append((res, sac_count))

    def _sort_key(item: tuple[ScoreResult, int]) -> tuple:
        res, sac_count = item
        clears = target_score is not None and res.total_score >= target_score
        if target_score is not None and preserve_sacrifice_when_clearing:
            return (
                1 if clears else 0,
                -sac_count if clears else 0,
                res.total_score,
                -len(res.partition.played_cards),
            )
        return (
            1 if clears else 0,
            res.total_score,
            -sac_count,
            -len(res.partition.played_cards),
        )

    evaluated.sort(key=_sort_key, reverse=True)

    recommendations: list[PlayRecommendation] = []
    for idx, (res, sac_count) in enumerate(evaluated[:top_k], start=1):
        clears = None if target_score is None else (res.total_score >= target_score)
        margin = None if target_score is None else (res.total_score - target_score)
        recommendations.append(
            PlayRecommendation(
                rank=idx,
                result=res,
                clears_target=clears,
                target_margin=margin,
                sacrifice_cards_played=sac_count,
            )
        )
    return recommendations
