"""CLI helper to exhaustively evaluate and rank all 1..5 card plays for a hand.

Card token format:
    Suit-Rank[:Insignia][:Edition]
    Examples: Rose-A, Moon-K:Sacrifice, Feather-10:Seize:Fear, Snowflake-J::Delight

Confidant token format:
    id[@stacks][:Edition]
    Examples: 9, 19, 34, 22@5, 40:Delight

Usage:
    python scripts/analyze_hand.py \
      --hand "Rose-A,Rose-K,Rose-9,Rose-6,Rose-2,Moon-Q,Feather-J,Snowflake-4" \
      --confidants "9,19" --levels "Flush=3" --target 10000
"""

from __future__ import annotations

import argparse

from scarlet_vine.advisor import recommend_plays
from scarlet_vine.data import load_dataset
from scarlet_vine.rules import (
    ActiveConfidant,
    Card,
    EditionType,
    InsigniaType,
    PlayContext,
    count_play_combinations,
)


def _parse_card(token: str) -> Card:
    parts = [p.strip() for p in token.split(":")]
    deck_key = parts[0]
    insignia = InsigniaType(parts[1]) if len(parts) >= 2 and parts[1] else None
    edition = EditionType(parts[2]) if len(parts) >= 3 and parts[2] else None
    return Card.from_deck_key(deck_key, insignia=insignia, edition=edition)


def _parse_confidant(token: str) -> ActiveConfidant:
    parts = [p.strip() for p in token.split(":")]
    id_part = parts[0]
    edition = EditionType(parts[1]) if len(parts) >= 2 and parts[1] else None
    if "@" in id_part:
        cid_str, stack_str = id_part.split("@", 1)
        return ActiveConfidant(int(cid_str), edition=edition, stack_count=float(stack_str))
    return ActiveConfidant(int(id_part), edition=edition)


def _parse_levels(raw: str | None) -> dict[str, int]:
    if not raw:
        return {}
    levels: dict[str, int] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        name, lv = entry.split("=", 1)
        levels[name.strip()] = int(lv.strip())
    return levels


def main() -> None:
    parser = argparse.ArgumentParser(description="Recommend best Scarlet Vine Match plays.")
    parser.add_argument("--hand", required=True, help="Comma-separated cards in hand.")
    parser.add_argument("--confidants", default="", help="Comma-separated Confidant IDs in slot order.")
    parser.add_argument("--levels", default="", help="Comma-separated HandName=Level overrides.")
    parser.add_argument("--discards", type=int, default=0, help="Remaining discards.")
    parser.add_argument("--plays-left-after", type=int, default=1, help="Plays left after this play.")
    parser.add_argument("--target", type=int, default=None, help="Remaining score needed to clear round.")
    parser.add_argument("--top", type=int, default=5, help="Number of top plays to show.")
    parser.add_argument("--trace", action="store_true", help="Print full step-by-step trace for #1.")
    args = parser.parse_args()

    hand = tuple(_parse_card(tok) for tok in args.hand.split(",") if tok.strip())
    confidants = tuple(_parse_confidant(tok) for tok in args.confidants.split(",") if tok.strip())
    ctx = PlayContext(
        hand_levels=_parse_levels(args.levels),
        discards_remaining=args.discards,
        plays_remaining_after_this=args.plays_left_after,
    )
    ds = load_dataset()
    recs = recommend_plays(
        hand,
        confidants=confidants,
        context=ctx,
        target_score=args.target,
        top_k=args.top,
        dataset=ds,
    )

    total_combos = count_play_combinations(len(hand))
    print(f"Hand size: {len(hand)} ({total_combos} combinations evaluated)")
    if confidants:
        names = [ds.confidant_by_id(c.confidant_id).name or f"#{c.confidant_id}" for c in confidants]
        print(f"Confidants: {', '.join(names)}")
    print()

    for rec in recs:
        r = rec.result
        played_str = ", ".join(c.deck_key for c in r.partition.played_cards)
        status = ""
        if rec.clears_target is not None:
            flag = "CLEAR" if rec.clears_target else "SHORT"
            status = f" | {flag} ({rec.target_margin:+d})"
        print(
            f"#{rec.rank} [{r.hand_name} Lv.{r.hand_level}] {r.total_score:,} "
            f"({r.chips:g} x {r.mult:g}){status} -> Play: [{played_str}]"
        )
        if r.warnings:
            for w in r.warnings:
                print(f"    WARNING: {w}")

    if args.trace and recs:
        print("\n=== #1 Score Trace ===")
        for step in recs[0].result.steps:
            print(
                f"  [{step.stage}] {step.source}: {step.detail} "
                f"=> {step.chips_after:g} x {step.mult_after:g}"
            )


if __name__ == "__main__":
    main()
