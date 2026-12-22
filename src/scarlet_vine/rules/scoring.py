"""Ordered, assumption-aware score engine backed by Hideout Guides data."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

from scarlet_vine.data import ScarletGambitDataset, load_dataset

from .cards import ActiveConfidant, Card, EditionType, HandPartition, InsigniaType, Rank, Suit
from .hands import RuleModifiers, evaluate_hand


class SacrificeStackingMode(str, Enum):
    """How multiple Sacrifice (헌정, ×2 Integrity) triggers stack in a single play."""

    MULTIPLICATIVE = "multiplicative"
    ADDITIVE_BONUS = "additive_bonus"
    SINGLE_CAP = "single_cap"


class EncoreRetriggerScope(str, Enum):
    """What effects Encore (앙코르) retriggers when a Face card scores."""

    FULL_CARD_AND_ON_SCORE_CONFIDANTS = "full_card_and_on_score_confidants"
    CARD_EFFECTS_ONLY = "card_effects_only"
    BASE_CHIPS_ONLY = "base_chips_only"


@dataclass(frozen=True)
class ScoringAssumptions:
    """Explicit assumption profile separating Sacrifice stacking and Encore retriggers."""

    sacrifice_stacking: SacrificeStackingMode = SacrificeStackingMode.MULTIPLICATIVE
    encore_retrigger_scope: EncoreRetriggerScope = (
        EncoreRetriggerScope.FULL_CARD_AND_ON_SCORE_CONFIDANTS
    )
    # Explicit overrides for upstream 'X' placeholder values in Hideout Guides data.
    # Keys: "wax_collector_x", "odd_supremacy_x", "even_supremacy_x",
    #       "coronation_x", "wonder_crown_x".
    placeholder_overrides: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PlayContext:
    hand_levels: Mapping[str, int] = field(default_factory=dict)
    discards_remaining: int = 0
    plays_remaining_after_this: int = 0
    deck_chaos_cards: int = 0
    deck_insignia_cards: int = 0


@dataclass(frozen=True)
class ScoreStep:
    stage: str
    source: str
    detail: str
    chips_delta: float
    mult_delta: float
    mult_factor: float
    chips_after: float
    mult_after: float


@dataclass(frozen=True)
class ScoreResult:
    hand_name: str
    hand_type: int
    hand_level: int
    partition: HandPartition
    contained_hands: frozenset[str]
    chips: float
    mult: float
    total_score: int
    steps: tuple[ScoreStep, ...]
    warnings: tuple[str, ...]
    assumptions: ScoringAssumptions


def _extra_retriggers_for_card(
    card: Card,
    confidants: Sequence[ActiveConfidant],
    modifiers: RuleModifiers,
    assumptions: ScoringAssumptions,
    warnings: list[str],
) -> int:
    extra = 0
    for owned in confidants:
        if owned.confidant_id == 34 and card.is_face_card(ensemble=modifiers.ensemble):
            extra += 1
        elif owned.confidant_id == 26 and not card.is_chaos and card.rank.is_odd:
            if "odd_supremacy_x" in assumptions.placeholder_overrides:
                extra += int(assumptions.placeholder_overrides["odd_supremacy_x"])
            else:
                warnings.append(
                    "Confidant #26 (Odd Supremacy) has unresolved 'X'; set placeholder_overrides['odd_supremacy_x']."
                )
        elif owned.confidant_id == 27 and not card.is_chaos and card.rank.is_even:
            if "even_supremacy_x" in assumptions.placeholder_overrides:
                extra += int(assumptions.placeholder_overrides["even_supremacy_x"])
            else:
                warnings.append(
                    "Confidant #27 (Even Supremacy) has unresolved 'X'; set placeholder_overrides['even_supremacy_x']."
                )
    return extra


def score_play(
    played_cards: Sequence[Card],
    held_cards: Sequence[Card] = (),
    *,
    confidants: Sequence[ActiveConfidant] = (),
    context: PlayContext | None = None,
    assumptions: ScoringAssumptions | None = None,
    dataset: ScarletGambitDataset | None = None,
) -> ScoreResult:
    """Evaluate a play and record hand level, card, held, and Confidant effects in order."""
    ds = dataset or load_dataset()
    ctx = context or PlayContext()
    cfg = assumptions or ScoringAssumptions()
    mods = RuleModifiers.from_confidants(confidants)

    evaluation = evaluate_hand(played_cards, held_cards, modifiers=mods)
    hand_def = ds.hand_by_name(evaluation.hand_name)
    hand_level = int(ctx.hand_levels.get(evaluation.hand_name, 1))
    base_chips, base_mult = hand_def.values_at_level(hand_level)

    chips = float(base_chips)
    mult = float(base_mult)
    steps: list[ScoreStep] = []
    warnings: list[str] = []

    def record(
        stage: str,
        source: str,
        detail: str,
        *,
        chips_delta: float = 0.0,
        mult_delta: float = 0.0,
        mult_factor: float = 1.0,
    ) -> None:
        nonlocal chips, mult
        chips += chips_delta
        mult += mult_delta
        if mult_factor != 1.0:
            mult *= mult_factor
        steps.append(
            ScoreStep(
                stage=stage,
                source=source,
                detail=detail,
                chips_delta=chips_delta,
                mult_delta=mult_delta,
                mult_factor=mult_factor,
                chips_after=chips,
                mult_after=mult,
            )
        )

    # 1. Hand base level
    steps.append(
        ScoreStep(
            stage="hand_level",
            source=f"{hand_def.name} (Lv.{hand_level})",
            detail=f"Base {base_chips} Chips × {base_mult} Integrity",
            chips_delta=float(base_chips),
            mult_delta=float(base_mult),
            mult_factor=1.0,
            chips_after=chips,
            mult_after=mult,
        )
    )

    sacrifice_triggers = 0

    # 2. Scoring played cards (with retriggers & on-score confidants)
    for card in evaluation.partition.scoring_cards:
        extra_triggers = _extra_retriggers_for_card(card, confidants, mods, cfg, warnings)
        total_triggers = 1 + extra_triggers

        for trig_idx in range(total_triggers):
            is_retrigger = trig_idx > 0
            trig_label = f" [retrigger #{trig_idx}]" if is_retrigger else ""
            card_label = f"{card.deck_key}{trig_label}"

            # 2a. Card base chips (always triggered)
            record(
                "card_score",
                card_label,
                f"Card base +{card.card_chips} Chips",
                chips_delta=float(card.card_chips),
            )

            # 2b. Card Insignia & Edition
            apply_card_effects = (
                not is_retrigger
                or cfg.encore_retrigger_scope is not EncoreRetriggerScope.BASE_CHIPS_ONLY
            )
            if apply_card_effects:
                if card.insignia is InsigniaType.SEIZE:
                    record("card_insignia", card_label, "Seize +30 Chips", chips_delta=30.0)
                elif card.insignia is InsigniaType.BELLOW:
                    record("card_insignia", card_label, "Bellow +4 Integrity", mult_delta=4.0)
                elif card.insignia is InsigniaType.SACRIFICE:
                    sacrifice_triggers += 1
                    if cfg.sacrifice_stacking is SacrificeStackingMode.MULTIPLICATIVE:
                        record(
                            "card_insignia",
                            card_label,
                            "Sacrifice ×2 Integrity (multiplicative)",
                            mult_factor=2.0,
                        )
                    elif cfg.sacrifice_stacking is SacrificeStackingMode.SINGLE_CAP:
                        if sacrifice_triggers == 1:
                            record(
                                "card_insignia",
                                card_label,
                                "Sacrifice ×2 Integrity (single_cap)",
                                mult_factor=2.0,
                            )
                        else:
                            record(
                                "card_insignia",
                                card_label,
                                "Sacrifice capped (single_cap)",
                            )
                    # ADDITIVE_BONUS is applied as a combined factor after scoring cards.

                if card.edition is EditionType.FEAR:
                    record("card_edition", card_label, "Fear +50 Chips", chips_delta=50.0)
                elif card.edition is EditionType.CUNNING:
                    record("card_edition", card_label, "Cunning +10 Integrity", mult_delta=10.0)
                elif card.edition is EditionType.DELIGHT:
                    record("card_edition", card_label, "Delight ×1.5 Integrity", mult_factor=1.5)

            # 2c. On-score Confidants triggered per scoring card
            apply_on_score_confidants = (
                not is_retrigger
                or cfg.encore_retrigger_scope
                is EncoreRetriggerScope.FULL_CARD_AND_ON_SCORE_CONFIDANTS
            )
            if apply_on_score_confidants:
                for owned in confidants:
                    cid = owned.confidant_id
                    cname = ds.confidant_by_id(cid).name or f"Confidant #{cid}"
                    if cid == 1 and card.matches_suit(Suit.SNOWFLAKE, alliance=mods.alliance):
                        record("confidant_on_score", cname, f"{card_label} +3 Integrity", mult_delta=3.0)
                    elif cid == 2 and card.matches_suit(Suit.ROSE, alliance=mods.alliance):
                        record("confidant_on_score", cname, f"{card_label} +3 Integrity", mult_delta=3.0)
                    elif cid == 3 and card.matches_suit(Suit.MOON, alliance=mods.alliance):
                        record("confidant_on_score", cname, f"{card_label} +3 Integrity", mult_delta=3.0)
                    elif cid == 4 and card.matches_suit(Suit.FEATHER, alliance=mods.alliance):
                        record("confidant_on_score", cname, f"{card_label} +3 Integrity", mult_delta=3.0)
                    elif cid == 32 and card.is_face_card(ensemble=mods.ensemble):
                        record("confidant_on_score", cname, f"{card_label} +30 Chips", chips_delta=30.0)
                    elif cid == 33 and card.is_face_card(ensemble=mods.ensemble):
                        record("confidant_on_score", cname, f"{card_label} +6 Integrity", mult_delta=6.0)
                    elif cid == 35 and not card.is_chaos and card.rank in (Rank.KING, Rank.QUEEN):
                        if "coronation_x" in cfg.placeholder_overrides:
                            factor = float(cfg.placeholder_overrides["coronation_x"])
                            record(
                                "confidant_on_score",
                                cname,
                                f"{card_label} ×{factor:g} Integrity",
                                mult_factor=factor,
                            )
                        else:
                            warnings.append(
                                "Confidant #35 (Coronation) has unresolved 'X'; set placeholder_overrides['coronation_x']."
                            )
                    elif cid == 45 and not card.is_chaos and card.rank.is_even:
                        record("confidant_on_score", cname, f"{card_label} +4 Integrity", mult_delta=4.0)
                    elif cid == 46 and not card.is_chaos and card.rank.is_odd:
                        if "wonder_crown_x" in cfg.placeholder_overrides:
                            bonus = float(cfg.placeholder_overrides["wonder_crown_x"])
                            record(
                                "confidant_on_score",
                                cname,
                                f"{card_label} +{bonus:g} Chips",
                                chips_delta=bonus,
                            )
                        else:
                            warnings.append(
                                "Confidant #46 (Wonder Crown) has unresolved 'X'; set placeholder_overrides['wonder_crown_x']."
                            )

    if (
        sacrifice_triggers > 0
        and cfg.sacrifice_stacking is SacrificeStackingMode.ADDITIVE_BONUS
    ):
        combined_factor = 1.0 + float(sacrifice_triggers)
        record(
            "card_insignia",
            f"Sacrifice ×{sacrifice_triggers} (additive_bonus)",
            f"Combined ×{combined_factor:g} Integrity",
            mult_factor=combined_factor,
        )

    # 3. Held-in-hand card effects (e.g., Lurk Insignia: ×1.5 Integrity)
    for held_card in evaluation.partition.held_cards:
        if held_card.insignia is InsigniaType.LURK:
            record(
                "held_card",
                held_card.deck_key,
                "Lurk (in hand) ×1.5 Integrity",
                mult_factor=1.5,
            )

    # 4. Confidants evaluated in left-to-right slot order (plus Confidant editions)
    contained = evaluation.contained_hands
    total_hand_levels = sum(
        int(ctx.hand_levels.get(h.name, 1)) for h in ds.hands
    )
    for owned in confidants:
        cid = owned.confidant_id
        conf_meta = ds.confidant_by_id(cid)
        cname = conf_meta.name or f"Confidant #{cid}"

        # Confidant edition (Fear / Cunning before main, Delight after main)
        if owned.edition is EditionType.FEAR:
            record("confidant_edition", cname, "Fear +50 Chips", chips_delta=50.0)
        elif owned.edition is EditionType.CUNNING:
            record("confidant_edition", cname, "Cunning +10 Integrity", mult_delta=10.0)

        if cid == 5 and "One Pair" in contained:
            record("confidant", cname, "Includes One Pair: +8 Integrity", mult_delta=8.0)
        elif cid == 6 and "Three of a Kind" in contained:
            record("confidant", cname, "Includes Three of a Kind: +12 Integrity", mult_delta=12.0)
        elif cid == 7 and "Two Pair" in contained:
            record("confidant", cname, "Includes Two Pair: +10 Integrity", mult_delta=10.0)
        elif cid == 8 and "Straight" in contained:
            record("confidant", cname, "Includes Straight: +12 Integrity", mult_delta=12.0)
        elif cid == 9 and "Flush" in contained:
            record("confidant", cname, "Includes Flush: +10 Integrity", mult_delta=10.0)
        elif cid == 10 and "One Pair" in contained:
            record("confidant", cname, "Includes One Pair: +50 Chips", chips_delta=50.0)
        elif cid == 11 and "Three of a Kind" in contained:
            record("confidant", cname, "Includes Three of a Kind: +80 Chips", chips_delta=80.0)
        elif cid == 12 and "Two Pair" in contained:
            record("confidant", cname, "Includes Two Pair: +60 Chips", chips_delta=60.0)
        elif cid == 13 and "Straight" in contained:
            record("confidant", cname, "Includes Straight: +60 Chips", chips_delta=60.0)
        elif cid == 14 and "Flush" in contained:
            record("confidant", cname, "Includes Flush: +60 Chips", chips_delta=60.0)
        elif cid == 16 and owned.stack_count > 0:
            if "wax_collector_x" in cfg.placeholder_overrides:
                step = float(cfg.placeholder_overrides["wax_collector_x"])
                factor = 1.0 + step * owned.stack_count
                record("confidant", cname, f"Stacks={owned.stack_count:g}: ×{factor:g} Integrity", mult_factor=factor)
            else:
                warnings.append(
                    "Confidant #16 (Wax Collector) has unresolved 'X'; set placeholder_overrides['wax_collector_x']."
                )
        elif cid == 19 and "Flush" in contained:
            record("confidant", cname, "Includes Flush: ×7 Integrity", mult_factor=7.0)
        elif cid == 22 and owned.stack_count > 0:
            bonus = 5.0 * owned.stack_count
            record("confidant", cname, f"Discarded face cards={owned.stack_count:g}: +{bonus:g} Chips", chips_delta=bonus)
        elif cid == 23 and owned.stack_count > 0:
            factor = 1.0 + 0.3 * owned.stack_count
            record("confidant", cname, f"Austerity stacks={owned.stack_count:g}: ×{factor:g} Integrity", mult_factor=factor)
        elif cid == 24 and ctx.discards_remaining > 0:
            bonus = 25.0 * ctx.discards_remaining
            record("confidant", cname, f"{ctx.discards_remaining} discards left: +{bonus:g} Chips", chips_delta=bonus)
        elif cid == 28 and (owned.stack_count > 0 or "Straight" in contained):
            stacks = owned.stack_count + (1.0 if "Straight" in contained else 0.0)
            bonus = 8.0 * stacks
            record("confidant", cname, f"Straight stacks={stacks:g}: +{bonus:g} Chips", chips_delta=bonus)
        elif cid == 30 and "Straight" in contained:
            record("confidant", cname, "Includes Straight: ×8 Integrity", mult_factor=8.0)
        elif cid == 36 and ctx.discards_remaining >= 2:
            record("confidant", cname, f"{ctx.discards_remaining} discards left (>=2): +15 Integrity", mult_delta=15.0)
        elif cid == 37 and ctx.deck_chaos_cards > 0:
            bonus = 8.0 * ctx.deck_chaos_cards
            record("confidant", cname, f"{ctx.deck_chaos_cards} Chaos cards in deck: +{bonus:g} Chips", chips_delta=bonus)
        elif cid == 38 and owned.stack_count > 0:
            factor = 1.0 + 0.25 * owned.stack_count
            record("confidant", cname, f"Cards added={owned.stack_count:g}: ×{factor:g} Integrity", mult_factor=factor)
        elif cid == 40:
            bonus = 3.0 * len(confidants)
            record("confidant", cname, f"{len(confidants)} owned Confidants: +{bonus:g} Integrity", mult_delta=bonus)
        elif cid == 42 and ctx.plays_remaining_after_this == 0:
            record("confidant", cname, "Last play of turn: ×3 Integrity", mult_factor=3.0)
        elif cid == 44 and ctx.deck_insignia_cards >= 2:
            pairs = ctx.deck_insignia_cards // 2
            factor = 1.0 + 0.15 * pairs
            record("confidant", cname, f"{ctx.deck_insignia_cards} Insignia cards in deck: ×{factor:g} Integrity", mult_factor=factor)
        elif cid == 47 and owned.stack_count > 0:
            factor = 1.0 + 0.1 * owned.stack_count
            record("confidant", cname, f"Consumed insignias={owned.stack_count:g}: ×{factor:g} Integrity", mult_factor=factor)
        elif cid == 51:
            bonus = 2.0 * total_hand_levels
            record("confidant", cname, f"Hand level sum={total_hand_levels}: +{bonus:g} Integrity", mult_delta=bonus)
        elif cid == 54 and (owned.stack_count > 0 or "One Pair" in contained):
            stacks = owned.stack_count + (1.0 if "One Pair" in contained else 0.0)
            bonus = 11.0 * stacks
            record("confidant", cname, f"One Pair stacks={stacks:g}: +{bonus:g} Integrity", mult_delta=bonus)
        elif cid == 55 and owned.stack_count > 0:
            factor = 1.0 + 0.1 * owned.stack_count
            record("confidant", cname, f"1-play win stacks={owned.stack_count:g}: ×{factor:g} Integrity", mult_factor=factor)
        elif cid == 56:
            stacks = owned.stack_count + len(evaluation.partition.unscored_played_cards)
            if stacks > 0:
                bonus = 4.0 * stacks
                record("confidant", cname, f"Unscored played total={stacks:g}: +{bonus:g} Integrity", mult_delta=bonus)
        elif cid == 58 and owned.stack_count > 0:
            chips_bonus = 20.0 * owned.stack_count
            factor = 1.0 + 0.1 * owned.stack_count
            record(
                "confidant",
                cname,
                f"Shop refreshes={owned.stack_count:g}: +{chips_bonus:g} Chips, ×{factor:g} Integrity",
                chips_delta=chips_bonus,
                mult_factor=factor,
            )
        elif cid == 59:
            bonus = float(owned.stack_count + hand_level)
            record("confidant", cname, f"Hand level={hand_level}, prior={owned.stack_count:g}: +{bonus:g} Chips", chips_delta=bonus)
        elif conf_meta.is_unnamed:
            warnings.append(f"Confidant #{cid} has no effect text in upstream dataset yet.")

        if owned.edition is EditionType.DELIGHT:
            record("confidant_edition", cname, "Delight ×1.5 Integrity", mult_factor=1.5)

    total_score = round(chips * mult)
    return ScoreResult(
        hand_name=evaluation.hand_name,
        hand_type=evaluation.hand_type,
        hand_level=hand_level,
        partition=evaluation.partition,
        contained_hands=evaluation.contained_hands,
        chips=chips,
        mult=mult,
        total_score=total_score,
        steps=tuple(steps),
        warnings=tuple(dict.fromkeys(warnings)),
        assumptions=cfg,
    )
