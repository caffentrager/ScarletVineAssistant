"""Rule-based Wax Seal targeting planner for SHOP (instant) and HAND (card-targeted) seals."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from scarlet_vine.rules import Card, EditionType, InsigniaType, Suit
from scarlet_vine.vision import DetectedOwnedSeal

# Permanent Insignia / Edition applied by each Wax Seal ID (tracked in RunState so score_play sees buffs!).
SEAL_APPLIED_INSIGNIA: dict[int, InsigniaType] = {
    1: InsigniaType.BELLOW,
    2: InsigniaType.SEIZE,
    3: InsigniaType.MORPH,
    9: InsigniaType.CHAOS,
    10: InsigniaType.LURK,
    11: InsigniaType.SACRIFICE,
    12: InsigniaType.BIND,
}

SEAL_APPLIED_EDITION: dict[int, EditionType] = {
    13: EditionType.FEAR,
    14: EditionType.CUNNING,
    15: EditionType.DELIGHT,
}

# Suit-conversion seals: ID -> target Suit (convert up to 3 selected cards).
SUIT_CONVERTER_SEALS: dict[int, Suit] = {
    5: Suit.SNOWFLAKE,  # Frost Over
    6: Suit.FEATHER,    # Spout Wings (비상)
    7: Suit.ROSE,       # Verdant Growth
    8: Suit.MOON,       # Moonlight Fervour
}

# Confidant IDs aligned with each suit (boosts suit-converter seal targeting & buying).
_SUIT_CONFIDANTS: dict[Suit, set[int]] = {
    Suit.SNOWFLAKE: {1},
    Suit.ROSE: {2},
    Suit.MOON: {3},
    Suit.FEATHER: {4},
}
_FLUSH_CONFIDANTS: set[int] = {9, 14, 18, 19, 20}
_FACE_CONFIDANTS: set[int] = {31, 32, 33, 34, 35}


@dataclass(frozen=True)
class SealUsePlan:
    slot_index: int
    seal_id: int
    name: str
    target_card_indices: tuple[int, ...]  # 0-based hand slot indices (empty for zero-target instant seals)
    reason: str
    use_in_shop: bool = False


def plan_shop_seal_use(
    owned_seals: Sequence[DetectedOwnedSeal],
    *,
    balance: int,
    min_balance_for_double: int = 6,
) -> SealUsePlan | None:
    """Return an immediate zero-target Wax Seal action usable directly on SHOP (e.g., Data Leak #4)."""
    for seal in owned_seals:
        if seal.seal_id == 4 and balance >= min_balance_for_double:
            return SealUsePlan(
                slot_index=seal.slot_index,
                seal_id=seal.seal_id,
                name=seal.name,
                target_card_indices=(),
                reason=f"Double Insider Info on SHOP (balance={balance})",
                use_in_shop=True,
            )
    return None


def _card_buff_priority(
    idx: int,
    card: Card,
    *,
    owned_confidant_ids: set[int],
    dominant_suit: Suit | None,
    rank_counts: Counter[int],
    preferred_play_indices: set[int] | None = None,
    is_edition_buff: bool = False,
) -> tuple[float, int]:
    """Higher score = better permanent buff target (Empowerment, Ascension, Ingratiation, etc.)."""
    if card.is_chaos:
        return (-1000.0, -idx)
    score = float(card.rank.base_chips) * 2.0 + float(card.rank.value)
    # Strongly prefer cards we are actually about to play right now!
    if preferred_play_indices and idx in preferred_play_indices:
        score += 35.0
    # Avoid overwriting an already-present insignia/edition on the same card.
    if is_edition_buff and card.edition is not None:
        score -= 80.0
    if (not is_edition_buff) and card.insignia is not None:
        score -= 80.0
    if card.rank.is_face and owned_confidant_ids.intersection(_FACE_CONFIDANTS):
        score += 25.0
    if card.rank.value == 14:  # Ace
        score += 8.0
    if dominant_suit is not None and card.suit is dominant_suit:
        score += 10.0
    if owned_confidant_ids.intersection(_SUIT_CONFIDANTS.get(card.suit, set())):
        score += 14.0
    if rank_counts[card.rank.value] >= 2:
        score += 6.0
    return (score, -idx)


def _card_hold_priority(
    idx: int,
    card: Card,
    *,
    dominant_suit: Suit | None,
    rank_counts: Counter[int],
    preferred_play_indices: set[int] | None = None,
) -> tuple[float, int]:
    """Higher score = better card to keep held in hand (Lurk ×1.5, Bind +3 info)."""
    if card.is_chaos:
        return (-1000.0, -idx)
    # Prefer low-rank singleton cards NOT in our current play so we actually hold them!
    score = float(15 - card.rank.value) * 3.0
    if preferred_play_indices and idx not in preferred_play_indices:
        score += 30.0
    if card.insignia is not None:
        score -= 80.0
    if rank_counts[card.rank.value] == 1:
        score += 12.0
    if dominant_suit is not None and card.suit is not dominant_suit:
        score += 8.0
    return (score, -idx)


def plan_hand_seal_use(
    owned_seals: Sequence[DetectedOwnedSeal],
    hand_cards: Sequence[Card],
    *,
    owned_confidant_ids: set[int] | None = None,
    balance: int = 0,
    remaining_target: int | None = None,
    best_play_score: int | None = None,
    best_play_indices: Sequence[int] | None = None,
    remaining_turns: int = 5,
    skip_seal_slots: set[int] | None = None,
    in_modal: bool = False,
) -> SealUsePlan | None:
    """Choose the best owned Wax Seal and exact hand card slot indices to apply before PLAY/DISCARD."""
    if not owned_seals or not hand_cards:
        return None

    owned_ids = owned_confidant_ids or set()
    skipped = skip_seal_slots or set()
    pref_play = set(best_play_indices) if best_play_indices else set()
    n = len(hand_cards)
    suit_counts = Counter(c.suit for c in hand_cards if not c.is_chaos)
    rank_counts = Counter(c.rank.value for c in hand_cards if not c.is_chaos)
    dominant_suit = suit_counts.most_common(1)[0][0] if suit_counts else None
    has_flush_synergy = bool(owned_ids.intersection(_FLUSH_CONFIDANTS))
    needs_burst = (
        remaining_target is not None
        and best_play_score is not None
        and best_play_score < remaining_target
    )

    for seal in owned_seals:
        if seal.slot_index in skipped:
            continue
        sid = seal.seal_id

        # 1. Data Leak (#4): Zero-target money doubler (fallback on HAND if not used on SHOP).
        if sid == 4 and balance >= 6:
            return SealUsePlan(
                slot_index=seal.slot_index,
                seal_id=sid,
                name=seal.name,
                target_card_indices=(),
                reason=f"Double Insider Info (balance={balance})",
            )

        # 2. Suit converters (#5 Snowflake, #6 Feather, #7 Rose, #8 Moon): convert up to 3 cards.
        if sid in SUIT_CONVERTER_SEALS:
            target_suit = SUIT_CONVERTER_SEALS[sid]
            same_count = suit_counts[target_suit]
            suit_synergy = has_flush_synergy or bool(
                owned_ids.intersection(_SUIT_CONFIDANTS.get(target_suit, set()))
            )
            # Trigger immediately when conversion completes a 5-card Flush (same_count >= 2)
            # OR when we own Flush/Suit synergy and can convert 3 high cards to build the deck.
            needed_for_flush = max(0, 5 - same_count)
            off_suit = [i for i, c in enumerate(hand_cards) if (not c.is_chaos) and c.suit is not target_suit]
            if not off_suit:
                continue
            can_make_flush_now = same_count >= 2 and same_count < 5 and len(off_suit) >= needed_for_flush
            if can_make_flush_now or (suit_synergy and len(off_suit) >= 3):
                # Convert up to 3 highest-rank off-suit cards (max value for the resulting Flush!).
                ranked_off = sorted(
                    off_suit,
                    key=lambda i: (
                        hand_cards[i].rank.base_chips,
                        hand_cards[i].rank.value,
                        -rank_counts[hand_cards[i].rank.value],
                    ),
                    reverse=True,
                )
                pick_k = min(3, len(ranked_off))
                targets = tuple(sorted(ranked_off[:pick_k]))
                return SealUsePlan(
                    slot_index=seal.slot_index,
                    seal_id=sid,
                    name=seal.name,
                    target_card_indices=targets,
                    reason=f"Convert {pick_k} cards to {target_suit.value} (had {same_count} {target_suit.value})",
                )
            continue

        # 3. Alchemy (#3): Morph Insignia (counts as any suit) on 1 card.
        if sid == 3 and suit_counts:
            # Best when we have 4 of a suit (instant Flush!) or Flush synergy, else pick highest Ace/Face off dominant suit.
            best_suit, best_cnt = suit_counts.most_common(1)[0]
            off_suit = [i for i, c in enumerate(hand_cards) if (not c.is_chaos) and c.suit is not best_suit]
            if off_suit and (best_cnt >= 3 or has_flush_synergy):
                pick = max(
                    off_suit,
                    key=lambda i: _card_buff_priority(
                        i, hand_cards[i], owned_confidant_ids=owned_ids, dominant_suit=None, rank_counts=rank_counts
                    ),
                )
                return SealUsePlan(
                    slot_index=seal.slot_index,
                    seal_id=sid,
                    name=seal.name,
                    target_card_indices=(pick,),
                    reason=f"Apply Morph (wild suit) to slot {pick + 1} ({hand_cards[pick].deck_key})",
                )
            continue

        # 4. Permanent 2-card buffs: Empowerment (#1: +4 Mult x2), Ascension (#2: +30 Chips x2).
        if sid in (1, 2) and n >= 2:
            ranked = sorted(
                range(n),
                key=lambda i: _card_buff_priority(
                    i,
                    hand_cards[i],
                    owned_confidant_ids=owned_ids,
                    dominant_suit=dominant_suit,
                    rank_counts=rank_counts,
                    preferred_play_indices=pref_play,
                    is_edition_buff=False,
                ),
                reverse=True,
            )
            targets = tuple(sorted(ranked[:2]))
            effect = "+4 Mult" if sid == 1 else "+30 Chips"
            return SealUsePlan(
                slot_index=seal.slot_index,
                seal_id=sid,
                name=seal.name,
                target_card_indices=targets,
                reason=f"Permanent {effect} on slots {[i + 1 for i in targets]}",
            )

        # 5. Permanent 1-card buffs: Ingratiation (#15: x1.5), Affectation (#14: +10 Mult),
        #    Deterrence (#13: +50 Chips), Fission (#16: duplicate 1 card).
        if sid in (13, 14, 15, 16):
            pick = max(
                range(n),
                key=lambda i: _card_buff_priority(
                    i,
                    hand_cards[i],
                    owned_confidant_ids=owned_ids,
                    dominant_suit=dominant_suit,
                    rank_counts=rank_counts,
                    preferred_play_indices=pref_play,
                    is_edition_buff=(sid in (13, 14, 15)),
                ),
            )
            label = {
                13: "Fear (+50 Chips)",
                14: "Cunning (+10 Mult)",
                15: "Delight (x1.5 Mult)",
                16: "Duplicate",
            }[sid]
            return SealUsePlan(
                slot_index=seal.slot_index,
                seal_id=sid,
                name=seal.name,
                target_card_indices=(pick,),
                reason=f"Apply {label} to slot {pick + 1} ({hand_cards[pick].deck_key})",
            )

        # 6. Held-in-hand value seals: Disappearance (#10: Lurk x1.5 while held) & Chains (#12: Bind +3 info while held).
        if sid in (10, 12):
            if sid == 12 and remaining_turns <= 1:
                continue
            pick = max(
                range(n),
                key=lambda i: _card_hold_priority(
                    i,
                    hand_cards[i],
                    dominant_suit=dominant_suit,
                    rank_counts=rank_counts,
                    preferred_play_indices=pref_play,
                ),
            )
            label = "Lurk (x1.5 held)" if sid == 10 else "Bind (+3 info held)"
            return SealUsePlan(
                slot_index=seal.slot_index,
                seal_id=sid,
                name=seal.name,
                target_card_indices=(pick,),
                reason=f"Apply {label} to held slot {pick + 1} ({hand_cards[pick].deck_key})",
            )

        # 7. Offering (#11: Sacrifice x2 Mult, 25% destroy): apply to a high card when needing burst or already in modal.
        if sid == 11 and (in_modal or needs_burst or remaining_turns <= 3):
            pick = max(
                range(n),
                key=lambda i: _card_buff_priority(
                    i,
                    hand_cards[i],
                    owned_confidant_ids=owned_ids,
                    dominant_suit=dominant_suit,
                    rank_counts=rank_counts,
                    preferred_play_indices=pref_play,
                    is_edition_buff=False,
                ),
            )
            return SealUsePlan(
                slot_index=seal.slot_index,
                seal_id=sid,
                name=seal.name,
                target_card_indices=(pick,),
                reason=f"Apply Sacrifice (x2 Mult) to slot {pick + 1} ({hand_cards[pick].deck_key})",
            )

        # 8. Destroy up to 2 cards (#18 붕괴): deck-thinning on low dead singletons (rank <= 6, off dominant suit).
        if sid == 18:
            dom_cnt = suit_counts[dominant_suit] if dominant_suit else 0
            dead = [
                i
                for i, c in enumerate(hand_cards)
                if c.rank.value <= 6
                and rank_counts[c.rank.value] == 1
                and not (dom_cnt >= 3 and c.suit is dominant_suit)
            ]
            if dead:
                dead.sort(key=lambda i: (hand_cards[i].rank.value, i))
                targets = tuple(sorted(dead[:2]))
                return SealUsePlan(
                    slot_index=seal.slot_index,
                    seal_id=sid,
                    name=seal.name,
                    target_card_indices=targets,
                    reason=f"Thin deck: destroy low dead slots {[i + 1 for i in targets]}",
                )
            continue

        # 9. Transformation (#9 치환: Chaos +50 Chips, no rank/no suit): only use with Radiatio (#15) or Commoner's (#25).
        if sid == 9 and owned_ids.intersection({15, 25}):
            dead = [
                i
                for i, c in enumerate(hand_cards)
                if (not c.is_chaos) and c.rank.value <= 5 and rank_counts[c.rank.value] == 1
            ]
            if dead:
                pick = min(dead, key=lambda i: (hand_cards[i].rank.value, i))
                return SealUsePlan(
                    slot_index=seal.slot_index,
                    seal_id=sid,
                    name=seal.name,
                    target_card_indices=(pick,),
                    reason=f"Apply Chaos (+50 Chips) to low slot {pick + 1} ({hand_cards[pick].deck_key})",
                )

    return None
