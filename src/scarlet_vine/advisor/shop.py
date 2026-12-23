"""Shop economy, Wax Seal purchase, Confidant replacement, and reroll advisors (Table Service)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from scarlet_vine.data import load_dataset


def interest_for_balance(balance: int, *, step: int = 5, cap: int = 5) -> int:
    """Return end-of-round interest (추가 단서) for a given Insider Info balance.

    Verified from live settlement capture: +1 per 5 Insider Info, capped at +5 (at 25+).
    """
    if balance <= 0:
        return 0
    return min(cap, balance // step)


@dataclass(frozen=True)
class ShopPurchaseAnalysis:
    item_name: str
    price: int
    balance_before: int
    balance_after: int
    interest_before: int
    interest_after: int
    interest_loss_next_turn: int
    remaining_turns: int
    effective_cost_next_turn: int
    affordable: bool
    slots_used: int
    slots_max: int
    has_free_slot: bool


def analyze_shop_purchase(
    item_name: str,
    *,
    price: int,
    balance: int,
    slots_used: int,
    slots_max: int,
    remaining_turns: int,
    consumes_slot: bool = True,
) -> ShopPurchaseAnalysis:
    """Compare slot availability, remaining balance, turns left, and interest impact."""
    balance_after = balance - price
    affordable = balance_after >= 0
    has_free_slot = (not consumes_slot) or (slots_used < slots_max)
    int_before = interest_for_balance(balance)
    int_after = interest_for_balance(max(0, balance_after))
    loss_next = max(0, int_before - int_after) if remaining_turns > 0 else 0

    return ShopPurchaseAnalysis(
        item_name=item_name,
        price=price,
        balance_before=balance,
        balance_after=balance_after,
        interest_before=int_before,
        interest_after=int_after,
        interest_loss_next_turn=loss_next,
        remaining_turns=remaining_turns,
        effective_cost_next_turn=price + loss_next,
        affordable=affordable,
        slots_used=slots_used,
        slots_max=slots_max,
        has_free_slot=has_free_slot,
    )


# Rule-based base priority scores for named Confidants (higher = stronger general-purpose value).
_CONFIDANT_PRIORITY: dict[int, float] = {
    # High-impact xMult & core engines
    19: 95.0,  # Family Ties (x7 Flush)
    30: 95.0,  # Straight and Narrow (x8 Straight)
    34: 90.0,  # Encore (retrigger face cards)
    23: 88.0,  # Austerity (scaling x0.3)
    42: 85.0,  # Final Throes (x3 last play)
    58: 85.0,  # Saboteur (scaling chips & xMult)
    38: 82.0,  # The Benevolent (scaling x0.25)
    18: 82.0,  # Clemency (4-card Flush/Straight)
    20: 82.0,  # Alliance (merged suits)
    29: 78.0,  # Leap of Faith (1-rank gap Straight)
    31: 76.0,  # Ensemble (all face cards)
    51: 78.0,  # Goodwill Crown (level sum x2 mult)
    # Strong +Mult / +Chips & economy staples
    17: 76.0,  # Silverium Insight (+4 Insider Info/turn)
    54: 75.0,  # Mirror Seer (scaling +11 mult on One Pair)
    15: 74.0,  # Radiatio (every played card scores)
    32: 72.0,  # Elite Privilege (Face +30 chips)
    33: 74.0,  # Grand Debut (Face +6 mult)
    36: 72.0,  # Cornered Crown (+15 mult while >=2 discards)
    24: 70.0,  # Frugality (+25 chips per discard left)
    40: 70.0,  # Acquaintances (+3 mult per Confidant)
    48: 72.0,  # The Privileged (+1 hand size)
    49: 68.0,  # The Fastidious (+1 discard)
    9: 72.0,   # Family Crown (+10 mult Flush)
    8: 70.0,   # Flow Crown (+12 mult Straight)
    6: 68.0,   # Trio Crown (+12 mult 3K)
    7: 66.0,   # Mirror Crown (+10 mult 2P)
    5: 66.0,   # Pair Crown (+8 mult 1P)
    14: 66.0,  # Lineage Crown (+60 chips Flush)
    13: 65.0,  # Consecutive Crown (+60 chips Straight)
    11: 65.0,  # Triple Crown (+80 chips 3K)
    12: 64.0,  # Synergy Crown (+60 chips 2P)
    10: 64.0,  # Gemini Crown (+50 chips 1P)
    1: 62.0,   # Frost Crown
    2: 62.0,   # Bloodrose Crown
    3: 62.0,   # Crescent Crown
    4: 62.0,   # Windswept Crown
    45: 62.0,  # Convergence Crown
    56: 68.0,  # Sensationalist
    55: 66.0,  # Double Dealer
}

_LAGER_HAND_PRIORITY: dict[str, float] = {
    "Flush": 68.0,
    "Straight": 64.0,
    "Full House": 62.0,
    "Two Pair": 58.0,
    "Three of a Kind": 58.0,
    "One Pair": 56.0,
    "Four of a Kind": 52.0,
    "Straight Flush": 48.0,
    "High Card": 42.0,
}

# Base purchase priority for Wax Seals (consumed on SHOP or HAND).
_SEAL_PRIORITY: dict[int, float] = {
    4: 92.0,   # Data Leak (Double Insider Info — instant economy spike when balance >= 10)
    15: 84.0,  # Ingratiation (Delight x1.5 permanent)
    10: 80.0,  # Disappearance (Lurk x1.5 while held in hand)
    14: 76.0,  # Affectation (Cunning +10 Mult permanent)
    1: 72.0,   # Empowerment (Bellow +4 Mult x2 cards)
    11: 70.0,  # Offering (Sacrifice x2 Mult burst)
    13: 68.0,  # Deterrence (Fear +50 Chips permanent)
    2: 66.0,   # Ascension (Seize +30 Chips x2 cards)
    18: 66.0,  # 붕괴 (Destroy up to 2 cards — deck thinning)
    12: 64.0,  # Chains (Bind +3 Insider Info/round — early economy)
    3: 62.0,   # Alchemy (Morph any suit — huge in Flush builds)
    16: 68.0,  # Fission (Duplicate 1 card)
    5: 58.0,   # Frost Over (3x Snowflake — instant Flush maker)
    6: 58.0,   # Spout Wings (3x Feather — instant Flush maker)
    7: 58.0,   # Verdant Growth (3x Rose — instant Flush maker)
    8: 58.0,   # Moonlight Fervour (3x Moon — instant Flush maker)
    9: 28.0,   # Transformation (Chaos: removes rank & suit — skip unless Radiatio/Commoner's)
    17: 20.0,  # Unnamed Seal #17 — skip until effect confirmed
}

_SEAL_SUIT_CONFIDANTS: dict[int, set[int]] = {
    5: {1, 9, 14, 18, 19, 20},
    6: {4, 9, 14, 18, 19, 20},
    7: {2, 9, 14, 18, 19, 20},
    8: {3, 9, 14, 18, 19, 20},
    3: {9, 14, 18, 19, 20},
}

_SCALING_CONFIDANT_IDS: set[int] = {23, 38, 47, 54, 56, 58}


@dataclass(frozen=True)
class ShopChoice:
    slot_index: int
    category: str
    item_id: int | None
    name: str
    hand_name: str | None
    price: int
    score: float
    analysis: ShopPurchaseAnalysis
    buy_button_norm: tuple[float, float]


@dataclass(frozen=True)
class ConfidantReplacementPlan:
    sell_slot_index: int
    sell_confidant_id: int
    sell_name: str
    sell_value: int
    sell_retain_score: float
    sell_click_norm: tuple[float, float]
    sell_button_norm: tuple[float, float]
    buy_choice: ShopChoice
    upgrade_delta: float


# Archetype tags so owned Confidants boost matching shop Confidants and Lagers (+20 synergy).
_CONFIDANT_ARCHETYPES: dict[int, tuple[str, ...]] = {
    5: ("pair",),
    10: ("pair",),
    54: ("pair",),
    8: ("straight",),
    13: ("straight",),
    28: ("straight",),
    29: ("straight",),
    30: ("straight",),
    18: ("straight", "flush"),
    9: ("flush",),
    14: ("flush",),
    19: ("flush",),
    20: ("flush",),
    31: ("face",),
    32: ("face",),
    33: ("face",),
    34: ("face",),
    35: ("face",),
}

_LAGER_ARCHETYPES: dict[str, str] = {
    "One Pair": "pair",
    "Two Pair": "pair",
    "Straight": "straight",
    "Straight Flush": "straight",
    "Flush": "flush",
}


def _owned_archetypes(owned_confidant_ids: set[int]) -> set[str]:
    tags: set[str] = set()
    for cid in owned_confidant_ids:
        tags.update(_CONFIDANT_ARCHETYPES.get(cid, ()))
    return tags


def confidant_retain_score(
    confidant_id: int,
    *,
    other_owned_ids: set[int],
    stack_count: float = 0.0,
    remaining_turns: int = 5,
) -> float:
    """Estimate the value of keeping an already-owned Confidant (protects scaled carries & synergies)."""
    base = _CONFIDANT_PRIORITY.get(confidant_id, 25.0)
    other_arch = _owned_archetypes(other_owned_ids)
    synergy = 20.0 if other_arch.intersection(_CONFIDANT_ARCHETYPES.get(confidant_id, ())) else 0.0
    scale_bonus = (stack_count * 12.0) if (confidant_id in _SCALING_CONFIDANT_IDS and stack_count > 0) else 0.0
    # Silverium Insight (#17) is strong early economy, but replaceable in the final 2 turns for raw scoring.
    econ_adjust = 0.0
    if confidant_id == 17:
        econ_adjust = 8.0 if remaining_turns >= 4 else (-18.0 if remaining_turns <= 2 else 0.0)
    return round(base + synergy + scale_bonus + econ_adjust, 2)


def _confidant_sell_value(confidant_id: int) -> int:
    try:
        return max(1, load_dataset().confidant_by_id(confidant_id).sell)
    except Exception:
        return 2


def choose_next_shop_purchase(
    items,
    *,
    balance: int,
    owned_confidant_ids: set[int],
    confidant_slots_max: int = 5,
    owned_seals_count: int = 0,
    seal_slots_max: int = 2,
    remaining_turns: int = 5,
    min_value_score: float = 50.0,
    enable_seals: bool = True,
) -> ShopChoice | None:
    """Pick the highest-value affordable Shop item (Confidant, Lager, or Wax Seal)."""
    candidates: list[ShopChoice] = []
    active_archetypes = _owned_archetypes(owned_confidant_ids)

    for item in items:
        if item.sold_out or item.price is None or item.price <= 0:
            continue
        if item.category == "confidant":
            if item.item_id is None or item.item_id in owned_confidant_ids:
                continue
            analysis = analyze_shop_purchase(
                item.name,
                price=item.price,
                balance=balance,
                slots_used=len(owned_confidant_ids),
                slots_max=confidant_slots_max,
                remaining_turns=remaining_turns,
                consumes_slot=True,
            )
            if not (analysis.affordable and analysis.has_free_slot):
                continue
            base = _CONFIDANT_PRIORITY.get(item.item_id, 20.0)
            synergy_bonus = (
                20.0
                if active_archetypes.intersection(_CONFIDANT_ARCHETYPES.get(item.item_id, ()))
                else 0.0
            )
            slot_bonus = 10.0 if len(owned_confidant_ids) < 4 else 0.0
            interest_penalty = analysis.interest_loss_next_turn * min(remaining_turns, 4) * 3.0
            net_score = base + synergy_bonus + slot_bonus - item.price * 1.1 - interest_penalty
            if net_score >= min_value_score:
                candidates.append(
                    ShopChoice(
                        slot_index=item.slot_index,
                        category=item.category,
                        item_id=item.item_id,
                        name=item.name,
                        hand_name=None,
                        price=item.price,
                        score=round(net_score, 2),
                        analysis=analysis,
                        buy_button_norm=item.buy_button_norm,
                    )
                )
        elif item.category == "lager":
            analysis = analyze_shop_purchase(
                item.name,
                price=item.price,
                balance=balance,
                slots_used=0,
                slots_max=2,
                remaining_turns=remaining_turns,
                consumes_slot=False,
            )
            if not analysis.affordable:
                continue
            base = _LAGER_HAND_PRIORITY.get(item.hand_name or "", 45.0)
            lager_tag = _LAGER_ARCHETYPES.get(item.hand_name or "")
            synergy_bonus = 20.0 if (lager_tag and lager_tag in active_archetypes) else 0.0
            interest_penalty = analysis.interest_loss_next_turn * min(remaining_turns, 4) * 4.0
            net_score = base + synergy_bonus - item.price * 1.1 - interest_penalty
            if net_score >= min_value_score:
                candidates.append(
                    ShopChoice(
                        slot_index=item.slot_index,
                        category=item.category,
                        item_id=None,
                        name=item.name,
                        hand_name=item.hand_name,
                        price=item.price,
                        score=round(net_score, 2),
                        analysis=analysis,
                        buy_button_norm=item.buy_button_norm,
                    )
                )
        elif item.category == "seal" and enable_seals:
            if item.item_id is None:
                continue
            analysis = analyze_shop_purchase(
                item.name,
                price=item.price,
                balance=balance,
                slots_used=owned_seals_count,
                slots_max=seal_slots_max,
                remaining_turns=remaining_turns,
                consumes_slot=True,
            )
            if not (analysis.affordable and analysis.has_free_slot):
                continue
            sid = item.item_id
            # Data Leak (#4): only profitable when remaining balance after purchase >= 6 (gains >= +6 info!).
            if sid == 4 and analysis.balance_after < 6:
                continue
            # Chains (#12) only pays off with >= 3 turns left.
            if sid == 12 and remaining_turns < 3:
                continue
            base = _SEAL_PRIORITY.get(sid, 20.0)
            synergy_bonus = 0.0
            if sid in _SEAL_SUIT_CONFIDANTS and owned_confidant_ids.intersection(_SEAL_SUIT_CONFIDANTS[sid]):
                synergy_bonus = 22.0
            elif sid == 9 and owned_confidant_ids.intersection({15, 25}):
                synergy_bonus = 35.0
            elif sid in (14, 15, 16) and "face" in active_archetypes:
                synergy_bonus = 10.0
            # Data Leak pays for itself immediately so no interest penalty!
            interest_penalty = (
                0.0
                if sid == 4
                else analysis.interest_loss_next_turn * min(remaining_turns, 4) * 4.5
            )
            net_score = base + synergy_bonus - item.price * 1.15 - interest_penalty
            if net_score >= min_value_score:
                candidates.append(
                    ShopChoice(
                        slot_index=item.slot_index,
                        category=item.category,
                        item_id=sid,
                        name=item.name,
                        hand_name=None,
                        price=item.price,
                        score=round(net_score, 2),
                        analysis=analysis,
                        buy_button_norm=item.buy_button_norm,
                    )
                )

    if not candidates:
        return None
    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[0]


def plan_confidant_replacement(
    items,
    owned_on_screen: Sequence,
    *,
    balance: int,
    stack_counts: dict[int, float] | None = None,
    confidant_slots_max: int = 5,
    remaining_turns: int = 5,
    min_upgrade_delta: float = 15.0,
) -> ConfidantReplacementPlan | None:
    """When Confidant slots are full, find a high-impact upgrade worth selling the weakest owned Confidant for."""
    if len(owned_on_screen) < confidant_slots_max:
        return None

    stacks = stack_counts or {}
    owned_ids = {o.confidant_id for o in owned_on_screen}

    # Evaluate retain value of every currently owned Confidant on the left panel.
    scored_owned: list[tuple[float, object, int]] = []
    for o in owned_on_screen:
        other_ids = owned_ids - {o.confidant_id}
        ret = confidant_retain_score(
            o.confidant_id,
            other_owned_ids=other_ids,
            stack_count=stacks.get(o.confidant_id, 0.0),
            remaining_turns=remaining_turns,
        )
        scored_owned.append((ret, o, _confidant_sell_value(o.confidant_id)))

    scored_owned.sort(key=lambda t: (t[0], t[1].slot_index))
    weakest_retain, weakest_obj, sell_val = scored_owned[0]
    remaining_ids = owned_ids - {weakest_obj.confidant_id}
    remaining_arch = _owned_archetypes(remaining_ids)

    best_plan: ConfidantReplacementPlan | None = None
    for item in items:
        if (
            item.sold_out
            or item.category != "confidant"
            or item.item_id is None
            or item.price is None
            or item.price <= 0
            or item.item_id in owned_ids
        ):
            continue

        effective_balance = balance + sell_val
        analysis = analyze_shop_purchase(
            item.name,
            price=item.price,
            balance=effective_balance,
            slots_used=len(owned_on_screen) - 1,
            slots_max=confidant_slots_max,
            remaining_turns=remaining_turns,
            consumes_slot=True,
        )
        if not analysis.affordable:
            continue

        cand_base = _CONFIDANT_PRIORITY.get(item.item_id, 20.0)
        cand_synergy = (
            20.0 if remaining_arch.intersection(_CONFIDANT_ARCHETYPES.get(item.item_id, ())) else 0.0
        )
        # Factor the net gold outlay & interest drop into the upgrade threshold.
        net_gold_cost = max(0, item.price - sell_val)
        interest_penalty = analysis.interest_loss_next_turn * min(remaining_turns, 4) * 3.0
        cand_effective = cand_base + cand_synergy - net_gold_cost * 0.8 - interest_penalty
        delta = round(cand_effective - weakest_retain, 2)

        if delta >= min_upgrade_delta and (best_plan is None or delta > best_plan.upgrade_delta):
            buy_choice = ShopChoice(
                slot_index=item.slot_index,
                category="confidant",
                item_id=item.item_id,
                name=item.name,
                hand_name=None,
                price=item.price,
                score=round(cand_effective, 2),
                analysis=analysis,
                buy_button_norm=item.buy_button_norm,
            )
            best_plan = ConfidantReplacementPlan(
                sell_slot_index=weakest_obj.slot_index,
                sell_confidant_id=weakest_obj.confidant_id,
                sell_name=weakest_obj.name,
                sell_value=sell_val,
                sell_retain_score=weakest_retain,
                sell_click_norm=weakest_obj.click_norm,
                sell_button_norm=weakest_obj.sell_button_norm,
                buy_choice=buy_choice,
                upgrade_delta=delta,
            )

    return best_plan


def should_reroll_shop(
    *,
    balance: int,
    rerolls_done: int,
    owned_confidants_count: int,
    confidant_slots_max: int = 5,
    remaining_turns: int = 5,
    base_cost: int = 4,
    cost_step: int = 1,
    max_rerolls_per_shop: int = 2,
) -> tuple[bool, int]:
    """Decide whether to reroll Table Service using surplus funds above the 25-info interest cap."""
    cost = base_cost + rerolls_done * cost_step
    if rerolls_done >= max_rerolls_per_shop:
        return False, cost
    # Preserve 25 interest cap while >2 turns remain (e.g., 29+ triggers first 4-cost reroll -> 25 left).
    reserve = 25 if remaining_turns > 2 else 8
    need_power = owned_confidants_count < confidant_slots_max or remaining_turns <= 3
    can_afford = (balance - cost) >= reserve
    return (need_power and can_afford), cost
