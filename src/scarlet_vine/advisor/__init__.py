"""Play, discard, Wax Seal, and shop strategy advisors for Scarlet Vine Match."""

from .discard import DiscardRecommendation, recommend_discards
from .recommender import PlayRecommendation, recommend_plays
from .seals import (
    SEAL_APPLIED_EDITION,
    SEAL_APPLIED_INSIGNIA,
    SUIT_CONVERTER_SEALS,
    SealUsePlan,
    plan_hand_seal_use,
    plan_shop_seal_use,
)
from .shop import (
    ConfidantReplacementPlan,
    ShopChoice,
    ShopPurchaseAnalysis,
    analyze_shop_purchase,
    choose_next_shop_purchase,
    confidant_retain_score,
    interest_for_balance,
    plan_confidant_replacement,
    should_reroll_shop,
)

__all__ = [
    "ConfidantReplacementPlan",
    "DiscardRecommendation",
    "PlayRecommendation",
    "SEAL_APPLIED_EDITION",
    "SEAL_APPLIED_INSIGNIA",
    "SUIT_CONVERTER_SEALS",
    "SealUsePlan",
    "ShopChoice",
    "ShopPurchaseAnalysis",
    "analyze_shop_purchase",
    "choose_next_shop_purchase",
    "confidant_retain_score",
    "interest_for_balance",
    "plan_confidant_replacement",
    "plan_hand_seal_use",
    "plan_shop_seal_use",
    "recommend_discards",
    "recommend_plays",
    "should_reroll_shop",
]
