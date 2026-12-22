"""Play, discard, and shop strategy advisors for Scarlet Vine Match."""

from .discard import DiscardRecommendation, recommend_discards
from .recommender import PlayRecommendation, recommend_plays
from .shop import (
    ShopChoice,
    ShopPurchaseAnalysis,
    analyze_shop_purchase,
    choose_next_shop_purchase,
    interest_for_balance,
    should_reroll_shop,
)

__all__ = [
    "DiscardRecommendation",
    "PlayRecommendation",
    "ShopChoice",
    "ShopPurchaseAnalysis",
    "analyze_shop_purchase",
    "choose_next_shop_purchase",
    "interest_for_balance",
    "recommend_discards",
    "recommend_plays",
    "should_reroll_shop",
]
