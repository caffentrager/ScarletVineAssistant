"""Typed data models and loader for Scarlet Gambit (Hideout Guides dataset)."""

from .loader import DEFAULT_DATASET_PATH, load_dataset
from .models import (
    Confidant,
    Edition,
    Hall,
    HandDefinition,
    Insignia,
    Lager,
    PlayerCharacter,
    RuleSection,
    RulesConfig,
    ScarletGambitDataset,
    ShopPack,
    SuitInfo,
    WaxSeal,
)

__all__ = [
    "Confidant",
    "DEFAULT_DATASET_PATH",
    "Edition",
    "Hall",
    "HandDefinition",
    "Insignia",
    "Lager",
    "PlayerCharacter",
    "RuleSection",
    "RulesConfig",
    "ScarletGambitDataset",
    "ShopPack",
    "SuitInfo",
    "WaxSeal",
    "load_dataset",
]
