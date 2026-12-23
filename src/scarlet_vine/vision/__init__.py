"""Local OpenCV screen classification, card recognition, HUD digits, and stability."""

from .cards import CardRecognizer, DetectedCard, HandRecognitionResult
from .classifier import ScreenClassification, ScreenState, classify_screen
from .confidants import (
    DetectedOwnedConfidant,
    OwnedConfidantRecognizer,
    is_confidant_sell_button_open,
)
from .digits import HudDigitRecognizer, HudReading
from .pipeline import AccuracyMetrics, VisionEngine, evaluate_recognition_accuracy
from .seals import DetectedOwnedSeal, OwnedSealRecognizer, is_seal_use_button_enabled
from .shop import ShopRecognizer, ShopSlotItem
from .stability import FrameObservation, FrameStabilityFilter, StableState
from .stage_select import StageSlotInfo, inspect_stage_select, pick_next_stage

__all__ = [
    "AccuracyMetrics",
    "CardRecognizer",
    "DetectedCard",
    "DetectedOwnedConfidant",
    "DetectedOwnedSeal",
    "FrameObservation",
    "FrameStabilityFilter",
    "HandRecognitionResult",
    "HudDigitRecognizer",
    "HudReading",
    "OwnedConfidantRecognizer",
    "OwnedSealRecognizer",
    "ScreenClassification",
    "ScreenState",
    "ShopRecognizer",
    "ShopSlotItem",
    "StableState",
    "StageSlotInfo",
    "VisionEngine",
    "classify_screen",
    "evaluate_recognition_accuracy",
    "inspect_stage_select",
    "is_confidant_sell_button_open",
    "is_seal_use_button_enabled",
    "pick_next_stage",
]
