"""Local OpenCV screen classification, card recognition, HUD digits, and stability."""

from .cards import CardRecognizer, DetectedCard, HandRecognitionResult
from .classifier import ScreenClassification, ScreenState, classify_screen
from .confidants import DetectedOwnedConfidant, OwnedConfidantRecognizer
from .digits import HudDigitRecognizer, HudReading
from .pipeline import AccuracyMetrics, VisionEngine, evaluate_recognition_accuracy
from .shop import ShopRecognizer, ShopSlotItem
from .stability import FrameObservation, FrameStabilityFilter, StableState

__all__ = [
    "AccuracyMetrics",
    "CardRecognizer",
    "DetectedCard",
    "DetectedOwnedConfidant",
    "FrameObservation",
    "FrameStabilityFilter",
    "HandRecognitionResult",
    "HudDigitRecognizer",
    "HudReading",
    "OwnedConfidantRecognizer",
    "ScreenClassification",
    "ScreenState",
    "ShopRecognizer",
    "ShopSlotItem",
    "StableState",
    "VisionEngine",
    "classify_screen",
    "evaluate_recognition_accuracy",
]
