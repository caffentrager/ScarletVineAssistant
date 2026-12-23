"""Unified local OpenCV vision pipeline and multi-resolution accuracy benchmark."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .cards import CardRecognizer
from .classifier import ScreenState, classify_screen
from .digits import HudDigitRecognizer
from .stability import FrameObservation, FrameStabilityFilter, StableState


@dataclass(frozen=True)
class AccuracyMetrics:
    resolution: tuple[int, int]
    total_hands: int
    exact_hand_matches: int
    total_cards: int
    correct_cards: int
    correct_selections: int

    @property
    def card_accuracy(self) -> float:
        return self.correct_cards / self.total_cards if self.total_cards else 0.0

    @property
    def exact_hand_match_rate(self) -> float:
        return self.exact_hand_matches / self.total_hands if self.total_hands else 0.0

    @property
    def selection_accuracy(self) -> float:
        return self.correct_selections / self.total_cards if self.total_cards else 0.0


class VisionEngine:
    """End-to-end local OpenCV screen classification, card recognition, HUD digits, and stability."""

    def __init__(
        self,
        *,
        assets_dir: str | Path | None = None,
        required_consecutive: int = 2,
    ) -> None:
        self.card_recognizer = CardRecognizer(assets_dir=assets_dir)
        self.digit_recognizer = HudDigitRecognizer()
        self.stability = FrameStabilityFilter(required_consecutive=required_consecutive)

    def analyze_frame(self, image_bgr: np.ndarray) -> FrameObservation:
        screen = classify_screen(image_bgr)
        if screen.state is ScreenState.HAND:
            hud = self.digit_recognizer.read_hand_hud(image_bgr)
            expected_count = (
                hud.hand_count
                if hud.hand_count is not None and 1 <= hud.hand_count <= 10
                else None
            )
            hand = self.card_recognizer.recognize_hand(image_bgr, expected_count=expected_count)
            return FrameObservation(screen=screen, hand=hand, hud=hud)
        if screen.state is ScreenState.SEAL_TARGET:
            hud = self.digit_recognizer.read_seal_target_hud(image_bgr)
            expected_count = (
                hud.hand_count
                if hud.hand_count is not None and 1 <= hud.hand_count <= 10
                else None
            )
            hand = self.card_recognizer.recognize_hand(
                image_bgr, expected_count=expected_count, y_shift=-0.0444
            )
            return FrameObservation(screen=screen, hand=hand, hud=hud)
        if screen.state is ScreenState.SHOP:
            hud = self.digit_recognizer.read_shop_hud(image_bgr)
            return FrameObservation(screen=screen, hand=None, hud=hud)
        return FrameObservation(screen=screen, hand=None, hud=None)

    def step(self, image_bgr: np.ndarray) -> StableState:
        obs = self.analyze_frame(image_bgr)
        return self.stability.update(obs)


def evaluate_recognition_accuracy(
    samples: Sequence[tuple[np.ndarray, Sequence[str], Sequence[bool]]],
    *,
    resolutions: Sequence[tuple[int, int]] = ((2560, 1440), (1920, 1080), (1280, 720)),
    recognizer: CardRecognizer | None = None,
) -> list[AccuracyMetrics]:
    """Measure card-level accuracy and exact hand match rate separately per window size."""
    rec = recognizer or CardRecognizer()
    results: list[AccuracyMetrics] = []

    for width, height in resolutions:
        total_hands = 0
        exact_hands = 0
        total_cards = 0
        correct_cards = 0
        correct_sel = 0

        for image_bgr, expected_keys, expected_selected in samples:
            resized = (
                image_bgr
                if (image_bgr.shape[1], image_bgr.shape[0]) == (width, height)
                else cv2.resize(image_bgr, (width, height), interpolation=cv2.INTER_AREA)
            )
            pred = rec.recognize_hand(resized, expected_count=len(expected_keys))
            pred_keys = [c.card.deck_key for c in pred.cards]
            pred_sel = [c.selected for c in pred.cards]

            total_hands += 1
            if pred_keys == list(expected_keys):
                exact_hands += 1
            total_cards += len(expected_keys)
            for idx, exp_key in enumerate(expected_keys):
                if idx < len(pred_keys) and pred_keys[idx] == exp_key:
                    correct_cards += 1
                if idx < len(pred_sel) and pred_sel[idx] == expected_selected[idx]:
                    correct_sel += 1

        results.append(
            AccuracyMetrics(
                resolution=(width, height),
                total_hands=total_hands,
                exact_hand_matches=exact_hands,
                total_cards=total_cards,
                correct_cards=correct_cards,
                correct_selections=correct_sel,
            )
        )
    return results
