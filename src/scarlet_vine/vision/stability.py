"""Consecutive-frame stability gate to suppress recommendations during animations."""

from __future__ import annotations

from dataclasses import dataclass

from .cards import HandRecognitionResult
from .classifier import ScreenClassification, ScreenState
from .digits import HudReading


@dataclass(frozen=True)
class FrameObservation:
    screen: ScreenClassification
    hand: HandRecognitionResult | None
    hud: HudReading | None

    def signature(self) -> tuple:
        if self.screen.state is ScreenState.HAND and self.hand is not None:
            cards_sig = tuple((c.card.deck_key, c.selected) for c in self.hand.cards)
            hud_sig = (
                None
                if self.hud is None
                else (
                    self.hud.my_score,
                    self.hud.opponent_score,
                    self.hud.plays_left,
                    self.hud.discards_left,
                    self.hud.money,
                )
            )
            return (self.screen.state, cards_sig, hud_sig)
        if self.screen.state is ScreenState.SEAL_TARGET and self.hand is not None:
            cards_sig = tuple((c.card.deck_key, c.selected) for c in self.hand.cards)
            return (self.screen.state, cards_sig)
        if self.screen.state is ScreenState.SHOP:
            money = None if self.hud is None else self.hud.money
            return (self.screen.state, money)
        return (self.screen.state,)


@dataclass(frozen=True)
class StableState:
    stable: bool
    consecutive_count: int
    observation: FrameObservation
    reason: str


class FrameStabilityFilter:
    """Requires `required_consecutive` matching frames before releasing a recommendation."""

    def __init__(
        self,
        *,
        required_consecutive: int = 2,
        min_rank_confidence: float = 0.72,
        min_suit_confidence: float = 0.55,
    ) -> None:
        if required_consecutive < 1:
            raise ValueError("required_consecutive must be >= 1")
        self.required_consecutive = required_consecutive
        self.min_rank_confidence = min_rank_confidence
        self.min_suit_confidence = min_suit_confidence
        self._last_sig: tuple | None = None
        self._streak = 0

    def reset(self) -> None:
        self._last_sig = None
        self._streak = 0

    def update(self, obs: FrameObservation) -> StableState:
        if obs.screen.state in (ScreenState.HAND, ScreenState.SEAL_TARGET):
            if obs.hand is None or not obs.hand.cards:
                self.reset()
                return StableState(False, 0, obs, "No hand cards detected")
            if obs.hand.min_rank_confidence < self.min_rank_confidence:
                self.reset()
                return StableState(
                    False,
                    0,
                    obs,
                    f"Low rank confidence ({obs.hand.min_rank_confidence:.2f} < {self.min_rank_confidence:.2f})",
                )
            if obs.hand.min_suit_confidence < self.min_suit_confidence:
                self.reset()
                return StableState(
                    False,
                    0,
                    obs,
                    f"Low suit confidence ({obs.hand.min_suit_confidence:.2f} < {self.min_suit_confidence:.2f})",
                )

        sig = obs.signature()
        if sig == self._last_sig:
            self._streak += 1
        else:
            self._last_sig = sig
            self._streak = 1

        if self._streak >= self.required_consecutive:
            return StableState(True, self._streak, obs, "Stable")
        return StableState(
            False,
            self._streak,
            obs,
            f"Waiting for consecutive frame match ({self._streak}/{self.required_consecutive})",
        )
