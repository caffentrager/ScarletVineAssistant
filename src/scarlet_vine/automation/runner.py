"""Full-loop guarded auto-player (Transition -> Hand -> Settlement -> Shop).

Safety architecture (ROADMAP.md Section 4):
- Read-only (`allow_input=False`) by default.
- Uses ONLY documented Windows standard SendInput via `SafeGameInput`.
- Immediately halts on ESC key press, focus loss, unexpected popup / prolonged UNKNOWN,
  or per-card selection state mismatch.
- Automatically records predicted vs observed score deltas into local SQLite.
"""

from __future__ import annotations

import ctypes
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from scarlet_vine.advisor import (
    choose_next_shop_purchase,
    recommend_discards,
    recommend_plays,
    should_reroll_shop,
)
from scarlet_vine.capture import WindowInfo, capture_client_area
from scarlet_vine.input import InputAbortError, SafeGameInput
from scarlet_vine.rules import ActiveConfidant, PlayContext, standard_deck
from scarlet_vine.storage import MatchLogger
from scarlet_vine.vision import (
    FrameObservation,
    OwnedConfidantRecognizer,
    ScreenState,
    ShopRecognizer,
    VisionEngine,
)

_VK_ESCAPE = 0x1B

SHOP_REROLL_NORM = (0.373, 0.895)
SHOP_NEXT_TURN_NORM = (0.628, 0.895)
FINALE_SETTLE_NORM = (0.365, 0.896)
FINALE_CONTINUE_NORM = (0.635, 0.896)
CONTINUE_PROMPT_NORM = (0.500, 0.800)
DISCARD_BTN_NORM = (0.358, 0.637)
PLAY_BTN_NORM = (0.642, 0.637)


def _default_esc_pressed() -> bool:
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(_VK_ESCAPE) & 0x8000)
    except Exception:
        return False


@dataclass(frozen=True)
class RunnerConfig:
    allow_input: bool = False
    enable_shop_buy: bool = True
    enter_scarlet_finale: bool = True
    require_initial_foreground: bool = False
    poll_interval_sec: float = 0.35
    post_play_wait_sec: float = 1.2
    post_play_max_wait_sec: float = 18.0
    post_discard_wait_sec: float = 1.6
    post_transition_wait_sec: float = 1.2
    post_shop_buy_wait_sec: float = 1.25
    max_consecutive_unknown: int = 60
    max_steps: int = 200
    discard_clear_prob_threshold: float = 0.35


@dataclass
class RunState:
    owned_confidants: list[ActiveConfidant] = field(default_factory=list)
    hand_levels: dict[str, int] = field(default_factory=dict)
    seen_card_keys_this_round: set[str] = field(default_factory=set)
    current_turn: int | None = None
    total_turns: int | None = None
    last_deck_remaining: int | None = None
    has_focused_game: bool = False
    consecutive_unknown: int = 0
    steps_executed: int = 0
    shop_rerolls_this_visit: int = 0
    score_calibration_scale: float = 1.0


@dataclass(frozen=True)
class StepReport:
    screen_state: ScreenState
    action: str
    detail: str
    halted: bool = False


class AutoMatchRunner:
    """Drives a full Scarlet Vine Match run with strict per-action safety verification."""

    def __init__(
        self,
        window: WindowInfo,
        *,
        config: RunnerConfig | None = None,
        engine: VisionEngine | None = None,
        shop_recognizer: ShopRecognizer | None = None,
        owned_confidant_recognizer: OwnedConfidantRecognizer | None = None,
        logger: MatchLogger | None = None,
        game_input: SafeGameInput | None = None,
        capture_bgr_fn: Callable[[WindowInfo], np.ndarray] | None = None,
        esc_pressed_fn: Callable[[], bool] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        log_fn: Callable[[str], None] = print,
    ) -> None:
        self.window = window
        self.config = config or RunnerConfig()
        self.engine = engine or VisionEngine(required_consecutive=2)
        self.shop_recognizer = shop_recognizer or ShopRecognizer()
        self.owned_confidant_recognizer = owned_confidant_recognizer or OwnedConfidantRecognizer()
        self.logger = logger or MatchLogger()
        self._capture_bgr = capture_bgr_fn or (lambda w: capture_client_area(w, backend="auto").image_bgr)
        self._esc_pressed = esc_pressed_fn or _default_esc_pressed
        self._sleep = sleep_fn
        self._log = log_fn

        if game_input is not None:
            self.game_input = game_input
        else:
            self.game_input = SafeGameInput(
                window,
                self.engine,
                allow_input=self.config.allow_input,
                capture_fn=lambda w: self.engine.analyze_frame(self._capture_bgr(w)),
                sleep_fn=self._sleep,
            )
        self.state = RunState()

    def _check_esc(self) -> None:
        if self._esc_pressed():
            raise InputAbortError("ESC emergency stop pressed by user.")

    def _require_fg(self) -> bool:
        return self.config.require_initial_foreground or self.state.has_focused_game

    def _observe_frame(self) -> tuple[np.ndarray, FrameObservation]:
        bgr = self._capture_bgr(self.window)
        return bgr, self.engine.analyze_frame(bgr)

    def _update_round_tracking(self, obs: FrameObservation) -> None:
        hud = obs.hud
        if hud is None:
            return
        if hud.turn_total is not None:
            self.state.total_turns = hud.turn_total
        # Reset round-level seen cards whenever turn changes or deck count jumps back up.
        turn_changed = (
            hud.turn_current is not None
            and self.state.current_turn is not None
            and hud.turn_current != self.state.current_turn
        )
        deck_reset = (
            hud.deck_remaining is not None
            and self.state.last_deck_remaining is not None
            and hud.deck_remaining > self.state.last_deck_remaining
        )
        if turn_changed or deck_reset:
            self.state.seen_card_keys_this_round.clear()
        if hud.turn_current == 1 and self.state.current_turn not in (None, 1):
            # New run started: reset run-scoped calibration and levels.
            self.state.score_calibration_scale = 1.0
            self.state.hand_levels.clear()
            self.state.owned_confidants.clear()
        if hud.turn_current is not None:
            self.state.current_turn = hud.turn_current
        if hud.deck_remaining is not None:
            self.state.last_deck_remaining = hud.deck_remaining
        if obs.hand is not None:
            for det in obs.hand.cards:
                self.state.seen_card_keys_this_round.add(det.card.deck_key)

    def step_once(self) -> StepReport:
        """Observe one frame, enforce stability & safety guards, and execute at most one step."""
        self._check_esc()
        bgr, obs = self._observe_frame()
        stable = self.engine.stability.update(obs)
        screen = obs.screen.state

        if screen is ScreenState.ANIMATING:
            return StepReport(
                screen_state=ScreenState.ANIMATING,
                action="WAIT",
                detail="Match animation in progress",
            )

        if screen is ScreenState.UNKNOWN:
            self.state.consecutive_unknown += 1
            if self.state.consecutive_unknown >= self.config.max_consecutive_unknown:
                halt_path = Path("captures") / "last_halt.png"
                try:
                    halt_path.parent.mkdir(parents=True, exist_ok=True)
                    if bgr.size > 0 and bgr.shape[0] >= 100:
                        cv2.imwrite(str(halt_path), bgr)
                except Exception:
                    pass
                return StepReport(
                    screen_state=ScreenState.UNKNOWN,
                    action="HALT",
                    detail=(
                        f"Screen remained UNKNOWN for {self.state.consecutive_unknown} consecutive frames "
                        f"(saved {halt_path}). Halting safely."
                    ),
                    halted=True,
                )
            return StepReport(
                screen_state=ScreenState.UNKNOWN,
                action="WAIT",
                detail=f"Waiting through transition/unknown ({self.state.consecutive_unknown}/{self.config.max_consecutive_unknown})",
            )

        self.state.consecutive_unknown = 0
        if not stable.stable:
            return StepReport(
                screen_state=screen,
                action="HOLD",
                detail=stable.reason,
            )

        if screen is ScreenState.RUN_END:
            out_path = Path("captures") / "last_run_end.png"
            try:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if bgr.size > 0 and bgr.shape[0] >= 100:
                    cv2.imwrite(str(out_path), bgr)
            except Exception:
                pass
            return StepReport(
                screen_state=ScreenState.RUN_END,
                action="RUN_END",
                detail=f"Match ended (saved {out_path}); halting cleanly without spending Free Time.",
                halted=True,
            )

        if screen is ScreenState.FINALE_CHOICE:
            self.state.shop_rerolls_this_visit = 0
            return self._handle_finale_choice_screen()
        if screen in (ScreenState.TRANSITION, ScreenState.SETTLEMENT):
            self.state.shop_rerolls_this_visit = 0
            return self._handle_continue_screen(screen)
        if screen is ScreenState.SHOP:
            return self._handle_shop_screen(bgr, obs)
        if screen is ScreenState.HAND:
            self.state.shop_rerolls_this_visit = 0
            return self._handle_hand_screen(bgr, obs)
        return StepReport(screen, "WAIT", "No action")

    def _handle_finale_choice_screen(self) -> StepReport:
        go_finale = self.config.enter_scarlet_finale
        label = "스칼렛 바인의 끝" if go_finale else "정산"
        btn_xy = FINALE_CONTINUE_NORM if go_finale else FINALE_SETTLE_NORM
        if not self.config.allow_input:
            return StepReport(
                ScreenState.FINALE_CHOICE,
                "DRY_FINALE_CHOICE",
                f"[Dry-Run] Would click {label} on finale_choice",
            )
        self._check_esc()
        self.game_input.click_normalized(
            *btn_xy,
            expected_state=ScreenState.FINALE_CHOICE,
            require_foreground=self._require_fg(),
        )
        self.state.has_focused_game = True
        self.state.steps_executed += 1
        self.engine.stability.reset()
        self._sleep(self.config.post_transition_wait_sec)
        return StepReport(
            ScreenState.FINALE_CHOICE,
            "FINALE_ENTER" if go_finale else "FINALE_SETTLE",
            f"Clicked {label}",
        )

    def _handle_continue_screen(self, screen: ScreenState) -> StepReport:
        if not self.config.allow_input:
            return StepReport(screen, "DRY_CONTINUE", f"[Dry-Run] Would click continue on {screen.value}")
        self._check_esc()
        self.game_input.click_normalized(
            *CONTINUE_PROMPT_NORM,
            expected_state=screen,
            require_foreground=self._require_fg(),
        )
        self.state.has_focused_game = True
        self.state.steps_executed += 1
        self.engine.stability.reset()
        self._sleep(self.config.post_transition_wait_sec)
        return StepReport(screen, "CONTINUE", f"Clicked continue on {screen.value}")

    def _handle_shop_screen(self, bgr: np.ndarray, obs: FrameObservation) -> StepReport:
        money = obs.hud.money if obs.hud and obs.hud.money is not None else 0
        items = self.shop_recognizer.recognize_shop(bgr)
        remaining_turns = max(
            1,
            (self.state.total_turns - self.state.current_turn)
            if (self.state.total_turns is not None and self.state.current_turn is not None)
            else 5,
        )
        owned_ids = {c.confidant_id for c in self.state.owned_confidants}

        choice = None
        if self.config.enable_shop_buy:
            choice = choose_next_shop_purchase(
                items,
                balance=money,
                owned_confidant_ids=owned_ids,
                remaining_turns=remaining_turns,
            )

        if choice is not None:
            desc = (
                f"Buy [{choice.category}] {choice.name} (price={choice.price}, "
                f"balance {money}->{choice.analysis.balance_after}, "
                f"interest {choice.analysis.interest_before}->{choice.analysis.interest_after})"
            )
            if not self.config.allow_input:
                return StepReport(ScreenState.SHOP, "DRY_SHOP_BUY", f"[Dry-Run] {desc}")

            self._check_esc()
            self.game_input.click_normalized(
                *choice.buy_button_norm,
                expected_state=ScreenState.SHOP,
                require_foreground=self._require_fg(),
            )
            self.state.has_focused_game = True
            self.state.steps_executed += 1
            self.engine.stability.reset()
            self._sleep(self.config.post_shop_buy_wait_sec)

            # Verify purchase via updated balance (retrying once if money text is mid-animation)
            # or by verifying that the purchased shop slot became sold_out.
            after_bgr, after_obs = self._observe_frame()
            after_money = after_obs.hud.money if after_obs.hud else None
            if after_money is None:
                self._sleep(0.55)
                after_bgr, after_obs = self._observe_frame()
                after_money = after_obs.hud.money if after_obs.hud else None

            slot_sold = False
            if after_obs.screen.state is ScreenState.SHOP:
                after_items = self.shop_recognizer.recognize_shop(after_bgr)
                if choice.slot_index < len(after_items):
                    slot_sold = after_items[choice.slot_index].sold_out

            purchased_ok = (after_money is not None and after_money < money) or slot_sold
            if purchased_ok:
                if choice.category == "confidant" and choice.item_id is not None:
                    self.state.owned_confidants.append(ActiveConfidant(choice.item_id))
                elif choice.category == "lager" and choice.hand_name:
                    cur_lv = self.state.hand_levels.get(choice.hand_name, 1)
                    self.state.hand_levels[choice.hand_name] = cur_lv + 1
                return StepReport(
                    ScreenState.SHOP,
                    "SHOP_BUY",
                    f"{desc} -> verified balance={after_money}, sold_out={slot_sold}",
                )
            return StepReport(
                ScreenState.SHOP,
                "SHOP_BUY_UNVERIFIED",
                f"{desc} -> balance did not decrease ({after_money}); skipping further buys this frame",
            )

        if self.config.enable_shop_buy:
            want_reroll, reroll_cost = should_reroll_shop(
                balance=money,
                rerolls_done=self.state.shop_rerolls_this_visit,
                owned_confidants_count=len(owned_ids),
                remaining_turns=remaining_turns,
            )
            if want_reroll:
                if not self.config.allow_input:
                    return StepReport(
                        ScreenState.SHOP,
                        "DRY_SHOP_REROLL",
                        f"[Dry-Run] Surplus money={money} (cost={reroll_cost}); would click 교체",
                    )
                self._check_esc()
                self.game_input.click_normalized(
                    *SHOP_REROLL_NORM,
                    expected_state=ScreenState.SHOP,
                    require_foreground=self._require_fg(),
                )
                self.state.has_focused_game = True
                self.state.shop_rerolls_this_visit += 1
                self.state.steps_executed += 1
                self._increment_confidant_stack(58, 1.0)  # Saboteur scales per shop refresh
                self.engine.stability.reset()
                self._sleep(self.config.post_shop_buy_wait_sec)
                return StepReport(
                    ScreenState.SHOP,
                    "SHOP_REROLL",
                    f"Clicked 교체 (reroll #{self.state.shop_rerolls_this_visit}, est_cost={reroll_cost}, money={money})",
                )

        if not self.config.allow_input:
            return StepReport(
                ScreenState.SHOP,
                "DRY_SHOP_NEXT",
                f"[Dry-Run] No purchase selected (money={money}); would click 다음 턴",
            )

        self._check_esc()
        self.game_input.click_normalized(
            *SHOP_NEXT_TURN_NORM,
            expected_state=ScreenState.SHOP,
            require_foreground=self._require_fg(),
        )
        self.state.has_focused_game = True
        self.state.shop_rerolls_this_visit = 0
        self.state.steps_executed += 1
        self.engine.stability.reset()
        self._sleep(self.config.post_transition_wait_sec)
        return StepReport(ScreenState.SHOP, "SHOP_NEXT", f"Clicked 다음 턴 (money={money})")

    def _increment_confidant_stack(self, confidant_id: int, delta: float = 1.0) -> None:
        if delta == 0.0:
            return
        updated: list[ActiveConfidant] = []
        changed = False
        for c in self.state.owned_confidants:
            if c.confidant_id == confidant_id:
                updated.append(
                    ActiveConfidant(
                        confidant_id=c.confidant_id,
                        edition=c.edition,
                        stack_count=c.stack_count + delta,
                    )
                )
                changed = True
            else:
                updated.append(c)
        if changed:
            self.state.owned_confidants = updated

    def _sync_owned_confidants_from_screen(self, bgr: np.ndarray) -> None:
        """Read left-panel `정보원` slots via OpenCV so mid-run restarts retain full Confidant state."""
        if bgr.size == 0 or bgr.shape[0] < 200:
            return
        detected = self.owned_confidant_recognizer.recognize_owned(bgr)
        if not detected:
            return
        known_ids = {c.confidant_id for c in self.state.owned_confidants}
        detected_ids = [d.confidant_id for d in detected]
        if set(detected_ids) != known_ids:
            # Preserve existing stack counts for already-known Confidants while syncing slot order.
            by_id = {c.confidant_id: c for c in self.state.owned_confidants}
            self.state.owned_confidants = [
                by_id.get(cid, ActiveConfidant(cid)) for cid in detected_ids
            ]

    def _handle_hand_screen(self, bgr: np.ndarray, obs: FrameObservation) -> StepReport:
        assert obs.hand is not None
        self._update_round_tracking(obs)
        self._sync_owned_confidants_from_screen(bgr)

        detected = obs.hand.cards
        hand_cards = tuple(d.card for d in detected)
        hud = obs.hud
        my_score_before = hud.my_score if hud and hud.my_score is not None else 0
        opp_score = hud.opponent_score if hud and hud.opponent_score is not None else None
        remaining_target = max(1, opp_score - my_score_before) if opp_score is not None else None
        discards_left = hud.discards_left if hud and hud.discards_left is not None else 0
        plays_left = hud.plays_left if hud and hud.plays_left is not None else 1
        per_play_goal = (
            max(1, (remaining_target + plays_left - 1) // plays_left)
            if remaining_target is not None
            else None
        )

        ctx = PlayContext(
            hand_levels=dict(self.state.hand_levels),
            discards_remaining=discards_left,
            plays_remaining_after_this=max(0, plays_left - 1),
        )
        play_recs = recommend_plays(
            hand_cards,
            confidants=tuple(self.state.owned_confidants),
            context=ctx,
            target_score=remaining_target,
            top_k=1,
        )
        best_play = play_recs[0]
        cal_scale = self.state.score_calibration_scale
        effective_play_score = round(best_play.result.total_score * cal_scale)

        # Decide DISCARD vs PLAY using calibrated score, per-play pace, and Austerity (#23) discard floor.
        chosen_action = "PLAY"
        target_indices: list[int] = []
        plan_detail = ""
        owns_austerity = any(c.confidant_id == 23 for c in self.state.owned_confidants)
        austerity_floor = 3 if owns_austerity else 0

        if (
            remaining_target is not None
            and effective_play_score < remaining_target
            and discards_left > 0
        ):
            rem_deck = [
                c
                for c in standard_deck()
                if c.deck_key not in self.state.seen_card_keys_this_round
            ]
            if not rem_deck:
                hand_keys = {c.deck_key for c in hand_cards}
                rem_deck = [c for c in standard_deck() if c.deck_key not in hand_keys]
            scaled_target = max(1, int(round(remaining_target / cal_scale)))
            scaled_pace = (
                max(1, int(round(per_play_goal / cal_scale)))
                if per_play_goal is not None
                else None
            )
            disc_recs = recommend_discards(
                hand_cards,
                rem_deck,
                target_score=scaled_target,
                per_play_goal=scaled_pace,
                confidants=tuple(self.state.owned_confidants),
                context=ctx,
                screen_samples=160,
                refine_samples=600,
                top_k=1,
            )
            if disc_recs:
                top_d = disc_recs[0]
                cur_sc = best_play.result.total_score
                below_pace = per_play_goal is not None and effective_play_score < per_play_goal
                improves_ev = top_d.expected_best_score > cur_sc * 1.10
                big_ev_jump = top_d.expected_best_score >= cur_sc * 1.35
                strong_oneshot = top_d.clear_probability >= self.config.discard_clear_prob_threshold
                # Preserve >=3 discards for Austerity (#23) unless current hand is off pace to clear.
                preserve_for_austerity = (
                    owns_austerity
                    and discards_left <= austerity_floor
                    and not below_pace
                )
                if (not preserve_for_austerity) and (
                    (below_pace and improves_ev) or strong_oneshot or big_ev_jump
                ):
                    chosen_action = "DISCARD"
                    target_indices = list(top_d.discard_indices)
                    plan_detail = (
                        f"DISCARD slots {[i + 1 for i in target_indices]} "
                        f"(1-shot={top_d.clear_probability * 100:.1f}%, "
                        f"pace={top_d.pace_probability * 100:.1f}%, "
                        f"exp={top_d.expected_best_score * cal_scale:.0f} vs play={effective_play_score})"
                    )

        if chosen_action == "PLAY":
            used: set[int] = set()
            for played_card in best_play.result.partition.played_cards:
                for d in detected:
                    if d.slot_index not in used and d.card.deck_key == played_card.deck_key:
                        used.add(d.slot_index)
                        target_indices.append(d.slot_index)
                        break
            target_indices.sort()
            r = best_play.result
            plan_detail = (
                f"PLAY slots {[i + 1 for i in target_indices]} "
                f"[{r.hand_name} Lv.{r.hand_level}] pred={r.total_score:,} "
                f"({r.chips:g}x{r.mult:g})"
            )

        if not self.config.allow_input:
            return StepReport(ScreenState.HAND, f"DRY_{chosen_action}", f"[Dry-Run] {plan_detail}")

        # Sync card selection states one-by-one: deselect unwanted cards FIRST (respecting 5-card cap),
        # then select target cards, verifying each flip.
        target_set = set(target_indices)
        sync_order = [
            (d, False) for d in detected if d.selected and d.slot_index not in target_set
        ] + [
            (d, True) for d in detected if (not d.selected) and d.slot_index in target_set
        ]
        for d, want_sel in sync_order:
            self._check_esc()
            res = self.game_input.click_card_and_verify(
                d.slot_index,
                expected_selected=want_sel,
                require_foreground=self._require_fg(),
            )
            self.state.has_focused_game = True
            if not res.accepted:
                self.logger.log_input_probe(
                    action=res.action,
                    accepted=False,
                    state_before=res.state_before.value,
                    state_after=res.state_after.value,
                    detail=res.detail,
                )
                raise InputAbortError(res.detail)

        self._check_esc()
        btn_xy = PLAY_BTN_NORM if chosen_action == "PLAY" else DISCARD_BTN_NORM
        self.game_input.click_normalized(
            *btn_xy,
            expected_state=ScreenState.HAND,
            require_foreground=True,
        )
        self.state.steps_executed += 1
        self.engine.stability.reset()

        if chosen_action == "DISCARD":
            self._sleep(self.config.post_discard_wait_sec)
            return StepReport(ScreenState.HAND, chosen_action, plan_detail)

        # After PLAY, wait adaptively until scoring animation settles into SETTLEMENT
        # or back onto HAND with updated plays_left / score (handles 1.0x 5-card & retrigger animations).
        self._sleep(self.config.post_play_wait_sec)
        after_obs = self._wait_for_play_resolution(
            my_score_before=my_score_before,
            plays_before=plays_left,
        )
        score_after = (
            after_obs.hud.my_score
            if after_obs.screen.state is ScreenState.HAND and after_obs.hud is not None
            else None
        )
        r = best_play.result
        # Update scaling Confidant stacks based on the submitted hand & round completion.
        if "One Pair" in r.contained_hands:
            self._increment_confidant_stack(54, 1.0)  # Mirror Seer
        if "Straight" in r.contained_hands:
            self._increment_confidant_stack(28, 1.0)  # Rhythm Crown
        if r.partition.unscored_played_cards:
            self._increment_confidant_stack(56, float(len(r.partition.unscored_played_cards)))  # Sensationalist
        if (
            after_obs.screen.state
            in (ScreenState.SETTLEMENT, ScreenState.FINALE_CHOICE, ScreenState.RUN_END)
            and discards_left >= 3
        ):
            self._increment_confidant_stack(23, 1.0)  # Austerity (+0.3x Integrity at >=3 discards left)

        self.logger.log_prediction(
            hand_name=r.hand_name,
            played_cards=[c.deck_key for c in r.partition.played_cards],
            predicted_score=r.total_score,
            observed_score_before=my_score_before,
            observed_score_after=score_after,
            turn_current=self.state.current_turn,
            turn_total=self.state.total_turns,
            notes=f"after_state={after_obs.screen.state.value}",
        )
        if score_after is not None:
            delta = score_after - my_score_before
            err = delta - r.total_score
            # Self-calibrate score scale if mid-run restart missed prior Lager levels or scaling stacks.
            if delta > 0 and r.total_score > 0:
                ratio = delta / r.total_score
                if ratio >= 1.25:
                    self.state.score_calibration_scale = min(
                        50.0, 0.5 * self.state.score_calibration_scale + 0.5 * ratio
                    )
                elif ratio <= 1.15 and self.state.score_calibration_scale > 1.0:
                    self.state.score_calibration_scale = max(1.0, ratio)
            plan_detail += f" | obs_delta={delta:,} (err={err:+d})"
        else:
            plan_detail += f" | after_state={after_obs.screen.state.value}"

        return StepReport(ScreenState.HAND, chosen_action, plan_detail)

    def _wait_for_play_resolution(
        self,
        *,
        my_score_before: int,
        plays_before: int,
    ) -> FrameObservation:
        """Poll until a submitted play finishes scoring (SETTLEMENT or updated HAND)."""
        max_iters = max(
            1,
            int(round(self.config.post_play_max_wait_sec / max(0.05, self.config.poll_interval_sec))),
        )
        last_obs = self._observe_frame()[1]
        for _ in range(max_iters):
            self._check_esc()
            _, obs = self._observe_frame()
            last_obs = obs
            if obs.screen.state in (ScreenState.SETTLEMENT, ScreenState.SHOP, ScreenState.TRANSITION):
                return obs
            if obs.screen.state is ScreenState.HAND and obs.hud is not None:
                plays_changed = obs.hud.plays_left is not None and obs.hud.plays_left < plays_before
                score_changed = obs.hud.my_score is not None and obs.hud.my_score != my_score_before
                if plays_changed and score_changed:
                    # Wait one short beat for cards to finish drawing into hand
                    self._sleep(self.config.poll_interval_sec)
                    return self._observe_frame()[1]
            self._sleep(self.config.poll_interval_sec)
        return last_obs

    def run_loop(self) -> StepReport:
        """Run continuously until halted by safety guard, ESC, or max_steps."""
        last_report = StepReport(ScreenState.UNKNOWN, "INIT", "Started")
        hold_streak = 0
        while self.state.steps_executed < self.config.max_steps:
            try:
                report = self.step_once()
            except InputAbortError as exc:
                self._log(f"[ABORT] {exc}")
                return StepReport(last_report.screen_state, "ABORT", str(exc), halted=True)

            if report.action == "HOLD":
                hold_streak += 1
                if hold_streak == 6 or (hold_streak > 6 and hold_streak % 15 == 0):
                    self._log(f"[{report.screen_state.value.upper()}] HOLD ({hold_streak}): {report.detail}")
            else:
                hold_streak = 0
                if report.action != "WAIT":
                    self._log(f"[{report.screen_state.value.upper()}] {report.action}: {report.detail}")
            if report.halted:
                self._log(f"[HALT] {report.detail}")
                return report
            last_report = report
            self._sleep(self.config.poll_interval_sec)

        return StepReport(
            last_report.screen_state,
            "MAX_STEPS",
            f"Reached max_steps={self.config.max_steps}",
            halted=True,
        )
