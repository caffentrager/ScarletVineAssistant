"""Opt-in CLI for Stage 4 Windows standard input verification & SQLite logging.

Default mode is read-only (refuses to send input without `--allow-input`).

Usage:
    # Probe clicking Shop '다음 턴' button once:
    python scripts/verify_input.py --allow-input --probe-shop-next

    # Probe clicking Transition/Settlement '빈 곳을 클릭해 계속하기' once:
    python scripts/verify_input.py --allow-input --probe-continue

    # Probe clicking card slot 1 in HAND and verify selection flip:
    python scripts/verify_input.py --allow-input --probe-card 1

    # Execute ONE guarded recommended step in HAND (select cards with per-card verification + click button + log SQLite error):
    python scripts/verify_input.py --allow-input --auto-step
"""

from __future__ import annotations

import argparse
import time

from scarlet_vine.capture import capture_client_area, find_game_window
from scarlet_vine.input import InputAbortError, SafeGameInput
from scarlet_vine.overlay import OverlayController
from scarlet_vine.storage import MatchLogger
from scarlet_vine.vision import ScreenState, VisionEngine

SHOP_NEXT_TURN_NORM = (0.628, 0.895)
CONTINUE_PROMPT_NORM = (0.500, 0.800)
DISCARD_BTN_NORM = (0.358, 0.637)
PLAY_BTN_NORM = (0.642, 0.637)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 Windows standard input verification.")
    parser.add_argument(
        "--allow-input",
        action="store_true",
        help="Explicitly opt in to sending Windows standard SendInput clicks.",
    )
    parser.add_argument("--probe-shop-next", action="store_true")
    parser.add_argument("--probe-continue", action="store_true")
    parser.add_argument("--probe-card", type=int, default=None, help="1-indexed card slot to toggle.")
    parser.add_argument("--auto-step", action="store_true", help="Execute one guarded recommended hand step.")
    parser.add_argument(
        "--require-foreground",
        action="store_true",
        help="Abort if game window is not already foreground before the first click.",
    )
    args = parser.parse_args()

    win = find_game_window()
    if win is None:
        raise SystemExit("Silver Palace window not found.")

    engine = VisionEngine(required_consecutive=1)
    logger = MatchLogger()
    controller = SafeGameInput(win, engine, allow_input=args.allow_input)

    try:
        if args.probe_shop_next:
            res = controller.probe_click_normalized(
                *SHOP_NEXT_TURN_NORM,
                action_name="probe_shop_next_turn",
                expected_state=ScreenState.SHOP,
                require_foreground=args.require_foreground,
                settle_sec=0.8,
            )
            logger.log_input_probe(
                action=res.action,
                accepted=res.accepted,
                state_before=res.state_before.value,
                state_after=res.state_after.value,
                detail=res.detail,
            )
            print(f"Probe [{res.action}]: accepted={res.accepted} | {res.detail}")
            return

        if args.probe_continue:
            cap = capture_client_area(win, backend="auto")
            obs = engine.analyze_frame(cap.image_bgr)
            if obs.screen.state not in (ScreenState.TRANSITION, ScreenState.SETTLEMENT):
                raise InputAbortError(f"Expected TRANSITION or SETTLEMENT, got {obs.screen.state.value}")
            res = controller.probe_click_normalized(
                *CONTINUE_PROMPT_NORM,
                action_name="probe_continue",
                expected_state=obs.screen.state,
                require_foreground=args.require_foreground,
                settle_sec=0.9,
            )
            logger.log_input_probe(
                action=res.action,
                accepted=res.accepted,
                state_before=res.state_before.value,
                state_after=res.state_after.value,
                detail=res.detail,
            )
            print(f"Probe [{res.action}]: accepted={res.accepted} | {res.detail}")
            return

        if args.probe_card is not None:
            slot_idx = args.probe_card - 1
            cap = capture_client_area(win, backend="auto")
            obs = engine.analyze_frame(cap.image_bgr)
            if obs.screen.state is not ScreenState.HAND or obs.hand is None:
                raise InputAbortError(f"Expected HAND, got {obs.screen.state.value}")
            cur = next((c for c in obs.hand.cards if c.slot_index == slot_idx), None)
            if cur is None:
                raise InputAbortError(f"Card slot {args.probe_card} not found.")
            res = controller.click_card_and_verify(
                slot_idx,
                expected_selected=not cur.selected,
                require_foreground=args.require_foreground,
            )
            logger.log_input_probe(
                action=res.action,
                accepted=res.accepted,
                state_before=res.state_before.value,
                state_after=res.state_after.value,
                detail=res.detail,
            )
            print(f"Probe [{res.action}]: accepted={res.accepted} | {res.detail}")
            return

        if args.auto_step:
            cap = capture_client_area(win, backend="auto")
            stable = engine.step(cap.image_bgr)
            vm = OverlayController().build_view_model(stable)
            print(f"Plan: {vm.headline} ({vm.subline})")
            if vm.action not in ("PLAY", "DISCARD"):
                print("Nothing to execute on current screen.")
                return

            obs_before = stable.observation
            score_before = obs_before.hud.my_score if obs_before.hud else None
            # After first click focuses the window, enforce strict foreground check on all subsequent clicks.
            for step_i, slot_idx in enumerate(vm.highlight_indices):
                res = controller.click_card_and_verify(
                    slot_idx,
                    expected_selected=True,
                    require_foreground=(args.require_foreground or step_i > 0),
                )
                print(f"  Select slot {slot_idx + 1}: accepted={res.accepted} | {res.detail}")
                if not res.accepted:
                    logger.log_input_probe(
                        action=res.action,
                        accepted=False,
                        state_before=res.state_before.value,
                        state_after=res.state_after.value,
                        detail=res.detail,
                    )
                    raise InputAbortError(res.detail)

            btn_xy = PLAY_BTN_NORM if vm.action == "PLAY" else DISCARD_BTN_NORM
            controller.click_normalized(
                *btn_xy,
                expected_state=ScreenState.HAND,
                require_foreground=True,
            )
            print(f"  Clicked {'카드 내기' if vm.action == 'PLAY' else '버리기'}; waiting for resolution...")
            time.sleep(2.4)
            after_obs = engine.analyze_frame(capture_client_area(win, backend="auto").image_bgr)
            score_after = after_obs.hud.my_score if after_obs.hud else None
            print(f"  After: state={after_obs.screen.state.value}, score_before={score_before}, score_after={score_after}")
            return

        parser.print_help()
    except InputAbortError as exc:
        print(f"ABORTED (safety guard): {exc}")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
