"""CLI entry point for the full-loop Scarlet Vine Match auto-player.

Default mode is read-only dry-run (no clicks sent).
To run with Windows standard SendInput (requires matching privilege level with the game;
press ESC anytime to stop immediately):

    python scripts/run_auto.py --allow-input
"""

from __future__ import annotations

import argparse

from scarlet_vine.automation import AutoMatchRunner, RunnerConfig
from scarlet_vine.capture import find_game_window


def main() -> None:
    parser = argparse.ArgumentParser(description="ScarletVineAssistant guarded auto-player.")
    parser.add_argument(
        "--allow-input",
        action="store_true",
        help="Opt in to Windows standard SendInput clicks (default: dry-run read-only).",
    )
    parser.add_argument(
        "--no-shop-buy",
        action="store_true",
        help="Skip purchasing items in Table Service and proceed directly to next turn.",
    )
    parser.add_argument(
        "--no-confidant-replace",
        action="store_true",
        help="Disable selling the weakest owned Confidant when 5/5 slots are full to buy a stronger upgrade.",
    )
    parser.add_argument(
        "--no-seals",
        action="store_true",
        help="Disable automatic Wax Seal purchasing and usage on SHOP/HAND.",
    )
    parser.add_argument(
        "--stop-before-finale",
        action="store_true",
        help="Click 정산 instead of entering Scarlet Finale (스칼렛 바인의 끝) after base rounds.",
    )
    parser.add_argument(
        "--auto-next",
        action="store_true",
        help="Automatically advance RUN_END -> LOBBY(도전) -> STAGE_SELECT(next unlocked stage -> 경쟁 시작).",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=5,
        help="Maximum runs to complete when --auto-next is enabled (default: 5).",
    )
    parser.add_argument(
        "--repeat-cleared",
        action="store_true",
        help="With --auto-next, repeat highest unlocked stage even after all unlocked stages are cleared.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=400,
        help="Maximum actions to execute before stopping (default: 400).",
    )
    parser.add_argument(
        "--poll-sec",
        type=float,
        default=0.35,
        help="Polling interval in seconds (default: 0.35).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single observation/step and exit.",
    )
    args = parser.parse_args()

    win = find_game_window()
    if win is None:
        raise SystemExit("Silver Palace game window not found.")

    cfg = RunnerConfig(
        allow_input=args.allow_input,
        enable_shop_buy=not args.no_shop_buy,
        enable_confidant_replace=not args.no_confidant_replace,
        enable_seal_use=not args.no_seals,
        enter_scarlet_finale=not args.stop_before_finale,
        auto_next_run=args.auto_next,
        repeat_cleared_stage=args.repeat_cleared,
        max_runs=args.max_runs,
        max_steps=args.max_steps,
        poll_interval_sec=args.poll_sec,
    )
    runner = AutoMatchRunner(win, config=cfg)

    mode = "AUTO-INPUT (press ESC anytime to stop)" if args.allow_input else "DRY-RUN (read-only)"
    print(f"ScarletVineAssistant Runner started | mode={mode} | window={win.title.strip()!r} ({win.client_width}x{win.client_height})")

    if args.once:
        runner.engine.stability.required_consecutive = 1
        rep = runner.step_once()
        print(f"[{rep.screen_state.value.upper()}] {rep.action}: {rep.detail}")
        return

    final = runner.run_loop()
    print(f"Stopped: {final.action} — {final.detail}")


if __name__ == "__main__":
    main()
