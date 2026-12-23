"""Run the 100% local OpenCV + Rule Engine + PySide6 Read-Only Overlay.

Usage:
    # Live PySide6 click-through overlay on Silver Palace (use Admin PowerShell if game is elevated):
    python scripts/run_overlay.py

    # Live standalone companion dashboard on secondary monitor (works without Admin):
    python scripts/run_overlay.py --companion

    # Headless single-shot test on live game window:
    python scripts/run_overlay.py --once

    # Headless test on any saved capture PNG:
    python scripts/run_overlay.py --image captures/hand_r1.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from scarlet_vine.capture import capture_client_area, find_game_window
from scarlet_vine.overlay import OverlayController, run_overlay
from scarlet_vine.vision import VisionEngine


def _print_view_model(vm) -> None:
    print(f"=== {vm.headline} ===")
    print(f"  Action : {vm.action} | Stable: {vm.stable}")
    print(f"  Summary: {vm.subline}")
    if vm.secondary_line:
        print(f"  Alt    : {vm.secondary_line}")
    print(f"  Status : {vm.status_line}")
    if vm.owned_confidants:
        print(f"  Confs  : {', '.join(vm.owned_confidants)}")
    if vm.cards:
        cards_str = ", ".join(
            f"{c.slot_index + 1}:{c.card.deck_key}{'*' if c.selected else ''}"
            for c in vm.cards
        )
        print(f"  Cards  : {cards_str}")
    for line in vm.trace_lines:
        if line:
            print(f"  Trace  : {line}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ScarletVineAssistant local overlay & inspector.")
    parser.add_argument(
        "--companion",
        action="store_true",
        help="Open a standalone dark dashboard window on the secondary monitor (no Admin needed).",
    )
    parser.add_argument("--once", action="store_true", help="Inspect current game window once and exit.")
    parser.add_argument("--image", type=Path, default=None, help="Inspect a saved PNG image and exit.")
    parser.add_argument("--poll-ms", type=int, default=350, help="Overlay capture interval in ms.")
    parser.add_argument("--consecutive", type=int, default=2, help="Consecutive matching frames required.")
    args = parser.parse_args()

    if args.image is not None:
        img = cv2.imread(str(args.image))
        if img is None:
            raise SystemExit(f"Could not load image: {args.image}")
        engine = VisionEngine(required_consecutive=1)
        controller = OverlayController()
        vm = controller.build_view_model(engine.step(img), bgr=img)
        _print_view_model(vm)
        return

    if args.once:
        win = find_game_window()
        if win is None:
            raise SystemExit("Silver Palace game window not found.")
        engine = VisionEngine(required_consecutive=1)
        controller = OverlayController()
        cap = capture_client_area(win, backend="auto")
        vm = controller.build_view_model(engine.step(cap.image_bgr), bgr=cap.image_bgr)
        _print_view_model(vm)
        return

    raise SystemExit(
        run_overlay(
            poll_ms=args.poll_ms,
            required_consecutive=args.consecutive,
            companion=args.companion,
        )
    )


if __name__ == "__main__":
    main()
