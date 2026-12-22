"""Read-only CLI to capture the Silver Palace game client area.

Usage:
    python scripts/capture_game.py --list
    python scripts/capture_game.py
    python scripts/capture_game.py --backend screen --out captures/hand.png
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

from scarlet_vine.capture import (
    capture_client_area,
    find_game_window,
    list_visible_windows,
    save_capture,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAPTURES_DIR = REPO_ROOT / "captures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture Silver Palace client area (read-only).")
    parser.add_argument("--list", action="store_true", help="List visible windows and exit.")
    parser.add_argument("--title", type=str, default=None, help="Override window title substring.")
    parser.add_argument(
        "--backend",
        choices=("auto", "printwindow", "screen"),
        default="auto",
        help="Capture backend (default: auto).",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output PNG path.")
    parser.add_argument("--count", type=int, default=1, help="Number of frames to capture.")
    parser.add_argument("--interval", type=float, default=0.5, help="Seconds between frames.")
    args = parser.parse_args()

    if args.list:
        for win in list_visible_windows():
            print(
                f"{win.hwnd:#x} | {win.client_width}x{win.client_height} "
                f"@ ({win.client_left},{win.client_top}) | [{win.class_name}] | {win.title!r}"
            )
        return

    patterns = (args.title,) if args.title else ("SilverPalace", "Silver Palace", "실버 팰리스")
    win = find_game_window(title_patterns=patterns)
    if win is None:
        raise SystemExit(
            f"Could not find game window matching {patterns}. Use --list to inspect open windows."
        )

    for i in range(args.count):
        if i > 0:
            time.sleep(args.interval)
        res = capture_client_area(win, backend=args.backend)
        if args.out is not None and args.count == 1:
            out_path = args.out
        else:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            suffix = f"_{i + 1}" if args.count > 1 else ""
            out_path = DEFAULT_CAPTURES_DIR / f"silver_palace_{stamp}{suffix}.png"
        png_path, meta_path = save_capture(res, out_path)
        print(
            f"Captured {png_path} ({res.image_bgr.shape[1]}x{res.image_bgr.shape[0]}, "
            f"backend={res.backend_used}, mean_brightness={res.mean_brightness:.1f}, "
            f"meta={meta_path.name})"
        )


if __name__ == "__main__":
    main()
