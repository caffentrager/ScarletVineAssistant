"""Read-only Windows game window discovery and client-area capture."""

from .windows import (
    CaptureResult,
    WindowInfo,
    capture_client_area,
    find_game_window,
    list_visible_windows,
    save_capture,
)

__all__ = [
    "CaptureResult",
    "WindowInfo",
    "capture_client_area",
    "find_game_window",
    "list_visible_windows",
    "save_capture",
]
