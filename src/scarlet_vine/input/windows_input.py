"""Guarded Windows standard SendInput controller with strict abort conditions.

ROADMAP.md Section 4 requirements:
- Default mode is strictly read-only (`allow_input=False`).
- Uses ONLY documented Windows standard `SendInput` (never memory injection or anti-cheat bypass).
- Immediately aborts on focus loss, unexpected screen/popup, occlusion, or card selection mismatch.
"""

from __future__ import annotations

import ctypes
import time
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass

from scarlet_vine.capture import WindowInfo, capture_client_area
from scarlet_vine.vision import FrameObservation, ScreenState, VisionEngine

_INPUT_MOUSE = 0
_MOUSEEVENTF_MOVE = 0x0001
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_VIRTUALDESK = 0x4000
_MOUSEEVENTF_ABSOLUTE = 0x8000

_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79
_GA_ROOT = 2

_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUT_UNION)]


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class InputDisabledError(PermissionError):
    """Raised whenever input is attempted while in default read-only mode."""


class InputAbortError(RuntimeError):
    """Raised when a safety guard triggers (focus loss, popup, occlusion, or selection mismatch)."""


@dataclass(frozen=True)
class InputVerificationResult:
    accepted: bool
    action: str
    state_before: ScreenState
    state_after: ScreenState
    detail: str


def to_virtual_desktop_coords(
    screen_x: int,
    screen_y: int,
    *,
    vx: int,
    vy: int,
    vw: int,
    vh: int,
) -> tuple[int, int]:
    """Convert physical screen pixel coordinates into SendInput VIRTUALDESK 0..65535 units."""
    if vw <= 1 or vh <= 1:
        raise ValueError(f"Invalid virtual screen dimensions: {vw}x{vh}")
    nx = int(round(((screen_x - vx) * 65535) / (vw - 1)))
    ny = int(round(((screen_y - vy) * 65535) / (vh - 1)))
    return max(0, min(65535, nx)), max(0, min(65535, ny))


def _send_standard_left_click(screen_x: int, screen_y: int, *, hold_sec: float = 0.045) -> int:
    """Send one documented Windows standard SendInput mouse move + left click."""
    user32 = ctypes.windll.user32
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        pass

    vx = user32.GetSystemMetrics(_SM_XVIRTUALSCREEN)
    vy = user32.GetSystemMetrics(_SM_YVIRTUALSCREEN)
    vw = user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN)
    vh = user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN)
    nx, ny = to_virtual_desktop_coords(screen_x, screen_y, vx=vx, vy=vy, vw=vw, vh=vh)

    def _emit(flags: int) -> int:
        inp = _INPUT()
        inp.type = _INPUT_MOUSE
        inp.union.mi = _MOUSEINPUT(
            dx=nx,
            dy=ny,
            mouseData=0,
            dwFlags=flags,
            time=0,
            dwExtraInfo=0,
        )
        return int(user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)))

    abs_move = _MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK
    sent = _emit(abs_move)
    time.sleep(0.05)
    sent += _emit(abs_move | _MOUSEEVENTF_LEFTDOWN)
    time.sleep(hold_sec)
    sent += _emit(abs_move | _MOUSEEVENTF_LEFTUP)
    return sent


def _default_foreground_hwnd() -> int:
    return int(ctypes.windll.user32.GetForegroundWindow())


def _default_root_hwnd_at(screen_x: int, screen_y: int) -> int:
    user32 = ctypes.windll.user32
    pt = _POINT(int(screen_x), int(screen_y))
    hwnd = user32.WindowFromPoint(pt)
    if not hwnd:
        return 0
    root = user32.GetAncestor(hwnd, _GA_ROOT)
    return int(root or hwnd)


class SafeGameInput:
    """Opt-in, safety-guarded standard Windows input wrapper for Scarlet Vine Match."""

    def __init__(
        self,
        window: WindowInfo,
        engine: VisionEngine,
        *,
        allow_input: bool = False,
        capture_fn: Callable[[WindowInfo], FrameObservation] | None = None,
        click_fn: Callable[[int, int], int] | None = None,
        foreground_hwnd_fn: Callable[[], int] | None = None,
        window_at_point_fn: Callable[[int, int], int] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.window = window
        self.engine = engine
        self.allow_input = allow_input
        self._capture_fn = capture_fn or self._live_observe
        self._click_fn = click_fn or _send_standard_left_click
        self._foreground_hwnd_fn = foreground_hwnd_fn or _default_foreground_hwnd
        self._window_at_point_fn = window_at_point_fn or _default_root_hwnd_at
        self._sleep = sleep_fn

    def _live_observe(self, window: WindowInfo) -> FrameObservation:
        cap = capture_client_area(window, backend="auto")
        return self.engine.analyze_frame(cap.image_bgr)

    def _assert_input_enabled(self) -> None:
        if not self.allow_input:
            raise InputDisabledError(
                "Read-only mode is active. Pass allow_input=True (--allow-input) to allow standard input."
            )

    def _assert_unobstructed(self, screen_x: int, screen_y: int) -> None:
        root_hwnd = self._window_at_point_fn(screen_x, screen_y)
        if root_hwnd != self.window.hwnd:
            raise InputAbortError(
                f"Target point ({screen_x}, {screen_y}) is covered by another window "
                f"(hwnd={root_hwnd:#x} != game {self.window.hwnd:#x}). Aborting."
            )

    def _assert_foreground(self) -> None:
        fg = self._foreground_hwnd_fn()
        if fg != self.window.hwnd:
            raise InputAbortError(
                f"Game window lost foreground focus (fg={fg:#x} != game {self.window.hwnd:#x}). Aborting."
            )

    def click_client_pixel(
        self,
        client_x: int,
        client_y: int,
        *,
        expected_state: ScreenState,
        require_foreground: bool = True,
    ) -> FrameObservation:
        """Verify guards, send one standard left click, and return the pre-click observation."""
        self._assert_input_enabled()
        if self.window.is_minimized:
            raise InputAbortError("Game window is minimized. Aborting.")

        obs = self._capture_fn(self.window)
        if obs.screen.state is not expected_state:
            raise InputAbortError(
                f"Unexpected screen state {obs.screen.state.value!r} "
                f"(expected {expected_state.value!r}). Aborting."
            )

        sx = self.window.client_left + client_x
        sy = self.window.client_top + client_y
        self._assert_unobstructed(sx, sy)
        if require_foreground:
            self._assert_foreground()

        sent = self._click_fn(sx, sy)
        if sent == 0:
            raise InputAbortError("Windows SendInput returned 0 events (blocked by OS/UIPI). Aborting.")
        return obs

    def click_normalized(
        self,
        rx: float,
        ry: float,
        *,
        expected_state: ScreenState,
        require_foreground: bool = True,
    ) -> FrameObservation:
        cx = int(round(rx * self.window.client_width))
        cy = int(round(ry * self.window.client_height))
        return self.click_client_pixel(
            cx,
            cy,
            expected_state=expected_state,
            require_foreground=require_foreground,
        )

    def probe_click_normalized(
        self,
        rx: float,
        ry: float,
        *,
        action_name: str,
        expected_state: ScreenState,
        require_foreground: bool = False,
        settle_sec: float = 0.65,
    ) -> InputVerificationResult:
        """Send one verification click and check whether the screen state changed."""
        before = self.click_normalized(
            rx,
            ry,
            expected_state=expected_state,
            require_foreground=require_foreground,
        )
        self._sleep(settle_sec)
        after = self._capture_fn(self.window)
        changed = after.screen.state is not before.screen.state
        detail = (
            f"State changed {before.screen.state.value} -> {after.screen.state.value}"
            if changed
            else f"State stayed {after.screen.state.value} (standard input ignored or button inactive)"
        )
        return InputVerificationResult(
            accepted=changed,
            action=action_name,
            state_before=before.screen.state,
            state_after=after.screen.state,
            detail=detail,
        )

    def click_card_and_verify(
        self,
        slot_index: int,
        *,
        expected_selected: bool,
        expected_state: ScreenState = ScreenState.HAND,
        require_foreground: bool = True,
        settle_sec: float = 0.25,
    ) -> InputVerificationResult:
        """Click one card slot in HAND or SEAL_TARGET and verify its `selected` state flipped."""
        self._assert_input_enabled()
        obs = self._capture_fn(self.window)
        if obs.screen.state is not expected_state or obs.hand is None:
            raise InputAbortError(f"Expected {expected_state.value.upper()} screen, got {obs.screen.state.value!r}")

        target = next((c for c in obs.hand.cards if c.slot_index == slot_index), None)
        if target is None:
            raise InputAbortError(f"Card slot {slot_index} not found in detected hand.")
        if target.selected == expected_selected:
            return InputVerificationResult(
                accepted=True,
                action=f"card_slot_{slot_index + 1}",
                state_before=expected_state,
                state_after=expected_state,
                detail=f"Slot {slot_index + 1} already selected={expected_selected}",
            )

        x0, y0, x1, y1 = target.bbox
        # Click slightly right-of-center of the exposed slice so an expanded left neighbor cannot intercept it.
        cx = x0 + int(round((x1 - x0) * 0.58))
        cy = (y0 + y1) // 2
        self.click_client_pixel(
            cx,
            cy,
            expected_state=expected_state,
            require_foreground=require_foreground,
        )
        self._sleep(settle_sec)

        after = self._capture_fn(self.window)
        if after.screen.state is not expected_state or after.hand is None:
            raise InputAbortError(
                f"Screen unexpectedly changed to {after.screen.state.value!r} after clicking card."
            )
        after_card = next((c for c in after.hand.cards if c.slot_index == slot_index), None)
        if after_card is None or after_card.selected != expected_selected:
            actual = None if after_card is None else after_card.selected
            return InputVerificationResult(
                accepted=False,
                action=f"card_slot_{slot_index + 1}",
                state_before=expected_state,
                state_after=after.screen.state,
                detail=(
                    f"Selection mismatch on slot {slot_index + 1}: "
                    f"expected selected={expected_selected}, observed={actual}. "
                    "Aborting (standard input ignored or focus/UIPI blocked)."
                ),
            )
        return InputVerificationResult(
            accepted=True,
            action=f"card_slot_{slot_index + 1}",
            state_before=expected_state,
            state_after=after.screen.state,
            detail=f"Slot {slot_index + 1} ({after_card.card.deck_key}) verified selected={expected_selected}",
        )
