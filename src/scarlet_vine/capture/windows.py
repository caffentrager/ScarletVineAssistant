"""Read-only Windows client-area capture for Silver Palace."""

from __future__ import annotations

import ctypes
import json
from collections.abc import Sequence
from ctypes import wintypes
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageGrab

DEFAULT_TITLE_PATTERNS: tuple[str, ...] = ("SilverPalace", "Silver Palace", "실버 팰리스")
DEFAULT_CLASS_NAMES: tuple[str, ...] = ("UnrealWindow",)
DEFAULT_EXCLUDE_TITLES: tuple[str, ...] = (
    "Chrome",
    "Edge",
    "Firefox",
    "Launcher",
    "Discord",
    "ScarletVineAssistant",
)

_PW_RENDERFULLCONTENT = 0x00000002
_SRCCOPY = 0x00CC0020
_DIB_RGB_COLORS = 0
_BI_RGB = 0


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", ctypes.c_long),
        ("biHeight", ctypes.c_long),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", ctypes.c_long),
        ("biYPelsPerMeter", ctypes.c_long),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    class_name: str
    pid: int
    client_left: int
    client_top: int
    client_width: int
    client_height: int
    window_left: int
    window_top: int
    window_width: int
    window_height: int
    is_minimized: bool

    @property
    def client_bbox(self) -> tuple[int, int, int, int]:
        return (
            self.client_left,
            self.client_top,
            self.client_left + self.client_width,
            self.client_top + self.client_height,
        )


@dataclass(frozen=True)
class CaptureResult:
    image_bgr: np.ndarray
    window: WindowInfo
    backend_used: str
    captured_at: str

    @property
    def mean_brightness(self) -> float:
        return float(self.image_bgr.mean())


def _enable_dpi_awareness() -> None:
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def list_visible_windows(
    *,
    min_width: int = 200,
    min_height: int = 150,
) -> list[WindowInfo]:
    """Enumerate visible top-level windows with physical client-area coordinates."""
    _enable_dpi_awareness()
    user32 = ctypes.windll.user32
    windows: list[WindowInfo] = []

    wnd_enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        title_len = user32.GetWindowTextLengthW(hwnd)
        if title_len == 0:
            return True

        title_buf = ctypes.create_unicode_buffer(title_len + 1)
        user32.GetWindowTextW(hwnd, title_buf, title_len + 1)
        cls_buf = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls_buf, 256)

        is_min = bool(user32.IsIconic(hwnd))
        crect = wintypes.RECT()
        wrect = wintypes.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(crect))
        user32.GetWindowRect(hwnd, ctypes.byref(wrect))

        cw = crect.right - crect.left
        ch = crect.bottom - crect.top
        if not is_min and (cw < min_width or ch < min_height):
            return True

        origin = _POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(origin))

        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))

        windows.append(
            WindowInfo(
                hwnd=int(hwnd),
                title=title_buf.value,
                class_name=cls_buf.value,
                pid=int(pid.value),
                client_left=int(origin.x),
                client_top=int(origin.y),
                client_width=int(cw),
                client_height=int(ch),
                window_left=int(wrect.left),
                window_top=int(wrect.top),
                window_width=int(wrect.right - wrect.left),
                window_height=int(wrect.bottom - wrect.top),
                is_minimized=is_min,
            )
        )
        return True

    user32.EnumWindows(wnd_enum_proc(_callback), 0)
    return windows


def select_game_window(
    windows: Sequence[WindowInfo],
    *,
    title_patterns: Sequence[str] = DEFAULT_TITLE_PATTERNS,
    preferred_classes: Sequence[str] = DEFAULT_CLASS_NAMES,
    exclude_substrings: Sequence[str] = DEFAULT_EXCLUDE_TITLES,
) -> WindowInfo | None:
    """Pick the best matching Silver Palace game window from an enumerated list."""
    patterns_lower = tuple(p.lower() for p in title_patterns)
    classes_lower = tuple(c.lower() for c in preferred_classes)
    excludes_lower = tuple(e.lower() for e in exclude_substrings)

    scored: list[tuple[int, int, WindowInfo]] = []
    for win in windows:
        title_clean = win.title.strip()
        title_low = title_clean.lower()
        cls_low = win.class_name.lower()

        if any(ex in title_low for ex in excludes_lower):
            continue

        title_match = any(pat in title_low for pat in patterns_lower)
        class_match = cls_low in classes_lower
        if not title_match:
            continue

        score = 0
        if class_match:
            score += 100
        if any(title_low == pat for pat in patterns_lower):
            score += 50
        if not win.is_minimized:
            score += 20
        area = win.client_width * win.client_height
        scored.append((score, area, win))

    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return scored[0][2]


def find_game_window(
    *,
    title_patterns: Sequence[str] = DEFAULT_TITLE_PATTERNS,
    preferred_classes: Sequence[str] = DEFAULT_CLASS_NAMES,
    exclude_substrings: Sequence[str] = DEFAULT_EXCLUDE_TITLES,
) -> WindowInfo | None:
    windows = list_visible_windows()
    return select_game_window(
        windows,
        title_patterns=title_patterns,
        preferred_classes=preferred_classes,
        exclude_substrings=exclude_substrings,
    )


def _capture_via_printwindow(window: WindowInfo) -> np.ndarray:
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32

    w = window.window_width
    h = window.window_height
    if w <= 0 or h <= 0:
        raise RuntimeError(f"Window has invalid size {w}x{h}")

    hwnd_dc = user32.GetWindowDC(window.hwnd)
    if not hwnd_dc:
        raise RuntimeError("GetWindowDC returned null")

    mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
    bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
    old_obj = gdi32.SelectObject(mem_dc, bmp)
    try:
        ok = user32.PrintWindow(window.hwnd, mem_dc, _PW_RENDERFULLCONTENT)
        if not ok:
            raise RuntimeError("PrintWindow failed")

        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = _BI_RGB

        buf = ctypes.create_string_buffer(w * h * 4)
        lines = gdi32.GetDIBits(mem_dc, bmp, 0, h, buf, ctypes.byref(bmi), _DIB_RGB_COLORS)
        if lines == 0:
            raise RuntimeError("GetDIBits returned 0 scanlines")

        bgra = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))
        bgr = bgra[:, :, :3].copy()
    finally:
        gdi32.SelectObject(mem_dc, old_obj)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(window.hwnd, hwnd_dc)

    # Crop strictly to the client area inside the window frame.
    x0 = max(0, window.client_left - window.window_left)
    y0 = max(0, window.client_top - window.window_top)
    x1 = min(w, x0 + window.client_width)
    y1 = min(h, y0 + window.client_height)
    return bgr[y0:y1, x0:x1].copy()


def _capture_via_screen_crop(window: WindowInfo) -> np.ndarray:
    _enable_dpi_awareness()
    rgb_img = ImageGrab.grab(bbox=window.client_bbox, all_screens=True)
    rgb = np.array(rgb_img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def capture_client_area(
    window: WindowInfo,
    *,
    backend: str = "auto",
) -> CaptureResult:
    """Capture the client area of `window` in read-only mode.

    `backend`:
    - "auto": tries PrintWindow(PW_RENDERFULLCONTENT) first; falls back to screen crop
      if PrintWindow fails or yields an all-black frame.
    - "printwindow": PrintWindow only.
    - "screen": Desktop ImageGrab cropped to window client bbox.
    """
    if window.is_minimized or window.client_width <= 0 or window.client_height <= 0:
        raise RuntimeError(
            f"Cannot capture minimized or zero-sized window {window.title!r} "
            f"({window.client_width}x{window.client_height})"
        )

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if backend == "printwindow":
        img = _capture_via_printwindow(window)
        used = "printwindow"
    elif backend == "screen":
        img = _capture_via_screen_crop(window)
        used = "screen"
    elif backend == "auto":
        img = None
        used = "printwindow"
        try:
            candidate = _capture_via_printwindow(window)
            if float(candidate.mean()) >= 1.0:
                img = candidate
        except Exception:
            img = None
        if img is None:
            img = _capture_via_screen_crop(window)
            used = "screen"
    else:
        raise ValueError(f"Unsupported backend: {backend!r}")

    return CaptureResult(
        image_bgr=img,
        window=window,
        backend_used=used,
        captured_at=now,
    )


def save_capture(result: CaptureResult, out_path: str | Path) -> tuple[Path, Path]:
    """Save capture PNG and a sidecar metadata JSON file."""
    png_path = Path(out_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(png_path), result.image_bgr)
    if not ok:
        raise RuntimeError(f"cv2.imwrite failed for {png_path}")

    meta_path = png_path.with_suffix(".json")
    meta = {
        "captured_at": result.captured_at,
        "backend_used": result.backend_used,
        "image_shape": list(result.image_bgr.shape),
        "mean_brightness": round(result.mean_brightness, 2),
        "window": asdict(result.window),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return png_path, meta_path
