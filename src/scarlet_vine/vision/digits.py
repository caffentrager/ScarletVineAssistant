"""Local OpenCV HUD digit recognizer (no external OCR binary or LLM required)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_GLYPH_W = 20
_GLYPH_H = 28
_WINDOWS_FONT_CANDIDATES: tuple[str, ...] = (
    "georgia.ttf",
    "times.ttf",
    "pala.ttf",
    "cambria.ttc",
    "batang.ttc",
)


@dataclass(frozen=True)
class HudReading:
    money: int | None = None
    turn_current: int | None = None
    turn_total: int | None = None
    my_score: int | None = None
    opponent_score: int | None = None
    discards_left: int | None = None
    plays_left: int | None = None
    hand_count: int | None = None
    hand_limit: int | None = None
    deck_remaining: int | None = None
    deck_total: int | None = None
    preview_rumor: int | None = None
    preview_integrity: int | None = None


def _slice_norm(img: np.ndarray, rx0: float, ry0: float, rx1: float, ry1: float) -> np.ndarray:
    h, w = img.shape[:2]
    x0, x1 = max(0, int(round(rx0 * w))), min(w, int(round(rx1 * w)))
    y0, y1 = max(0, int(round(ry0 * h))), min(h, int(round(ry1 * h)))
    return img[y0:y1, x0:x1]


def _render_glyph(char: str, font: ImageFont.FreeTypeFont) -> np.ndarray | None:
    canvas = Image.new("L", (64, 64), 0)
    ImageDraw.Draw(canvas).text((12, 8), char, fill=255, font=font)
    arr = np.array(canvas)
    ys, xs = np.where(arr > 90)
    if len(xs) == 0:
        return None
    crop = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return cv2.resize(crop, (_GLYPH_W, _GLYPH_H), interpolation=cv2.INTER_AREA)


class HudDigitRecognizer:
    """Reads HUD numbers (scores, turns, plays/discards, money, hand/deck counts) via OpenCV."""

    def __init__(self, fonts_dir: str | Path = r"C:\Windows\Fonts") -> None:
        self._fonts_dir = Path(fonts_dir)
        self._templates: dict[str, list[np.ndarray]] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        chars = "0123456789/()"
        self._templates = {ch: [] for ch in chars}

        for font_name in _WINDOWS_FONT_CANDIDATES:
            fp = self._fonts_dir / font_name
            if not fp.exists():
                continue
            try:
                font = ImageFont.truetype(str(fp), 32)
            except Exception:
                continue
            for ch in chars:
                glyph = _render_glyph(ch, font)
                if glyph is not None:
                    self._templates[ch].append(glyph)

        # Fallback OpenCV Hershey font if no system TrueType fonts were loaded.
        if not any(self._templates.values()):
            for ch in chars:
                canvas = np.zeros((64, 64), dtype=np.uint8)
                cv2.putText(canvas, ch, (12, 46), cv2.FONT_HERSHEY_COMPLEX, 1.1, 255, 2)
                ys, xs = np.where(canvas > 90)
                if len(xs) > 0:
                    crop = canvas[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
                    self._templates[ch].append(
                        cv2.resize(crop, (_GLYPH_W, _GLYPH_H), interpolation=cv2.INTER_AREA)
                    )

        self._loaded = True

    def _classify_glyph(
        self,
        bin_patch: np.ndarray,
        aspect_wh: float,
        allowed: str = "0123456789/",
    ) -> tuple[str, float]:
        self._ensure_loaded()
        norm = cv2.resize(bin_patch, (_GLYPH_W, _GLYPH_H), interpolation=cv2.INTER_AREA)
        best_ch = ""
        best_score = -1.0
        for ch in allowed:
            for tpl in self._templates.get(ch, ()):
                score = float(cv2.matchTemplate(norm, tpl, cv2.TM_CCOEFF_NORMED)[0, 0])
                # Slight aspect-ratio consistency guard for narrow glyphs ('1', '/', '(', ')').
                if ch in ("1", "(", ")") and aspect_wh > 0.62:
                    score -= 0.18
                if ch == "0" and aspect_wh < 0.42:
                    score -= 0.15
                if score > best_score:
                    best_score = score
                    best_ch = ch
        return best_ch, best_score

    def _binarize_text(self, roi_bgr: np.ndarray, *, dark_text: bool = False) -> np.ndarray:
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        if dark_text:
            gray = 255 - gray
        # Adaptive local threshold relative to ROI peak intensity handles both bright and dimmed buttons.
        peak = float(np.percentile(gray, 99.5))
        if peak < 75.0:
            return np.zeros_like(gray)
        thresh = max(65, int(peak * 0.56))
        _, bw = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
        return bw

    def _read_sequence(
        self,
        roi_bgr: np.ndarray,
        *,
        allowed: str = "0123456789/",
        min_conf: float = 0.48,
        dark_text: bool = False,
        min_height_ratio: float = 0.28,
        max_height_ratio: float = 0.90,
        max_aspect_wh: float = 0.95,
    ) -> str:
        if roi_bgr.size == 0:
            return ""
        rh, rw = roi_bgr.shape[:2]
        bw = self._binarize_text(roi_bgr, dark_text=dark_text)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(bw)

        min_h = max(7, int(round(rh * min_height_ratio)))
        max_h = max(min_h + 2, int(round(rh * max_height_ratio)))
        comps: list[tuple[int, int, int, int]] = []
        for idx in range(1, n_lbl):
            x, y, w, h, area = stats[idx]
            if h < min_h or h > max_h or w < 2 or area < 10:
                continue
            if (w / max(h, 1)) > max_aspect_wh:
                continue
            # Ignore border frames touching extreme left/right/top/bottom edges.
            if x == 0 or y == 0 or (x + w) >= rw or (y + h) >= rh:
                continue
            comps.append((int(x), int(y), int(w), int(h)))

        if not comps:
            return ""
        comps.sort(key=lambda item: item[0])

        # Keep components aligned to the dominant text baseline (median y center).
        y_centers = [y + h / 2.0 for _, y, _, h in comps]
        med_yc = float(np.median(y_centers))
        med_h = float(np.median([h for _, _, _, h in comps]))

        chars: list[str] = []
        for x, y, w, h in comps:
            yc = y + h / 2.0
            if abs(yc - med_yc) > max(4.0, med_h * 0.45):
                continue
            patch = bw[y : y + h, x : x + w]
            ch, score = self._classify_glyph(patch, w / max(h, 1), allowed=allowed)
            if score >= min_conf:
                chars.append(ch)
        return "".join(chars)

    def _read_int(
        self,
        roi_bgr: np.ndarray,
        *,
        dark_text: bool = False,
        min_conf: float = 0.48,
    ) -> int | None:
        raw = self._read_sequence(
            roi_bgr, allowed="0123456789", min_conf=min_conf, dark_text=dark_text
        )
        digits = "".join(ch for ch in raw if ch.isdigit())
        return int(digits) if digits else None

    def _read_pair(self, roi_bgr: np.ndarray) -> tuple[int | None, int | None]:
        raw = self._read_sequence(roi_bgr, allowed="0123456789/")
        if "/" not in raw:
            return None, None
        left_s, right_s = raw.split("/", 1)
        left_d = "".join(ch for ch in left_s if ch.isdigit())
        right_d = "".join(ch for ch in right_s if ch.isdigit())
        return (int(left_d) if left_d else None, int(right_d) if right_d else None)

    def _read_paren_digit(self, roi_bgr: np.ndarray, *, dark_text: bool = False) -> int | None:
        """Read single/double digit inside `(N)` on `버리기(4)` / `카드 내기(4)` buttons."""
        raw = self._read_sequence(
            roi_bgr,
            allowed="0123456789()",
            min_conf=0.45,
            dark_text=dark_text,
            min_height_ratio=0.22,
        )
        if "(" in raw and ")" in raw:
            inner = raw.split("(", 1)[1].split(")", 1)[0]
            digits = "".join(ch for ch in inner if ch.isdigit())
            if digits:
                return int(digits)
        # Fallback: last digit cluster on the right half of the button text.
        digits = "".join(ch for ch in raw if ch.isdigit())
        return int(digits[-1]) if digits else None

    def _read_labeled_int(self, roi_bgr: np.ndarray, *, min_conf: float = 0.48) -> int | None:
        """Read center-aligned `<Korean label>: <digits>` supporting 1..7 digits without clipping."""
        if roi_bgr.size == 0:
            return None
        rh, rw = roi_bgr.shape[:2]
        bw = self._binarize_text(roi_bgr, dark_text=False)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(bw)

        # Korean label syllables ('나', '상', '대') are visibly taller (~0.52*rh) than digits (~0.41*rh).
        label_h_thresh = max(14, int(round(rh * 0.47)))
        min_h = max(7, int(round(rh * 0.30)))
        max_h = max(min_h + 2, int(round(rh * 0.85)))

        label_right_x = 0
        candidates: list[tuple[int, int, int, int]] = []
        for idx in range(1, n_lbl):
            x, y, w, h, area = stats[idx]
            if x == 0 or y == 0 or (x + w) >= rw or (y + h) >= rh:
                continue
            if h >= label_h_thresh and w >= int(round(h * 0.55)):
                label_right_x = max(label_right_x, int(x + w))
                continue
            if min_h <= h <= max_h and w >= 2 and area >= 10 and (w / max(h, 1)) <= 0.90:
                candidates.append((int(x), int(y), int(w), int(h)))

        # Keep only digit-sized glyphs strictly to the right of the Korean label prefix.
        digits_comps = sorted(
            (c for c in candidates if c[0] >= label_right_x),
            key=lambda item: item[0],
        )
        if not digits_comps:
            return None

        med_yc = float(np.median([y + h / 2.0 for _, y, _, h in digits_comps]))
        med_h = float(np.median([h for _, _, _, h in digits_comps]))
        chars: list[str] = []
        for x, y, w, h in digits_comps:
            if abs((y + h / 2.0) - med_yc) > max(4.0, med_h * 0.45):
                continue
            ch, score = self._classify_glyph(bw[y : y + h, x : x + w], w / max(h, 1), allowed="0123456789")
            if score >= min_conf and ch.isdigit():
                chars.append(ch)
        return int("".join(chars)) if chars else None

    def _read_turn_pair(self, roi_bgr: np.ndarray) -> tuple[int | None, int | None]:
        """Read centered `턴 N/M` (including wide `20/20`, `24/24`) by anchoring on `/`."""
        if roi_bgr.size == 0:
            return None, None
        rh, rw = roi_bgr.shape[:2]
        bw = self._binarize_text(roi_bgr, dark_text=False)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(bw)

        min_h = max(7, int(round(rh * 0.28)))
        max_h = max(min_h + 2, int(round(rh * 0.90)))
        comps: list[tuple[int, int, int, int]] = []
        for idx in range(1, n_lbl):
            x, y, w, h, area = stats[idx]
            if x == 0 or y == 0 or (x + w) >= rw or (y + h) >= rh:
                continue
            if min_h <= h <= max_h and w >= 2 and area >= 10 and (w / max(h, 1)) <= 1.15:
                comps.append((int(x), int(y), int(w), int(h)))
        if len(comps) < 3:
            return None, None
        comps.sort(key=lambda item: item[0])

        # Identify `/` as the component with strongest slash match (also taller than digits).
        slash_idx = -1
        best_slash_score = -1.0
        for idx, (x, y, w, h) in enumerate(comps):
            if idx == 0 or idx == len(comps) - 1:
                continue
            ch, score = self._classify_glyph(bw[y : y + h, x : x + w], w / max(h, 1), allowed="0123456789/")
            if ch == "/" and score > best_slash_score:
                best_slash_score = score
                slash_idx = idx
        if slash_idx < 0:
            return self._read_pair(roi_bgr)

        # Right of `/`: contiguous digits (stop at large horizontal gap).
        sx, _, sw, sh = comps[slash_idx]
        max_digit_gap = max(5, int(round(sh * 0.32)))

        right_digits: list[str] = []
        prev_right = sx + sw
        for x, y, w, h in comps[slash_idx + 1 :]:
            if (x - prev_right) > max_digit_gap:
                break
            ch, score = self._classify_glyph(bw[y : y + h, x : x + w], w / max(h, 1), allowed="0123456789")
            if score >= 0.48 and ch.isdigit():
                right_digits.append(ch)
                prev_right = x + w

        # Left of `/`: walk backwards through tightly spaced digits, stopping at the space after `턴`.
        left_digits: list[str] = []
        next_left = sx
        for x, y, w, h in reversed(comps[:slash_idx]):
            gap = next_left - (x + w)
            if gap > max_digit_gap:
                break
            ch, score = self._classify_glyph(bw[y : y + h, x : x + w], w / max(h, 1), allowed="0123456789")
            if score >= 0.48 and ch.isdigit():
                left_digits.append(ch)
                next_left = x
        left_digits.reverse()

        cur_val = int("".join(left_digits)) if left_digits else None
        tot_val = int("".join(right_digits)) if right_digits else None
        return cur_val, tot_val

    def read_hand_hud(self, image_bgr: np.ndarray) -> HudReading:
        """Read all numeric HUD indicators from a HAND screen."""
        money = self._read_int(_slice_norm(image_bgr, 0.194, 0.036, 0.242, 0.072))

        turn_cur, turn_tot = self._read_turn_pair(_slice_norm(image_bgr, 0.850, 0.062, 0.916, 0.095))
        my_score = self._read_labeled_int(_slice_norm(image_bgr, 0.770, 0.128, 0.870, 0.158))
        opp_score = self._read_labeled_int(_slice_norm(image_bgr, 0.888, 0.128, 0.988, 0.158))

        # Button text turns dark on light beige when active (cards selected).
        discard_roi = _slice_norm(image_bgr, 0.355, 0.618, 0.405, 0.656)
        discards_left = self._read_paren_digit(discard_roi, dark_text=False)

        play_roi = _slice_norm(image_bgr, 0.648, 0.618, 0.695, 0.656)
        play_is_bright = float(cv2.cvtColor(play_roi, cv2.COLOR_BGR2GRAY).mean()) > 140.0
        plays_left = self._read_paren_digit(play_roi, dark_text=play_is_bright)

        hand_cnt, hand_lim = self._read_pair(_slice_norm(image_bgr, 0.478, 0.914, 0.522, 0.946))
        deck_rem, deck_tot = self._read_pair(_slice_norm(image_bgr, 0.800, 0.928, 0.858, 0.962))

        # Preview Rumor (Chips) x Integrity (Mult) only appears as digits when cards are selected.
        preview_rumor = self._read_int(
            _slice_norm(image_bgr, 0.405, 0.116, 0.480, 0.156), min_conf=0.62
        )
        preview_integrity = self._read_int(
            _slice_norm(image_bgr, 0.520, 0.116, 0.595, 0.156), min_conf=0.62
        )

        return HudReading(
            money=money,
            turn_current=turn_cur,
            turn_total=turn_tot,
            my_score=my_score,
            opponent_score=opp_score,
            discards_left=discards_left,
            plays_left=plays_left,
            hand_count=hand_cnt,
            hand_limit=hand_lim,
            deck_remaining=deck_rem,
            deck_total=deck_tot,
            preview_rumor=preview_rumor,
            preview_integrity=preview_integrity,
        )

    def read_shop_hud(self, image_bgr: np.ndarray) -> HudReading:
        """Read numeric HUD indicators present on the SHOP screen."""
        money = self._read_int(_slice_norm(image_bgr, 0.175, 0.036, 0.235, 0.072))
        deck_rem, deck_tot = self._read_pair(_slice_norm(image_bgr, 0.778, 0.920, 0.840, 0.955))
        return HudReading(money=money, deck_remaining=deck_rem, deck_total=deck_tot)

    def read_seal_target_hud(self, image_bgr: np.ndarray) -> HudReading:
        """Read hand/deck counts visible on the SEAL_TARGET modal."""
        hand_cnt, hand_lim = self._read_pair(_slice_norm(image_bgr, 0.478, 0.914, 0.522, 0.946))
        deck_rem, deck_tot = self._read_pair(_slice_norm(image_bgr, 0.800, 0.928, 0.858, 0.962))
        return HudReading(
            hand_count=hand_cnt,
            hand_limit=hand_lim,
            deck_remaining=deck_rem,
            deck_total=deck_tot,
        )
