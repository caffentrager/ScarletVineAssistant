"""OpenCV recognizer for owned Confidant slots on the left panel (`정보원 N/5`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scarlet_vine.data import ScarletGambitDataset, load_dataset

from .cards import DEFAULT_ASSETS_DIR
from .classifier import ScreenState

# Left panel slot coordinates differ slightly vertically between HAND and SHOP screens.
_HAND_PANEL_X0 = 0.140
_HAND_PANEL_X1 = 0.212
_HAND_SLOT_Y0_START = 0.145

_SHOP_PANEL_X0 = 0.132
_SHOP_PANEL_X1 = 0.208
_SHOP_SLOT_Y0_START = 0.231

_SLOT_HEIGHT = 0.058
_SLOT_Y_STEP = 0.060
_MAX_SLOTS = 6  # 5 default + Fervour expansion

# Red `[N | 판매]` button center X on SHOP (appears immediately right of clicked Confidant slot).
_SHOP_SELL_BTN_X = 0.245


@dataclass(frozen=True)
class DetectedOwnedConfidant:
    slot_index: int
    confidant_id: int
    name: str
    confidence: float
    click_norm: tuple[float, float] = (0.169, 0.257)
    sell_button_norm: tuple[float, float] = (_SHOP_SELL_BTN_X, 0.257)


def _load_trimmed_conf_bgr(path: Path) -> tuple[np.ndarray, int]:
    """Load RGBA icon over dark background, trim alpha margins, and return (bgr, original_height)."""
    im = Image.open(path).convert("RGBA")
    arr = np.array(im)
    orig_h = int(arr.shape[0])
    alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
    rgb = arr[:, :, :3].astype(np.float32)
    comp = (rgb * alpha + np.array([25.0, 20.0, 26.0], dtype=np.float32) * (1.0 - alpha)).astype(
        np.uint8
    )
    bgr = cv2.cvtColor(comp, cv2.COLOR_RGB2BGR)
    ys, xs = np.where(arr[:, :, 3] > 20)
    if len(xs) > 10 and len(ys) > 10:
        bgr = bgr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return bgr, orig_h


def is_confidant_sell_button_open(
    image_bgr: np.ndarray,
    sell_button_norm: tuple[float, float],
) -> bool:
    """Return True if the red `[N | 판매]` popup pill is visible at `sell_button_norm`."""
    if image_bgr.size == 0:
        return False
    h, w = image_bgr.shape[:2]
    cx, cy = sell_button_norm
    x0 = max(0, int(round((cx - 0.030) * w)))
    x1 = min(w, int(round((cx + 0.030) * w)))
    y0 = max(0, int(round((cy - 0.012) * h)))
    y1 = min(h, int(round((cy + 0.012) * h)))
    crop = image_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    red_frac = float(
        (((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 165)) & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 70)).mean()
    )
    mean_v = float(hsv[:, :, 2].mean())
    return red_frac >= 0.38 and mean_v >= 75.0


class OwnedConfidantRecognizer:
    """Detects and identifies owned Confidants in the left-side `정보원` stack (HAND & SHOP)."""

    def __init__(
        self,
        *,
        assets_dir: str | Path | None = None,
        dataset: ScarletGambitDataset | None = None,
    ) -> None:
        self.assets_dir = Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR
        self.dataset = dataset or load_dataset()
        self._templates: list[tuple[int, str, tuple[np.ndarray, np.ndarray], int]] = []
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        for c in self.dataset.confidants:
            if not c.img:
                continue
            fp = self.assets_dir / Path(c.img).name
            if fp.exists() and fp.is_file():
                base, orig_h = _load_trimmed_conf_bgr(fp)
                rots = (
                    base,
                    cv2.rotate(base, cv2.ROTATE_90_COUNTERCLOCKWISE),
                )
                self._templates.append((c.id, c.name or f"Confidant #{c.id}", rots, orig_h))
        self._loaded = True

    def recognize_owned(
        self,
        image_bgr: np.ndarray,
        *,
        screen: ScreenState = ScreenState.HAND,
        min_confidence: float = 0.50,
    ) -> tuple[DetectedOwnedConfidant, ...]:
        self._ensure_loaded()
        if not self._templates or image_bgr.size == 0:
            return ()

        is_shop = screen is ScreenState.SHOP
        px0 = _SHOP_PANEL_X0 if is_shop else _HAND_PANEL_X0
        px1 = _SHOP_PANEL_X1 if is_shop else _HAND_PANEL_X1
        y0_start = _SHOP_SLOT_Y0_START if is_shop else _HAND_SLOT_Y0_START

        h, w = image_bgr.shape[:2]
        x0 = max(0, int(round(px0 * w)))
        x1 = min(w, int(round(px1 * w)))
        out: list[DetectedOwnedConfidant] = []

        for idx in range(_MAX_SLOTS):
            ry0 = y0_start + idx * _SLOT_Y_STEP
            ry1 = ry0 + _SLOT_HEIGHT
            y0 = max(0, int(round(ry0 * h)))
            y1 = min(h, int(round(ry1 * h)))
            crop = image_bgr[y0:y1, x0:x1]
            if crop.size == 0:
                break

            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            # Empty slot is dark background (max <= 35, frac>120 == 0.0).
            if int(gray.max()) < 90 or float((gray > 120).mean()) < 0.08:
                break

            ch, cw = crop.shape[:2]
            best_score = -1.0
            best_id = 0
            best_name = ""
            for cid, cname, rots, orig_h in self._templates:
                score = -1.0
                for tpl in rots:
                    th0, tw0 = tpl.shape[:2]
                    for cscale in (0.78, 0.88, 0.96):
                        scale = (ch * cscale) / max(1, orig_h)
                        tw = max(10, int(round(tw0 * scale)))
                        th = max(10, int(round(th0 * scale)))
                        if th < ch and tw < cw:
                            tr = cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA)
                            score = max(
                                score,
                                float(cv2.matchTemplate(crop, tr, cv2.TM_CCOEFF_NORMED).max()),
                            )
                if score > best_score:
                    best_score = score
                    best_id = cid
                    best_name = cname

            slot_cx = (px0 + px1) / 2.0
            slot_cy = ry0 + _SLOT_HEIGHT * 0.48
            if best_score >= min_confidence:
                out.append(
                    DetectedOwnedConfidant(
                        slot_index=idx,
                        confidant_id=best_id,
                        name=best_name,
                        confidence=round(best_score, 3),
                        click_norm=(round(slot_cx, 4), round(slot_cy, 4)),
                        sell_button_norm=(_SHOP_SELL_BTN_X, round(slot_cy, 4)),
                    )
                )

        return tuple(out)
