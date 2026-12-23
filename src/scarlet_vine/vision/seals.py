"""OpenCV recognizer for owned Wax Seals on the right panel (`실링 왁스 인장 N/2`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scarlet_vine.data import ScarletGambitDataset, load_dataset

from .cards import DEFAULT_ASSETS_DIR
from .classifier import ScreenState

# Right-panel vertical band differs between HAND and SHOP screens.
_HAND_Y0 = 0.196
_HAND_Y1 = 0.301
_SHOP_Y0 = 0.280
_SHOP_Y1 = 0.384

# Horizontal slot bounds (center-aligned: 1 seal sits in center, 2 seals sit left + right).
_SLOT_1OF2_X = (0.819, 0.857)
_SLOT_2OF2_LEFT_X = (0.799, 0.836)
_SLOT_2OF2_RIGHT_X = (0.840, 0.877)
_OUTER_LEFT_X = (0.800, 0.816)
_OUTER_RIGHT_X = (0.860, 0.876)

# Popup button offsets directly beneath the clicked seal center `(cx, cy)`.
_SELL_DY = 0.071
_USE_DY = 0.125


@dataclass(frozen=True)
class DetectedOwnedSeal:
    slot_index: int
    seal_id: int
    name: str
    confidence: float
    click_norm: tuple[float, float]
    sell_button_norm: tuple[float, float]
    use_button_norm: tuple[float, float]


def _load_seal_bgr(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGBA")
    arr = np.array(im)
    alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
    rgb = arr[:, :, :3].astype(np.float32)
    comp = (rgb * alpha + np.array([110.0, 24.0, 32.0], dtype=np.float32) * (1.0 - alpha)).astype(
        np.uint8
    )
    return cv2.cvtColor(comp, cv2.COLOR_RGB2BGR)


def is_seal_use_button_enabled(
    image_bgr: np.ndarray,
    use_button_norm: tuple[float, float],
) -> bool:
    """Return True if the gold `사용하기` button beneath a clicked Wax Seal is active/clickable."""
    if image_bgr.size == 0:
        return False
    h, w = image_bgr.shape[:2]
    cx, cy = use_button_norm
    x0 = max(0, int(round((cx - 0.030) * w)))
    x1 = min(w, int(round((cx + 0.030) * w)))
    y0 = max(0, int(round((cy - 0.012) * h)))
    y1 = min(h, int(round((cy + 0.012) * h)))
    crop = image_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gold_frac = float(
        ((hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 34) & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 95)).mean()
    )
    mean_v = float(hsv[:, :, 2].mean())
    return gold_frac >= 0.08 and mean_v >= 72.0


def _wax_presence_score(crop: np.ndarray) -> float:
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    red_frac = float(
        (((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 165)) & (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 60)).mean()
    )
    white_frac = float(((hsv[:, :, 2] > 160) & (hsv[:, :, 1] < 55)).mean())
    return red_frac + white_frac


class OwnedSealRecognizer:
    """Detects and identifies owned Wax Seals (0, 1, or 2 slots) on HAND and SHOP screens."""

    def __init__(
        self,
        *,
        assets_dir: str | Path | None = None,
        dataset: ScarletGambitDataset | None = None,
    ) -> None:
        self.assets_dir = Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR
        self.dataset = dataset or load_dataset()
        self._templates: list[tuple[int, str, np.ndarray]] = []
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        for s in self.dataset.seals:
            if not s.img:
                continue
            fp = self.assets_dir / Path(s.img).name
            if fp.exists() and fp.is_file():
                self._templates.append((s.id, s.name or f"Seal #{s.id}", _load_seal_bgr(fp)))
        self._loaded = True

    def _match_crop(self, crop: np.ndarray) -> tuple[int, str, float]:
        ch, cw = crop.shape[:2]
        best_score = -1.0
        best_id = 0
        best_name = ""
        for sid, sname, tpl in self._templates:
            score = -1.0
            for frac in (0.72, 0.84, 0.94):
                tw = max(14, int(round(cw * frac)))
                th = max(14, int(round(tw * tpl.shape[0] / max(1, tpl.shape[1]))))
                if th < ch and tw < cw:
                    tr = cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA)
                    score = max(score, float(cv2.matchTemplate(crop, tr, cv2.TM_CCOEFF_NORMED).max()))
            if score > best_score:
                best_score = score
                best_id = sid
                best_name = sname
        return best_id, best_name, max(0.0, best_score)

    def recognize_owned(
        self,
        image_bgr: np.ndarray,
        *,
        screen: ScreenState = ScreenState.HAND,
        min_confidence: float = 0.42,
    ) -> tuple[DetectedOwnedSeal, ...]:
        self._ensure_loaded()
        if not self._templates or image_bgr.size == 0:
            return ()

        y0f, y1f = (_SHOP_Y0, _SHOP_Y1) if screen is ScreenState.SHOP else (_HAND_Y0, _HAND_Y1)
        h, w = image_bgr.shape[:2]
        y0 = max(0, int(round(y0f * h)))
        y1 = min(h, int(round(y1f * h)))
        cy = (y0f + y1f) / 2.0

        def _slice_x(xpair: tuple[float, float]) -> np.ndarray:
            return image_bgr[y0:y1, max(0, int(round(xpair[0] * w))) : min(w, int(round(xpair[1] * w)))]

        outer_l = _wax_presence_score(_slice_x(_OUTER_LEFT_X))
        outer_r = _wax_presence_score(_slice_x(_OUTER_RIGHT_X))
        center_score = _wax_presence_score(_slice_x(_SLOT_1OF2_X))

        slot_boxes: list[tuple[int, tuple[float, float]]] = []
        if outer_l >= 0.25 and outer_r >= 0.25:
            slot_boxes = [(0, _SLOT_2OF2_LEFT_X), (1, _SLOT_2OF2_RIGHT_X)]
        elif center_score >= 0.25:
            slot_boxes = [(0, _SLOT_1OF2_X)]
        else:
            return ()

        out: list[DetectedOwnedSeal] = []
        for idx, xpair in slot_boxes:
            crop = _slice_x(xpair)
            sid, sname, conf = self._match_crop(crop)
            if conf >= min_confidence and sid > 0:
                cx = (xpair[0] + xpair[1]) / 2.0
                out.append(
                    DetectedOwnedSeal(
                        slot_index=idx,
                        seal_id=sid,
                        name=sname,
                        confidence=round(conf, 3),
                        click_norm=(round(cx, 4), round(cy, 4)),
                        sell_button_norm=(round(cx, 4), round(cy + _SELL_DY, 4)),
                        use_button_norm=(round(cx, 4), round(cy + _USE_DY, 4)),
                    )
                )

        return tuple(out)

    def recognize_active_modal_seal(
        self,
        image_bgr: np.ndarray,
        *,
        min_confidence: float = 0.42,
    ) -> DetectedOwnedSeal | None:
        """Identify the enlarged active Wax Seal displayed on the right of SEAL_TARGET."""
        self._ensure_loaded()
        if not self._templates or image_bgr.size == 0:
            return None
        h, w = image_bgr.shape[:2]
        crop = image_bgr[
            max(0, int(round(0.275 * h))) : min(h, int(round(0.456 * h))),
            max(0, int(round(0.800 * w))) : min(w, int(round(0.870 * w))),
        ]
        if crop.size == 0 or _wax_presence_score(crop) < 0.25:
            return None
        sid, sname, conf = self._match_crop(crop)
        if conf < min_confidence or sid <= 0:
            return None
        return DetectedOwnedSeal(
            slot_index=0,
            seal_id=sid,
            name=sname,
            confidence=round(conf, 3),
            click_norm=(0.835, 0.366),
            sell_button_norm=(0.372, 0.913),
            use_button_norm=(0.628, 0.913),
        )
