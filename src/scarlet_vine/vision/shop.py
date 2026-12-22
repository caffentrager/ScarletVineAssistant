"""OpenCV shop item recognizer for the 2x2 Table Service grid."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scarlet_vine.data import ScarletGambitDataset, load_dataset

from .cards import DEFAULT_ASSETS_DIR
from .digits import HudDigitRecognizer

# Normalized (icon_bbox, price_bbox, buy_button_center) for the 2x2 Table Service grid.
_SHOP_SLOT_LAYOUT: tuple[
    tuple[tuple[float, float, float, float], tuple[float, float, float, float], tuple[float, float]],
    ...,
] = (
    ((0.231, 0.264, 0.305, 0.452), (0.415, 0.426, 0.448, 0.455), (0.448, 0.440)),
    ((0.514, 0.264, 0.588, 0.452), (0.698, 0.426, 0.731, 0.455), (0.731, 0.440)),
    ((0.231, 0.468, 0.305, 0.654), (0.415, 0.629, 0.448, 0.658), (0.448, 0.643)),
    ((0.514, 0.468, 0.588, 0.654), (0.698, 0.629, 0.731, 0.658), (0.731, 0.643)),
)


@dataclass(frozen=True)
class ShopSlotItem:
    slot_index: int  # 0..3 (TL, TR, BL, BR)
    category: str  # "confidant", "lager", "seal", or "empty"
    item_id: int | None
    name: str
    hand_name: str | None  # populated for lagers
    price: int | None
    confidence: float
    sold_out: bool
    buy_button_norm: tuple[float, float]


def _slice_norm(img: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    return img[
        max(0, int(round(y0 * h))) : min(h, int(round(y1 * h))),
        max(0, int(round(x0 * w))) : min(w, int(round(x1 * w))),
    ]


def _load_rgba_bgr(path: Path, bg_rgb: tuple[float, float, float]) -> np.ndarray:
    im = Image.open(path).convert("RGBA")
    arr = np.array(im)
    alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
    rgb = arr[:, :, :3].astype(np.float32)
    comp = (rgb * alpha + np.array(bg_rgb, dtype=np.float32) * (1.0 - alpha)).astype(np.uint8)
    return cv2.cvtColor(comp, cv2.COLOR_RGB2BGR)


class ShopRecognizer:
    """Identifies Table Service items (Confidants, Lagers, Wax Seals) and prices via OpenCV."""

    def __init__(
        self,
        *,
        assets_dir: str | Path | None = None,
        dataset: ScarletGambitDataset | None = None,
    ) -> None:
        self.assets_dir = Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR
        self.dataset = dataset or load_dataset()
        self.digits = HudDigitRecognizer()
        self._conf_tpls: list[tuple[int, str, np.ndarray]] = []
        self._lager_tpls: list[tuple[str, str, np.ndarray]] = []
        self._seal_tpls: list[tuple[int, str, np.ndarray]] = []
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        for c in self.dataset.confidants:
            if not c.img:
                continue
            fp = self.assets_dir / Path(c.img).name
            if fp.exists() and fp.is_file():
                self._conf_tpls.append((c.id, c.name, _load_rgba_bgr(fp, (25.0, 20.0, 26.0))))
        for lg in self.dataset.lagers:
            if not lg.img:
                continue
            fp = self.assets_dir / Path(lg.img).name
            if fp.exists() and fp.is_file():
                self._lager_tpls.append((lg.name, lg.hand, _load_rgba_bgr(fp, (215.0, 210.0, 185.0))))
        for sl in self.dataset.seals:
            if not sl.img:
                continue
            fp = self.assets_dir / Path(sl.img).name
            if fp.exists() and fp.is_file():
                self._seal_tpls.append((sl.id, sl.name, _load_rgba_bgr(fp, (110.0, 24.0, 32.0))))
        self._loaded = True

    @staticmethod
    def _match_templates(
        crop: np.ndarray,
        templates: list[tuple],
        *,
        fracs: tuple[float, ...] = (0.72, 0.82, 0.92),
        crop_margins: tuple[float, float, float, float] = (0.10, 0.90, 0.06, 0.94),
    ) -> tuple[float, tuple | None]:
        if crop.size == 0 or not templates:
            return 0.0, None
        ch, cw = crop.shape[:2]
        y0m, y1m, x0m, x1m = crop_margins
        inner = crop[int(ch * y0m) : int(ch * y1m), int(cw * x0m) : int(cw * x1m)]
        ih, iw = inner.shape[:2]
        if ih < 16 or iw < 16:
            return 0.0, None

        best_score = -1.0
        best_meta: tuple | None = None
        for entry in templates:
            tpl = entry[-1]
            score = -1.0
            for frac in fracs:
                tw = max(16, int(round(iw * frac)))
                th = max(16, int(round(tw * tpl.shape[0] / max(1, tpl.shape[1]))))
                if th < ih and tw < iw:
                    tr = cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA)
                    score = max(score, float(cv2.matchTemplate(inner, tr, cv2.TM_CCOEFF_NORMED).max()))
            if score > best_score:
                best_score = score
                best_meta = entry[:-1]
        return max(0.0, best_score), best_meta

    def recognize_shop(self, image_bgr: np.ndarray) -> tuple[ShopSlotItem, ...]:
        self._ensure_loaded()
        items: list[ShopSlotItem] = []

        for idx, (icon_box, price_box, buy_xy) in enumerate(_SHOP_SLOT_LAYOUT):
            icon_crop = _slice_norm(image_bgr, icon_box)
            price_crop = _slice_norm(image_bgr, price_box)
            price = self.digits._read_int(price_crop)

            # Empty / sold-out slot check: very low brightness variance & no readable price.
            gray = cv2.cvtColor(icon_crop, cv2.COLOR_BGR2GRAY)
            is_empty = price is None and float(gray.std()) < 22.0
            if is_empty:
                items.append(
                    ShopSlotItem(
                        slot_index=idx,
                        category="empty",
                        item_id=None,
                        name="",
                        hand_name=None,
                        price=None,
                        confidence=0.0,
                        sold_out=True,
                        buy_button_norm=buy_xy,
                    )
                )
                continue

            hsv = cv2.cvtColor(icon_crop, cv2.COLOR_BGR2HSV)
            gold_frac = float(
                ((hsv[:, :, 0] >= 18) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] > 65) & (hsv[:, :, 2] > 95)).mean()
            )
            red_frac = float(
                (((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 166)) & (hsv[:, :, 1] > 85) & (hsv[:, :, 2] > 85)).mean()
            )

            if red_frac >= 0.18:
                score, meta = self._match_templates(icon_crop, self._seal_tpls)
                sid = meta[0] if meta else None
                sname = (meta[1] or f"Seal #{sid}") if meta else "Unknown Seal"
                items.append(
                    ShopSlotItem(
                        slot_index=idx,
                        category="seal",
                        item_id=sid,
                        name=sname,
                        hand_name=None,
                        price=price,
                        confidence=round(score, 3),
                        sold_out=False,
                        buy_button_norm=buy_xy,
                    )
                )
            elif gold_frac >= 0.10:
                # Lager assets are full 236x360 framed cards; slide inner template over padded slot.
                padded_box = (
                    max(0.0, icon_box[0] - 0.010),
                    max(0.0, icon_box[1] - 0.014),
                    min(1.0, icon_box[2] + 0.010),
                    min(1.0, icon_box[3] + 0.014),
                )
                padded_crop = _slice_norm(image_bgr, padded_box)
                score, meta = self._match_templates(
                    padded_crop,
                    self._lager_tpls,
                    fracs=(0.76, 0.82, 0.88),
                    crop_margins=(0.0, 1.0, 0.0, 1.0),
                )
                lname = meta[0] if meta else "Unknown Lager"
                hname = meta[1] if meta else None
                items.append(
                    ShopSlotItem(
                        slot_index=idx,
                        category="lager",
                        item_id=None,
                        name=lname,
                        hand_name=hname,
                        price=price,
                        confidence=round(score, 3),
                        sold_out=False,
                        buy_button_norm=buy_xy,
                    )
                )
            else:
                score, meta = self._match_templates(icon_crop, self._conf_tpls)
                cid = meta[0] if meta else None
                cname = (meta[1] or f"Confidant #{cid}") if meta else "Unknown Confidant"
                items.append(
                    ShopSlotItem(
                        slot_index=idx,
                        category="confidant",
                        item_id=cid,
                        name=cname,
                        hand_name=None,
                        price=price,
                        confidence=round(score, 3),
                        sold_out=False,
                        buy_button_norm=buy_xy,
                    )
                )

        return tuple(items)
