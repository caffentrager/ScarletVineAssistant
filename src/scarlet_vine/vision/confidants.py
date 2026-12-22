"""OpenCV recognizer for owned Confidant slots on the left HAND panel (`정보원 N/5`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scarlet_vine.data import ScarletGambitDataset, load_dataset

from .cards import DEFAULT_ASSETS_DIR

_PANEL_X0 = 0.144
_PANEL_X1 = 0.210
_SLOT_Y0_START = 0.145
_SLOT_HEIGHT = 0.058
_SLOT_Y_STEP = 0.060
_MAX_SLOTS = 6  # 5 default + Fervour expansion


@dataclass(frozen=True)
class DetectedOwnedConfidant:
    slot_index: int
    confidant_id: int
    name: str
    confidence: float


def _load_conf_bgr(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGBA")
    arr = np.array(im)
    alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
    rgb = arr[:, :, :3].astype(np.float32)
    comp = (rgb * alpha + np.array([25.0, 20.0, 26.0], dtype=np.float32) * (1.0 - alpha)).astype(
        np.uint8
    )
    return cv2.cvtColor(comp, cv2.COLOR_RGB2BGR)


class OwnedConfidantRecognizer:
    """Detects and identifies owned Confidants in the left-side `정보원` stack."""

    def __init__(
        self,
        *,
        assets_dir: str | Path | None = None,
        dataset: ScarletGambitDataset | None = None,
    ) -> None:
        self.assets_dir = Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR
        self.dataset = dataset or load_dataset()
        self._templates: list[tuple[int, str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        for c in self.dataset.confidants:
            if not c.img:
                continue
            fp = self.assets_dir / Path(c.img).name
            if fp.exists() and fp.is_file():
                base = _load_conf_bgr(fp)
                rots = (
                    base,
                    cv2.rotate(base, cv2.ROTATE_90_COUNTERCLOCKWISE),
                    cv2.rotate(base, cv2.ROTATE_90_CLOCKWISE),
                )
                self._templates.append((c.id, c.name or f"Confidant #{c.id}", rots))
        self._loaded = True

    def recognize_owned(
        self,
        image_bgr: np.ndarray,
        *,
        min_confidence: float = 0.48,
    ) -> tuple[DetectedOwnedConfidant, ...]:
        self._ensure_loaded()
        if not self._templates or image_bgr.size == 0:
            return ()

        h, w = image_bgr.shape[:2]
        x0 = max(0, int(round(_PANEL_X0 * w)))
        x1 = min(w, int(round(_PANEL_X1 * w)))
        out: list[DetectedOwnedConfidant] = []

        for idx in range(_MAX_SLOTS):
            ry0 = _SLOT_Y0_START + idx * _SLOT_Y_STEP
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
            for cid, cname, rots in self._templates:
                score = -1.0
                for tpl in rots:
                    for frac in (0.58, 0.70, 0.82):
                        th = max(14, int(round(ch * frac)))
                        tw = th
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

            if best_score >= min_confidence:
                out.append(
                    DetectedOwnedConfidant(
                        slot_index=idx,
                        confidant_id=best_id,
                        name=best_name,
                        confidence=round(best_score, 3),
                    )
                )

        return tuple(out)
