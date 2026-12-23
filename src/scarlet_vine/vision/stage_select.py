"""OpenCV stage slot detector for the Scarlet Vine Match Stage Select (`I..VIII`) screen."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class StageSlotInfo:
    stage_number: int  # 1..8 (I..VIII)
    cleared: bool
    selected: bool
    locked: bool
    click_norm: tuple[float, float]


def inspect_stage_select(image_bgr: np.ndarray, *, max_stages: int = 8) -> tuple[StageSlotInfo, ...]:
    """Inspect left-column stage buttons `I..VIII` on `STAGE_SELECT`."""
    if image_bgr.size == 0:
        return ()
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    slots: list[StageSlotInfo] = []
    for idx in range(max_stages):
        ry0 = 0.126 + idx * 0.102
        ry1 = ry0 + 0.084
        y0, y1 = int(round(ry0 * h)), int(round(ry1 * h))
        iy0, iy1 = int(round((ry0 + 0.015) * h)), int(round((ry1 - 0.015) * h))

        slot = hsv[y0:y1, int(round(0.033 * w)) : int(round(0.132 * w))]
        icon = hsv[iy0:iy1, int(round(0.040 * w)) : int(round(0.068 * w))]
        num = hsv[iy0:iy1, int(round(0.068 * w)) : int(round(0.105 * w))]
        if slot.size == 0 or icon.size == 0 or num.size == 0:
            continue

        green_chk = float(
            (
                (icon[:, :, 0] >= 35)
                & (icon[:, :, 0] <= 75)
                & (icon[:, :, 1] >= 75)
                & (icon[:, :, 2] >= 90)
            ).mean()
        )
        gold_glow = float(
            (
                (slot[:, :, 0] >= 16)
                & (slot[:, :, 0] <= 34)
                & (slot[:, :, 1] >= 50)
                & (slot[:, :, 2] >= 150)
            ).mean()
        )
        num_bright = float((num[:, :, 2] > 180).mean())

        cleared = green_chk >= 0.05
        selected = gold_glow >= 0.035
        locked = (not cleared) and (not selected) and (num_bright < 0.015)

        slots.append(
            StageSlotInfo(
                stage_number=idx + 1,
                cleared=cleared,
                selected=selected,
                locked=locked,
                click_norm=(0.082, round((ry0 + ry1) / 2.0, 4)),
            )
        )
    return tuple(slots)


def pick_next_stage(
    slots: Sequence[StageSlotInfo],
    *,
    repeat_cleared: bool = False,
) -> StageSlotInfo | None:
    """Return the first unlocked uncleared stage (e.g., V -> VI -> VII -> VIII).

    If every unlocked stage is already cleared:
    - returns `None` when `repeat_cleared=False` (safe halt),
    - returns the highest unlocked stage when `repeat_cleared=True`.
    """
    for slot in slots:
        if (not slot.locked) and (not slot.cleared):
            return slot
    if repeat_cleared:
        unlocked = [s for s in slots if not s.locked]
        return unlocked[-1] if unlocked else None
    return None
