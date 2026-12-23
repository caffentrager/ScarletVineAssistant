"""Resolution-independent OpenCV screen-state classifier for Scarlet Vine Match."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np


class ScreenState(str, Enum):
    HAND = "hand"
    SEAL_TARGET = "seal_target"
    SHOP = "shop"
    SETTLEMENT = "settlement"
    FINALE_CHOICE = "finale_choice"
    TRANSITION = "transition"
    RUN_END = "run_end"
    LOBBY = "lobby"
    STAGE_SELECT = "stage_select"
    TUTORIAL_POPUP = "tutorial_popup"
    ANIMATING = "animating"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ScreenClassification:
    state: ScreenState
    confidence: float
    indicators: dict[str, float]


def _slice_norm(img: np.ndarray, rx0: float, ry0: float, rx1: float, ry1: float) -> np.ndarray:
    h, w = img.shape[:2]
    x0, x1 = max(0, int(round(rx0 * w))), min(w, int(round(rx1 * w)))
    y0, y1 = max(0, int(round(ry0 * h))), min(h, int(round(ry1 * h)))
    return img[y0:y1, x0:x1]


def classify_screen(image_bgr: np.ndarray) -> ScreenClassification:
    """Classify a Silver Palace client-area frame into HAND, SHOP, SETTLEMENT, TRANSITION, or UNKNOWN."""
    if image_bgr.size == 0:
        return ScreenClassification(ScreenState.UNKNOWN, 0.0, {})

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    # 1. Top-left Insider Info (비밀 단서) red-book icon: present in HAND and SHOP.
    book_hsv = _slice_norm(hsv, 0.155, 0.036, 0.195, 0.072)
    book_red = float(
        (
            ((book_hsv[:, :, 0] <= 12) | (book_hsv[:, :, 0] >= 165))
            & (book_hsv[:, :, 1] > 80)
            & (book_hsv[:, :, 2] > 60)
        ).mean()
    )

    # 2. Top-center Rumor (blue left) x Integrity (red right) bar: unique to HAND.
    rumor_bgr = _slice_norm(image_bgr, 0.398, 0.118, 0.483, 0.152)
    integ_bgr = _slice_norm(image_bgr, 0.517, 0.118, 0.602, 0.152)
    rumor_blue_excess = float(
        (rumor_bgr[:, :, 0].astype(np.float32) - rumor_bgr[:, :, 2].astype(np.float32)).mean()
    )
    integ_red_excess = float(
        (integ_bgr[:, :, 2].astype(np.float32) - integ_bgr[:, :, 0].astype(np.float32)).mean()
    )

    # 3. Shop bottom controls: warm beige '다음 턴' button (right) + dark '교체' button (left).
    next_btn_hsv = _slice_norm(hsv, 0.560, 0.878, 0.695, 0.912)
    reroll_btn_hsv = _slice_norm(hsv, 0.320, 0.878, 0.440, 0.912)
    shop_next_beige = float(
        (
            (next_btn_hsv[:, :, 0] >= 14)
            & (next_btn_hsv[:, :, 0] <= 34)
            & (next_btn_hsv[:, :, 1] >= 16)
            & (next_btn_hsv[:, :, 1] <= 75)
            & (next_btn_hsv[:, :, 2] >= 175)
        ).mean()
    )
    shop_reroll_dark = float((reroll_btn_hsv[:, :, 2] < 60).mean())
    right_btn_dark = float((next_btn_hsv[:, :, 2] < 60).mean())

    # 4. Mid-screen full-width banner (left flank vs dark strip above): TRANSITION vs SETTLEMENT.
    banner_hsv = _slice_norm(hsv, 0.020, 0.410, 0.300, 0.600)
    above_hsv = _slice_norm(hsv, 0.020, 0.280, 0.300, 0.350)
    banner_purple = float(
        (
            (banner_hsv[:, :, 0] >= 140)
            & (banner_hsv[:, :, 0] <= 176)
            & (banner_hsv[:, :, 1] > 45)
            & (banner_hsv[:, :, 2] > 30)
        ).mean()
    )
    banner_gold = float(
        (
            (banner_hsv[:, :, 0] >= 16)
            & (banner_hsv[:, :, 0] <= 34)
            & (banner_hsv[:, :, 1] > 60)
            & (banner_hsv[:, :, 2] > 50)
        ).mean()
    )
    banner_v_delta = float(banner_hsv[:, :, 2].mean() - above_hsv[:, :, 2].mean())

    # 5. Run-end summary screen (경쟁 실패 / 경쟁 완료): dark burgundy summary boxes + top emblem title + bottom prompt.
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    end_title_bright = float((_slice_norm(gray, 0.440, 0.160, 0.560, 0.210) > 150).mean())
    end_prompt_bright = float((_slice_norm(gray, 0.435, 0.910, 0.565, 0.948) > 140).mean())
    end_box_bgr = _slice_norm(image_bgr, 0.280, 0.460, 0.720, 0.770)
    end_box_mean = float(end_box_bgr.mean())
    end_box_r_minus_b = float(
        (end_box_bgr[:, :, 2].astype(np.float32) - end_box_bgr[:, :, 0].astype(np.float32)).mean()
    )

    # 6. Lobby / Stage Select / Tutorial Popup indicators.
    emblem_hsv = _slice_norm(hsv, 0.025, 0.038, 0.052, 0.080)
    top_gold_emblem = float(
        (
            (emblem_hsv[:, :, 0] >= 16)
            & (emblem_hsv[:, :, 0] <= 34)
            & (emblem_hsv[:, :, 1] >= 55)
            & (emblem_hsv[:, :, 2] >= 130)
        ).mean()
    )
    lob_btn_hsv = _slice_norm(hsv, 0.790, 0.855, 0.950, 0.900)
    lobby_btn_bright = float(((lob_btn_hsv[:, :, 2] > 180) & (lob_btn_hsv[:, :, 1] < 45)).mean())

    side_hsv = _slice_norm(hsv, 0.750, 0.120, 0.980, 0.750)
    stage_side_dark = float((side_hsv[:, :, 2] < 45).mean())
    start_btn_hsv = _slice_norm(hsv, 0.780, 0.895, 0.960, 0.936)
    stage_start_beige = float(
        (
            (start_btn_hsv[:, :, 0] >= 14)
            & (start_btn_hsv[:, :, 0] <= 36)
            & (start_btn_hsv[:, :, 1] >= 18)
            & (start_btn_hsv[:, :, 1] <= 90)
            & (start_btn_hsv[:, :, 2] >= 170)
        ).mean()
    )

    tut_btn_hsv = _slice_norm(hsv, 0.430, 0.916, 0.570, 0.952)
    tut_btn_beige = float(
        (
            (tut_btn_hsv[:, :, 0] >= 14)
            & (tut_btn_hsv[:, :, 0] <= 36)
            & (tut_btn_hsv[:, :, 1] >= 22)
            & (tut_btn_hsv[:, :, 1] <= 95)
            & (tut_btn_hsv[:, :, 2] >= 170)
        ).mean()
    )
    tut_top_hsv = _slice_norm(hsv, 0.300, 0.184, 0.700, 0.195)
    tut_gold_line = float(
        (
            (tut_top_hsv[:, :, 0] >= 15)
            & (tut_top_hsv[:, :, 0] <= 35)
            & (tut_top_hsv[:, :, 1] >= 40)
            & (tut_top_hsv[:, :, 2] >= 140)
        ).mean()
    )

    # 7. Wax Seal card-targeting modal (SEAL_TARGET): enlarged seal on right, cards shifted up, '취소'/'확인' at bottom.
    modal_seal_hsv = _slice_norm(hsv, 0.802, 0.278, 0.867, 0.454)
    modal_seal_red = float(
        (
            ((modal_seal_hsv[:, :, 0] <= 12) | (modal_seal_hsv[:, :, 0] >= 166))
            & (modal_seal_hsv[:, :, 1] > 75)
            & (modal_seal_hsv[:, :, 2] > 65)
        ).mean()
    )
    modal_cards_hsv = _slice_norm(hsv, 0.260, 0.700, 0.740, 0.860)
    modal_cards_white = float(
        ((modal_cards_hsv[:, :, 2] > 180) & (modal_cards_hsv[:, :, 1] < 48)).mean()
    )
    modal_cancel_v = _slice_norm(hsv, 0.300, 0.895, 0.445, 0.932)[:, :, 2]
    modal_cancel_dark = float((modal_cancel_v < 55).mean())

    indicators = {
        "book_red": round(book_red, 4),
        "rumor_blue_excess": round(rumor_blue_excess, 2),
        "integ_red_excess": round(integ_red_excess, 2),
        "shop_next_beige": round(shop_next_beige, 4),
        "shop_reroll_dark": round(shop_reroll_dark, 4),
        "right_btn_dark": round(right_btn_dark, 4),
        "banner_purple": round(banner_purple, 4),
        "banner_gold": round(banner_gold, 4),
        "banner_v_delta": round(banner_v_delta, 2),
        "end_title_bright": round(end_title_bright, 4),
        "end_prompt_bright": round(end_prompt_bright, 4),
        "end_box_mean": round(end_box_mean, 2),
        "end_box_r_minus_b": round(end_box_r_minus_b, 2),
        "top_gold_emblem": round(top_gold_emblem, 4),
        "lobby_btn_bright": round(lobby_btn_bright, 4),
        "stage_side_dark": round(stage_side_dark, 4),
        "stage_start_beige": round(stage_start_beige, 4),
        "tut_btn_beige": round(tut_btn_beige, 4),
        "tut_gold_line": round(tut_gold_line, 4),
        "modal_seal_red": round(modal_seal_red, 4),
        "modal_cards_white": round(modal_cards_white, 4),
        "modal_cancel_dark": round(modal_cancel_dark, 4),
    }

    # Check Tutorial Popup first (can overlay any screen on first encounter).
    if tut_btn_beige >= 0.65 and tut_gold_line >= 0.15:
        return ScreenClassification(ScreenState.TUTORIAL_POPUP, 0.96, indicators)

    # Decision hierarchy based on verified UI anchors:
    if book_red >= 0.08:
        if rumor_blue_excess >= 12.0 and integ_red_excess >= 25.0:
            conf = min(1.0, 0.5 + min(book_red / 0.16, 1.0) * 0.2 + min(rumor_blue_excess / 30.0, 1.0) * 0.3)
            return ScreenClassification(ScreenState.HAND, round(conf, 3), indicators)
        if shop_next_beige >= 0.30 and shop_reroll_dark >= 0.50:
            conf = min(1.0, 0.5 + min(shop_next_beige / 0.55, 1.0) * 0.3 + min(shop_reroll_dark / 0.80, 1.0) * 0.2)
            return ScreenClassification(ScreenState.SHOP, round(conf, 3), indicators)
        # Inside match UI (top-left Insider Info bar visible) without steady HAND/SHOP controls -> animation/transition.
        return ScreenClassification(ScreenState.ANIMATING, 0.7, indicators)

    # Not showing top-left Insider Info bar: check Seal Target modal, Finale/Settlement, Transition, Lobby/Stage, RunEnd.
    if (
        book_red < 0.05
        and modal_seal_red >= 0.18
        and modal_cards_white >= 0.18
        and modal_cancel_dark >= 0.50
    ):
        return ScreenClassification(ScreenState.SEAL_TARGET, 0.96, indicators)

    if banner_gold >= 0.45 and banner_v_delta >= 20.0:
        conf = min(1.0, 0.5 + min(banner_gold / 0.80, 1.0) * 0.5)
        if shop_reroll_dark >= 0.70 and right_btn_dark >= 0.70:
            return ScreenClassification(ScreenState.FINALE_CHOICE, round(conf, 3), indicators)
        return ScreenClassification(ScreenState.SETTLEMENT, round(conf, 3), indicators)

    if banner_purple >= 0.40 and banner_v_delta >= 15.0:
        conf = min(1.0, 0.5 + min(banner_purple / 0.70, 1.0) * 0.5)
        return ScreenClassification(ScreenState.TRANSITION, round(conf, 3), indicators)

    if top_gold_emblem >= 0.20 and stage_side_dark >= 0.80 and stage_start_beige >= 0.60:
        return ScreenClassification(ScreenState.STAGE_SELECT, 0.96, indicators)

    if top_gold_emblem >= 0.20 and lobby_btn_bright >= 0.60:
        return ScreenClassification(ScreenState.LOBBY, 0.96, indicators)

    if (
        end_title_bright >= 0.055
        and end_prompt_bright >= 0.035
        and end_box_mean <= 42.0
        and end_box_r_minus_b >= 3.0
    ):
        return ScreenClassification(ScreenState.RUN_END, 0.92, indicators)

    return ScreenClassification(ScreenState.UNKNOWN, 0.9, indicators)
