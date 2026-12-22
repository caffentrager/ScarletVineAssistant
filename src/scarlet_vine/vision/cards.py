"""Separated OpenCV rank and suit card recognizer backed by Hideout card templates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scarlet_vine.rules import Card, Rank, Suit

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ASSETS_DIR = _REPO_ROOT / "assets" / "hideout"

_NORM_W = 148
_NORM_H = 226
_RANK_SLUGS: tuple[tuple[str, Rank], ...] = (
    ("a", Rank.ACE),
    ("k", Rank.KING),
    ("q", Rank.QUEEN),
    ("j", Rank.JACK),
    ("10", Rank.TEN),
    ("9", Rank.NINE),
    ("8", Rank.EIGHT),
    ("7", Rank.SEVEN),
    ("6", Rank.SIX),
    ("5", Rank.FIVE),
    ("4", Rank.FOUR),
    ("3", Rank.THREE),
    ("2", Rank.TWO),
)
_SUIT_SLUGS: tuple[tuple[str, Suit], ...] = (
    ("rose", Suit.ROSE),
    ("feather", Suit.FEATHER),
    ("snowflake", Suit.SNOWFLAKE),
    ("moon", Suit.MOON),
)


@dataclass(frozen=True)
class DetectedCard:
    slot_index: int
    card: Card
    rank_confidence: float
    suit_confidence: float
    selected: bool
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1) in source image pixels


@dataclass(frozen=True)
class HandRecognitionResult:
    cards: tuple[DetectedCard, ...]
    hand_bbox: tuple[int, int, int, int] | None

    @property
    def min_rank_confidence(self) -> float:
        return min((c.rank_confidence for c in self.cards), default=0.0)

    @property
    def min_suit_confidence(self) -> float:
        return min((c.suit_confidence for c in self.cards), default=0.0)


def _load_webp_bgr(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (240, 240, 240, 255))
    rgb = np.array(Image.alpha_composite(bg, im).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class CardRecognizer:
    """Detects hand card slots and recognizes rank and suit separately using OpenCV."""

    def __init__(self, assets_dir: str | Path | None = None) -> None:
        self.assets_dir = Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR
        self._rank_templates: dict[Rank, np.ndarray] = {}
        self._pip_templates: dict[Suit, np.ndarray] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if not self.assets_dir.exists():
            raise FileNotFoundError(
                f"Hideout card assets directory not found: {self.assets_dir}. "
                "Run `python scripts/sync_hideout_data.py --download-assets`."
            )

        loaded_cards: dict[tuple[Suit, Rank], np.ndarray] = {}
        for suit_slug, suit in _SUIT_SLUGS:
            for rank_slug, rank in _RANK_SLUGS:
                fp = self.assets_dir / f"card-{suit_slug}-{rank_slug}.webp"
                if not fp.exists():
                    raise FileNotFoundError(f"Missing card template: {fp}")
                bgr = _load_webp_bgr(fp)
                loaded_cards[(suit, rank)] = cv2.resize(
                    bgr, (_NORM_W, _NORM_H), interpolation=cv2.INTER_AREA
                )

        # Separated rank templates: averaged top-left rank glyph across all 4 suits.
        for _, rank in _RANK_SLUGS:
            patches = [
                cv2.cvtColor(loaded_cards[(suit, rank)][4:46, 4:44], cv2.COLOR_BGR2GRAY).astype(
                    np.float32
                )
                for _, suit in _SUIT_SLUGS
            ]
            self._rank_templates[rank] = np.mean(patches, axis=0).astype(np.uint8)

        # Separated suit templates: averaged top-left mini-pip across all 13 ranks.
        for _, suit in _SUIT_SLUGS:
            pips = [
                loaded_cards[(suit, rank)][44:72, 6:38].astype(np.float32)
                for _, rank in _RANK_SLUGS
            ]
            self._pip_templates[suit] = np.mean(pips, axis=0).astype(np.uint8)

        self._loaded = True

    def _classify_rank(self, norm_card: np.ndarray) -> tuple[Rank, float]:
        search_gray = cv2.cvtColor(norm_card[0:56, 0:54], cv2.COLOR_BGR2GRAY)
        best_rank = Rank.ACE
        best_score = -1.0
        for rank, tpl in self._rank_templates.items():
            res = cv2.matchTemplate(search_gray, tpl, cv2.TM_CCOEFF_NORMED)
            score = float(res.max())
            if score > best_score:
                best_score = score
                best_rank = rank
        return best_rank, best_score

    def _classify_suit(self, norm_card: np.ndarray) -> tuple[Suit, float]:
        # 1. Top-left mini-pip template match (works even when cards overlap horizontally).
        search_pip = norm_card[38:82, 0:46]
        pip_scores: dict[Suit, float] = {}
        for suit, ptpl in self._pip_templates.items():
            res = cv2.matchTemplate(search_pip, ptpl, cv2.TM_CCOEFF_NORMED)
            pip_scores[suit] = float(res.max())

        # 2. Saturated HSV hue voting inside the card's center emblem area.
        mid_hsv = cv2.cvtColor(norm_card[48:180, 24:124], cv2.COLOR_BGR2HSV)
        sat_mask = (mid_hsv[:, :, 1] > 55) & (mid_hsv[:, :, 2] > 40)
        hues = mid_hsv[:, :, 0][sat_mask]
        hsv_scores: dict[Suit, float] = {s: 0.0 for _, s in _SUIT_SLUGS}
        if len(hues) > 0:
            hsv_scores[Suit.MOON] = float(((hues >= 14) & (hues <= 36)).mean())
            hsv_scores[Suit.FEATHER] = float(((hues >= 68) & (hues <= 98)).mean())
            hsv_scores[Suit.SNOWFLAKE] = float(((hues >= 99) & (hues <= 135)).mean())
            hsv_scores[Suit.ROSE] = float(((hues <= 13) | (hues >= 158)).mean())

        best_suit = Suit.ROSE
        best_score = -1.0
        for _, suit in _SUIT_SLUGS:
            combined = 0.45 * pip_scores[suit] + 0.55 * hsv_scores[suit]
            if combined > best_score:
                best_score = combined
                best_suit = suit
        return best_suit, best_score

    def recognize_card_crop(self, card_bgr: np.ndarray) -> tuple[Card, float, float]:
        """Recognize rank and suit separately from a single card BGR crop."""
        self._ensure_loaded()
        norm = cv2.resize(card_bgr, (_NORM_W, _NORM_H), interpolation=cv2.INTER_AREA)
        rank, r_conf = self._classify_rank(norm)
        suit, s_conf = self._classify_suit(norm)
        return Card(rank=rank, suit=suit), round(r_conf, 4), round(s_conf, 4)

    def recognize_hand(
        self,
        image_bgr: np.ndarray,
        *,
        expected_count: int | None = None,
    ) -> HandRecognitionResult:
        """Detect card slots in the bottom hand band and recognize every card."""
        self._ensure_loaded()
        h, w = image_bgr.shape[:2]

        # Strictly below the '카드 내기(N)' button (bottom at ~0.665*H) and above '8/8' label (~0.912*H).
        by0 = int(round(0.674 * h))
        by1 = int(round(0.912 * h))
        bx0 = int(round(0.200 * w))
        bx1 = int(round(0.800 * w))
        band = image_bgr[by0:by1, bx0:bx1]
        if band.size == 0:
            return HandRecognitionResult(cards=(), hand_bbox=None)

        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        white_mask = ((hsv[:, :, 2] > 180) & (hsv[:, :, 1] < 48)).astype(np.uint8)
        col_sum = white_mask.sum(axis=0)
        xs = np.where(col_sum > int(0.08 * h))[0]
        if len(xs) < int(0.03 * w):
            return HandRecognitionResult(cards=(), hand_bbox=None)

        x_left = bx0 + int(xs[0])
        x_right = bx0 + int(xs[-1]) + 1
        span_w = x_right - x_left

        # Nominal single-card width at 16:9 is ~0.0576 * W (147.5px at 2560w).
        est_card_w = 0.0576 * w
        if expected_count is not None and 1 <= expected_count <= 10:
            n_cards = expected_count
        else:
            n_cards = max(1, min(10, int(round(span_w / est_card_w))))

        # Exact overlap-aware pitch: x_left + (n_cards - 1) * pitch + card_w == x_right.
        # Works identically for non-overlapping hands (<=8) and overlapping hands (9..10).
        if n_cards == 1:
            pitch = float(span_w)
            card_crop_w = span_w
        else:
            card_crop_w = int(round(est_card_w))
            pitch = (span_w - est_card_w) / (n_cards - 1)
            if pitch > est_card_w * 1.05:
                # Non-overlapping spaced cards: divide span evenly.
                pitch = span_w / n_cards
                card_crop_w = int(round(pitch))

        nominal_card_h = int(round(0.1569 * h))

        raw_slots: list[tuple[int, Card, float, float, tuple[int, int, int, int]]] = []
        y_tops: list[int] = []
        for idx in range(n_cards):
            cx0 = int(round(x_left + idx * pitch))
            # Unstretched full-card width for template matching (top-left rank & pip stay exact scale).
            crop_x1 = min(w, cx0 + card_crop_w)
            # Exposed clickable width (avoids clicking an overlapping neighbor card to the right).
            exposed_x1 = (
                min(crop_x1, int(round(x_left + (idx + 1) * pitch)))
                if idx < n_cards - 1
                else crop_x1
            )
            exposed_x1 = max(cx0 + 16, exposed_x1)

            # Find this slot's own top and bottom white-card boundaries strictly within its exposed slice.
            exposed_w = exposed_x1 - cx0
            pad_x = max(2, int(round(0.06 * exposed_w)))
            sx0 = max(0, cx0 - bx0 + pad_x)
            sx1 = min(white_mask.shape[1], max(sx0 + 1, exposed_x1 - bx0 - pad_x))
            row_frac = white_mask[:, sx0:sx1].mean(axis=1)
            # Card borders stay >=0.30 even across wide red/blue suit emblems; background is <=0.05.
            bright_rows = np.where(row_frac > 0.22)[0]
            if len(bright_rows) < int(0.08 * h):
                continue

            # Bridge interior emblem dips while separating disconnected stray highlights.
            max_gap = max(6, int(round(0.025 * h)))
            splits = np.where(np.diff(bright_rows) > max_gap)[0] + 1
            runs = np.split(bright_rows, splits)
            longest = max(runs, key=len)
            cy0 = by0 + int(longest[0])
            cy1 = min(h, max(by0 + int(longest[-1]) + 1, cy0 + nominal_card_h))
            # Selected cards pop slightly larger (~18.4% H); unselected cards are ~15.7% H.
            cy1 = min(cy1, cy0 + int(round(0.188 * h)))

            crop = image_bgr[cy0:cy1, cx0:crop_x1]
            if crop.size == 0:
                continue

            card, r_conf, s_conf = self.recognize_card_crop(crop)
            y_tops.append(cy0)
            raw_slots.append((idx, card, r_conf, s_conf, (cx0, cy0, exposed_x1, cy1)))

        if not raw_slots:
            return HandRecognitionResult(cards=(), hand_bbox=None)

        # Unselected cards sit at ~0.7458*H; selected cards pop upward by ~0.0625*H (~90px at 1440p).
        baseline_y = max(y_tops)
        # If every single card is selected (unlikely when >5 cards, possible when <=5),
        # fall back to expected unselected baseline ~0.7458*H.
        expected_unselected_y = int(round(0.7458 * h))
        if abs(baseline_y - expected_unselected_y) > int(0.030 * h):
            baseline_y = expected_unselected_y
        sel_threshold = int(round(0.025 * h))

        detected = tuple(
            DetectedCard(
                slot_index=slot_idx,
                card=card,
                rank_confidence=r_conf,
                suit_confidence=s_conf,
                selected=(baseline_y - bbox[1]) > sel_threshold,
                bbox=bbox,
            )
            for slot_idx, card, r_conf, s_conf, bbox in raw_slots
        )
        hand_bbox = (
            min(c.bbox[0] for c in detected),
            min(c.bbox[1] for c in detected),
            max(c.bbox[2] for c in detected),
            max(c.bbox[3] for c in detected),
        )
        return HandRecognitionResult(cards=detected, hand_bbox=hand_bbox)
