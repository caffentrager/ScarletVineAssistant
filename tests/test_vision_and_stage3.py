"""Tests for Stage 1 OpenCV vision, frame stability, multi-resolution accuracy, and Stage 3 advisors."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from scarlet_vine.advisor import (
    analyze_shop_purchase,
    interest_for_balance,
    recommend_discards,
)
from scarlet_vine.overlay import OverlayController
from scarlet_vine.rules import Card, standard_deck
from scarlet_vine.vision import (
    CardRecognizer,
    DetectedCard,
    FrameObservation,
    FrameStabilityFilter,
    HandRecognitionResult,
    HudReading,
    ScreenClassification,
    ScreenState,
    VisionEngine,
    evaluate_recognition_accuracy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets" / "hideout"
CAPTURES_DIR = REPO_ROOT / "captures"


def _compose_synthetic_hand_frame(
    deck_keys: list[str],
    selected_flags: list[bool],
    *,
    width: int = 2560,
    height: int = 1440,
) -> np.ndarray:
    """Render a synthetic hand screen from Hideout card PNG/WebP assets (no raw UID screenshots)."""
    canvas = np.full((height, width, 3), (30, 28, 26), dtype=np.uint8)
    n = len(deck_keys)
    card_w = int(round(0.0576 * width))
    card_h = int(round(0.1569 * height))
    total_w = n * card_w
    x_left = (width - total_w) // 2
    base_y = int(round(0.7458 * height))
    sel_shift = int(round(0.0625 * height))

    for idx, (key, is_sel) in enumerate(zip(deck_keys, selected_flags)):
        suit_s, rank_s = key.split("-")
        fp = ASSETS_DIR / f"card-{suit_s.lower()}-{rank_s.lower()}.webp"
        im = Image.open(fp).convert("RGBA")
        bg = Image.new("RGBA", im.size, (240, 240, 240, 255))
        bgr = cv2.cvtColor(np.array(Image.alpha_composite(bg, im).convert("RGB")), cv2.COLOR_RGB2BGR)
        resized = cv2.resize(bgr, (card_w, card_h), interpolation=cv2.INTER_AREA)

        x0 = x_left + idx * card_w
        y0 = base_y - (sel_shift if is_sel else 0)
        canvas[y0 : y0 + card_h, x0 : x0 + card_w] = resized
    return canvas


@pytest.mark.skipif(not ASSETS_DIR.exists(), reason="Hideout assets not downloaded locally")
def test_synthetic_multi_resolution_card_and_hand_accuracy() -> None:
    hands = [
        (
            ["Moon-A", "Rose-K", "Rose-J", "Snowflake-J", "Feather-10", "Rose-9", "Snowflake-5", "Rose-2"],
            [False] * 8,
        ),
        (
            ["Rose-Q", "Feather-8", "Moon-7", "Snowflake-6", "Rose-4", "Feather-3", "Moon-2", "Snowflake-A"],
            [True, True, False, False, True, False, False, False],
        ),
    ]
    samples = [
        (_compose_synthetic_hand_frame(keys, sel), keys, sel)
        for keys, sel in hands
    ]
    metrics = evaluate_recognition_accuracy(
        samples,
        resolutions=((2560, 1440), (1920, 1080), (1280, 720)),
        recognizer=CardRecognizer(assets_dir=ASSETS_DIR),
    )
    for m in metrics:
        assert m.card_accuracy == 1.0, f"Failed at {m.resolution}: {m}"
        assert m.exact_hand_match_rate == 1.0, f"Failed hand match at {m.resolution}: {m}"
        assert m.selection_accuracy == 1.0, f"Failed selection at {m.resolution}: {m}"


def test_frame_stability_holds_until_consecutive_frames_match() -> None:
    filt = FrameStabilityFilter(required_consecutive=2)
    hand_a = HandRecognitionResult(
        cards=(
            DetectedCard(0, Card.from_deck_key("Rose-A"), 0.95, 0.92, False, (0, 0, 100, 150)),
        ),
        hand_bbox=(0, 0, 100, 150),
    )
    hand_b = HandRecognitionResult(
        cards=(
            DetectedCard(0, Card.from_deck_key("Moon-K"), 0.95, 0.92, False, (0, 0, 100, 150)),
        ),
        hand_bbox=(0, 0, 100, 150),
    )
    screen = ScreenClassification(ScreenState.HAND, 1.0, {})
    hud = HudReading(my_score=0, opponent_score=150, plays_left=4, discards_left=4, money=15)

    s1 = filt.update(FrameObservation(screen, hand_a, hud))
    assert s1.stable is False
    assert s1.consecutive_count == 1

    # Different frame resets streak -> still held.
    s2 = filt.update(FrameObservation(screen, hand_b, hud))
    assert s2.stable is False
    assert s2.consecutive_count == 1

    # Second consecutive identical frame -> stable!
    s3 = filt.update(FrameObservation(screen, hand_b, hud))
    assert s3.stable is True
    assert s3.consecutive_count == 2


def test_discard_simulator_exact_and_fixed_seed_reproducibility() -> None:
    # Small remaining deck triggers exact non-replacement enumeration.
    hand = [Card.from_deck_key(k) for k in ("Rose-K", "Rose-J", "Rose-9", "Rose-2", "Moon-4")]
    small_deck = [
        Card.from_deck_key("Rose-A"),
        Card.from_deck_key("Rose-Q"),
        Card.from_deck_key("Feather-7"),
        Card.from_deck_key("Snowflake-3"),
    ]
    recs = recommend_discards(hand, small_deck, target_score=150, exact_limit=500, top_k=2)
    assert recs[0].method == "exact"
    assert recs[0].discard_indices == (4,)  # Discard Moon-4 to chase Rose Flush (2/4 = 50% exact)
    assert recs[0].clear_probability == pytest.approx(0.5)

    # Full 44-card deck triggers fixed-seed Monte Carlo and must be deterministic.
    hand8 = [
        Card.from_deck_key(k)
        for k in ("Moon-A", "Rose-K", "Rose-J", "Snowflake-J", "Feather-10", "Rose-9", "Snowflake-5", "Rose-2")
    ]
    hand8_set = {c.deck_key for c in hand8}
    deck44 = [c for c in standard_deck() if c.deck_key not in hand8_set]
    r1 = recommend_discards(hand8, deck44, target_score=150, seed=77, screen_samples=120, refine_samples=400, top_k=2)
    r2 = recommend_discards(hand8, deck44, target_score=150, seed=77, screen_samples=120, refine_samples=400, top_k=2)
    assert r1 == r2
    assert r1[0].method == "monte_carlo"
    assert r1[0].clear_probability > 0.70

    # Performance guard: active scoring Confidants must still complete in well under 1.5s!
    import time
    from scarlet_vine.rules import ActiveConfidant

    t0 = time.perf_counter()
    r_conf = recommend_discards(
        hand8,
        deck44,
        target_score=300,
        confidants=(ActiveConfidant(9), ActiveConfidant(19), ActiveConfidant(49)),
        seed=77,
        screen_samples=160,
        refine_samples=600,
        top_k=1,
    )
    elapsed = time.perf_counter() - t0
    assert len(r_conf) == 1
    assert elapsed < 1.5, f"recommend_discards with Confidants took too long: {elapsed:.2f}s"


def test_shop_interest_and_purchase_analysis() -> None:
    assert interest_for_balance(0) == 0
    assert interest_for_balance(4) == 0
    assert interest_for_balance(15) == 3  # Verified from live settlement capture
    assert interest_for_balance(23) == 4
    assert interest_for_balance(25) == 5
    assert interest_for_balance(40) == 5

    # Buying a 5-cost Confidant from balance 23 drops balance to 18 -> interest drops 4 -> 3 (-1).
    info = analyze_shop_purchase(
        "Gemini Crown (Fear)",
        price=5,
        balance=23,
        slots_used=0,
        slots_max=5,
        remaining_turns=9,
    )
    assert info.affordable is True
    assert info.has_free_slot is True
    assert info.balance_after == 18
    assert info.interest_before == 4
    assert info.interest_after == 3
    assert info.interest_loss_next_turn == 1
    assert info.effective_cost_next_turn == 6


def test_overlay_controller_decisions() -> None:
    ctrl = OverlayController()
    filt = FrameStabilityFilter(required_consecutive=2)
    hand_cards = [
        DetectedCard(i, Card.from_deck_key(k), 0.96, 0.92, False, (i * 100, 1000, (i + 1) * 100, 1200))
        for i, k in enumerate(("Moon-A", "Rose-K", "Rose-J", "Snowflake-J", "Feather-10", "Rose-9", "Snowflake-5", "Rose-2"))
    ]
    obs = FrameObservation(
        screen=ScreenClassification(ScreenState.HAND, 1.0, {}),
        hand=HandRecognitionResult(cards=tuple(hand_cards), hand_bbox=(0, 1000, 800, 1200)),
        hud=HudReading(
            money=15,
            turn_current=1,
            turn_total=10,
            my_score=0,
            opponent_score=150,
            discards_left=4,
            plays_left=4,
        ),
    )

    # First frame must HOLD.
    vm1 = ctrl.build_view_model(filt.update(obs))
    assert vm1.action == "HOLD"

    # Second identical frame releases recommendation (DISCARD for 1-shot clear!).
    vm2 = ctrl.build_view_model(filt.update(obs))
    assert vm2.stable is True
    assert vm2.action == "DISCARD"
    assert len(vm2.highlight_indices) >= 1


def test_overlay_controller_shop_recommendations() -> None:
    from scarlet_vine.vision import ShopSlotItem

    class _StubShopRec:
        def recognize_shop(self, _bgr):
            return (
                ShopSlotItem(0, "confidant", 19, "Family Ties", None, 6, 0.92, False, (0.448, 0.440)),
                ShopSlotItem(1, "lager", None, "Golden Lager", "Flush", 3, 0.91, False, (0.731, 0.440)),
                ShopSlotItem(2, "seal", 5, "Seal #5", None, 4, 0.88, False, (0.448, 0.643)),
                ShopSlotItem(3, "empty", None, "", None, None, 0.0, True, (0.731, 0.643)),
            )

    ctrl = OverlayController(shop_recognizer=_StubShopRec())
    filt = FrameStabilityFilter(required_consecutive=1)
    obs = FrameObservation(
        screen=ScreenClassification(ScreenState.SHOP, 1.0, {}),
        hand=None,
        hud=HudReading(money=25, deck_remaining=52),
    )
    dummy_bgr = np.zeros((300, 400, 3), dtype=np.uint8)
    vm = ctrl.build_view_model(filt.update(obs), bgr=dummy_bgr)
    assert vm.action == "SHOP_BUY"
    assert vm.recommended_shop_slot == 0
    assert "Family Ties" in vm.headline
    assert len(vm.shop_items) == 4


@pytest.mark.skipif(
    not (CAPTURES_DIR / "hand_r1.png").exists() or not (CAPTURES_DIR / "shop_r1.png").exists(),
    reason="Local real game captures not present",
)
def test_local_real_captures_end_to_end() -> None:
    engine = VisionEngine(assets_dir=ASSETS_DIR)
    expected_states = [
        ("live_check.png", ScreenState.UNKNOWN),
        ("latest.png", ScreenState.TRANSITION),
        ("hand_r1.png", ScreenState.HAND),
        ("hand_selected.png", ScreenState.HAND),
        ("screen_next_1.png", ScreenState.HAND),
        ("screen_next_2.png", ScreenState.SETTLEMENT),
        ("shop_r1.png", ScreenState.SHOP),
    ]
    for fname, exp in expected_states:
        fp = CAPTURES_DIR / fname
        if not fp.exists():
            continue
        obs = engine.analyze_frame(cv2.imread(str(fp)))
        assert obs.screen.state is exp, f"{fname}: got {obs.screen}"

    obs_sel = engine.analyze_frame(cv2.imread(str(CAPTURES_DIR / "hand_selected.png")))
    assert obs_sel.hud is not None
    assert obs_sel.hud.money == 15
    assert obs_sel.hud.my_score == 0
    assert obs_sel.hud.opponent_score == 150
    assert obs_sel.hud.plays_left == 4
    assert obs_sel.hud.discards_left == 4
    assert obs_sel.hud.preview_rumor == 30
    assert obs_sel.hud.preview_integrity == 2

    obs_shop = engine.analyze_frame(cv2.imread(str(CAPTURES_DIR / "shop_r1.png")))
    assert obs_shop.hud is not None
    assert obs_shop.hud.money == 23
    assert obs_shop.hud.deck_remaining == 52

    if (CAPTURES_DIR / "debug_slot4_abort.png").exists():
        obs_s4 = engine.analyze_frame(cv2.imread(str(CAPTURES_DIR / "debug_slot4_abort.png")))
        assert obs_s4.screen.state is ScreenState.HAND
        assert obs_s4.hand is not None
        assert [c.card.deck_key for c in obs_s4.hand.cards] == [
            "Rose-A",
            "Feather-A",
            "Feather-9",
            "Rose-5",
            "Feather-5",
            "Snowflake-4",
            "Feather-4",
            "Rose-2",
        ]
        assert [c.selected for c in obs_s4.hand.cards] == [
            True,
            True,
            False,
            True,
            False,
            False,
            False,
            False,
        ]

    if (CAPTURES_DIR / "debug_stuck.png").exists():
        obs_9 = engine.analyze_frame(cv2.imread(str(CAPTURES_DIR / "debug_stuck.png")))
        assert obs_9.screen.state is ScreenState.HAND
        assert obs_9.hand is not None
        assert [c.card.deck_key for c in obs_9.hand.cards] == [
            "Rose-Q",
            "Snowflake-J",
            "Rose-8",
            "Snowflake-5",
            "Moon-4",
            "Feather-4",
            "Moon-3",
            "Rose-2",
            "Snowflake-2",
        ]
        assert obs_9.hand.min_rank_confidence >= 0.90
        assert obs_9.hand.min_suit_confidence >= 0.85

        # Synthetic 9-card overlap + neighbor-bleed test: pop slot 0 and slot 3 up & widen by 15%
        # to simulate selected cards overhanging slots 1 and 4; slots 1 and 4 MUST stay selected=False!
        sim = cv2.imread(str(CAPTURES_DIR / "debug_stuck.png")).copy()
        h, w = sim.shape[:2]
        for pop_idx in (0, 3):
            x0, y0, x1, y1 = obs_9.hand.cards[pop_idx].bbox
            card_crop = sim[y0:y1, x0 : min(w, x0 + int(round(0.0576 * w)))].copy()
            # Pop up by 90px and expand 14% wider to the right over the unselected neighbor!
            new_w = int(round(card_crop.shape[1] * 1.14))
            new_h = int(round(card_crop.shape[0] * 1.14))
            popped = cv2.resize(card_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
            py0 = max(0, y0 - int(round(0.0625 * h)))
            sim[py0 : py0 + new_h, x0 : min(w, x0 + new_w)] = popped[:, : min(new_w, w - x0)]
        obs_sim = engine.analyze_frame(sim)
        assert obs_sim.hand is not None
        assert [c.selected for c in obs_sim.hand.cards] == [
            True,
            False,
            False,
            True,
            False,
            False,
            False,
            False,
            False,
        ]
