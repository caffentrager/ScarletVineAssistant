"""Tests for ShopRecognizer, shop purchase policy, and full-loop AutoMatchRunner."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from scarlet_vine.advisor import choose_next_shop_purchase
from scarlet_vine.automation import AutoMatchRunner, RunnerConfig
from scarlet_vine.capture.windows import WindowInfo
from scarlet_vine.input import InputAbortError, SafeGameInput
from scarlet_vine.rules import Card
from scarlet_vine.storage import MatchLogger
from scarlet_vine.vision import (
    DetectedCard,
    FrameObservation,
    HandRecognitionResult,
    HudReading,
    ScreenClassification,
    ScreenState,
    ShopRecognizer,
    ShopSlotItem,
    VisionEngine,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets" / "hideout"
CAPTURES_DIR = REPO_ROOT / "captures"


def _dummy_window() -> WindowInfo:
    return WindowInfo(
        hwnd=0x3000,
        title="SilverPalace  ",
        class_name="UnrealWindow",
        pid=1234,
        client_left=0,
        client_top=0,
        client_width=2560,
        client_height=1440,
        window_left=0,
        window_top=0,
        window_width=2560,
        window_height=1440,
        is_minimized=False,
    )


def test_choose_next_shop_purchase_respects_interest_and_slots() -> None:
    items = (
        ShopSlotItem(0, "confidant", 19, "Family Ties", None, 8, 0.90, False, (0.45, 0.44)),
        ShopSlotItem(1, "confidant", 25, "Commoner's Chronicle", None, 7, 0.80, False, (0.73, 0.44)),
        ShopSlotItem(2, "lager", None, "Unity Lager", "Flush", 3, 0.80, False, (0.45, 0.64)),
        ShopSlotItem(3, "seal", 18, "Seal #18", None, 3, 0.60, False, (0.73, 0.64)),
    )

    # Family Ties (#19, x7 Flush) should win when slots are open and affordable.
    pick = choose_next_shop_purchase(items, balance=23, owned_confidant_ids=set(), remaining_turns=9)
    assert pick is not None
    assert pick.item_id == 19

    # When Confidant slots are full (5 owned), falls back to Unity Lager (doesn't consume Confidant slot).
    pick_full = choose_next_shop_purchase(
        items,
        balance=23,
        owned_confidant_ids={1, 2, 3, 4, 5},
        confidant_slots_max=5,
        remaining_turns=9,
    )
    assert pick_full is not None
    assert pick_full.category == "lager"
    assert pick_full.hand_name == "Flush"

    from scarlet_vine.advisor import should_reroll_shop

    # Conditional/unnamed Confidants (#25 Commoner's Chronicle, #60 unnamed) are NOT auto-bought into empty slots.
    junk_items = (
        ShopSlotItem(0, "confidant", 25, "Commoner's Chronicle", None, 5, 0.85, False, (0.45, 0.44)),
        ShopSlotItem(1, "confidant", 60, "Confidant #60", None, 3, 0.85, False, (0.73, 0.44)),
    )
    assert choose_next_shop_purchase(junk_items, balance=30, owned_confidant_ids=set(), remaining_turns=8) is None

    # Synergy boost: owning Flow Crown (#8, Straight) makes Five Moons Lager (Straight) beat Unity Lager (Flush)!
    lagers = (
        ShopSlotItem(0, "lager", None, "Unity Lager", "Flush", 3, 0.8, False, (0.45, 0.64)),
        ShopSlotItem(1, "lager", None, "Five Moons Lager", "Straight", 3, 0.8, False, (0.73, 0.64)),
    )
    syn_pick = choose_next_shop_purchase(lagers, balance=30, owned_confidant_ids={8}, remaining_turns=6)
    assert syn_pick is not None and syn_pick.hand_name == "Straight"

    # Realistic reroll threshold: balance 29 -> cost 4 leaves 25 (zero interest lost) -> reroll!
    want, cost = should_reroll_shop(balance=29, rerolls_done=0, owned_confidants_count=2, remaining_turns=5)
    assert want is True and cost == 4
    want2, _ = should_reroll_shop(balance=28, rerolls_done=0, owned_confidants_count=2, remaining_turns=5)
    assert want2 is False

    # RUN_END & FINALE_CHOICE capture tests if present locally.
    from scarlet_vine.vision import classify_screen

    if (CAPTURES_DIR / "debug_latest.png").exists():
        assert classify_screen(cv2.imread(str(CAPTURES_DIR / "debug_latest.png"))).state is ScreenState.RUN_END
    if (CAPTURES_DIR / "clear_10_10.png").exists():
        assert classify_screen(cv2.imread(str(CAPTURES_DIR / "clear_10_10.png"))).state is ScreenState.RUN_END
    if (CAPTURES_DIR / "new_end_screen.png").exists():
        assert classify_screen(cv2.imread(str(CAPTURES_DIR / "new_end_screen.png"))).state is ScreenState.FINALE_CHOICE


def test_austerity_stack_tracking_and_discard_preservation(tmp_path: Path) -> None:
    from scarlet_vine.rules import ActiveConfidant

    win = _dummy_window()
    runner = AutoMatchRunner(
        win,
        config=RunnerConfig(allow_input=False),
        logger=MatchLogger(db_path=tmp_path / "aust.db"),
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    runner.state.owned_confidants = [ActiveConfidant(23, stack_count=2.0)]
    runner._increment_confidant_stack(23, 1.0)
    assert runner.state.owned_confidants[0].stack_count == 3.0

    # Verify synthetic wide `20/20` turn pair reads without clipping leading '2'.
    from PIL import Image, ImageDraw, ImageFont
    from scarlet_vine.vision import HudDigitRecognizer

    canvas = Image.new("RGB", (240, 48), (20, 18, 22))
    font = ImageFont.truetype(r"C:\Windows\Fonts\georgia.ttf", 26)
    ImageDraw.Draw(canvas).text((36, 10), "20/20", fill=(235, 235, 235), font=font)
    bgr = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
    assert HudDigitRecognizer()._read_turn_pair(bgr) == (20, 20)


def test_auto_runner_full_cycle_play_and_sqlite_logging(tmp_path: Path) -> None:
    win = _dummy_window()
    logger = MatchLogger(db_path=tmp_path / "runner.db")
    clicks: list[tuple[int, int]] = []

    # Build a 5-card Flush hand that clears target 150 in 1 play (score = (50+11+10+9+6+2)*6 = 528).
    cards_raw = ["Rose-A", "Rose-K", "Rose-9", "Rose-6", "Rose-2"]
    selected_state = [False] * 5
    phase = {"stage": "transition", "score": 0}

    def make_obs() -> FrameObservation:
        st = phase["stage"]
        if st == "transition":
            return FrameObservation(ScreenClassification(ScreenState.TRANSITION, 1.0, {}), None, None)
        if st == "hand":
            dets = tuple(
                DetectedCard(
                    i,
                    Card.from_deck_key(k),
                    0.96,
                    0.92,
                    selected_state[i],
                    (700 + i * 150, 984 if selected_state[i] else 1074, 845 + i * 150, 1250),
                )
                for i, k in enumerate(cards_raw)
            )
            return FrameObservation(
                ScreenClassification(ScreenState.HAND, 1.0, {}),
                HandRecognitionResult(cards=dets, hand_bbox=(700, 984, 1450, 1300)),
                HudReading(
                    money=15,
                    turn_current=1,
                    turn_total=10,
                    my_score=phase["score"],
                    opponent_score=150,
                    discards_left=4,
                    plays_left=4,
                    hand_count=5,
                    hand_limit=8,
                    deck_remaining=47,
                    deck_total=52,
                ),
            )
        return FrameObservation(ScreenClassification(ScreenState.SETTLEMENT, 1.0, {}), None, None)

    def fake_click(sx: int, sy: int) -> int:
        clicks.append((sx, sy))
        if phase["stage"] == "transition":
            phase["stage"] = "hand"
        elif phase["stage"] == "hand":
            # Card clicks toggle selection; Play button click resolves score to 528 -> settlement
            if sy >= 950:
                slot = max(0, min(4, (sx - 700) // 150))
                selected_state[slot] = not selected_state[slot]
            else:
                phase["score"] = 528
                phase["stage"] = "settlement"
        return 3

    engine = VisionEngine(required_consecutive=1)
    # Monkey-patch analyze_frame to return synthetic observations without real image decoding.
    engine.analyze_frame = lambda _img: make_obs()  # type: ignore[method-assign]

    safe_input = SafeGameInput(
        win,
        engine,
        allow_input=True,
        capture_fn=lambda _w: make_obs(),
        click_fn=fake_click,
        foreground_hwnd_fn=lambda: win.hwnd,
        window_at_point_fn=lambda _x, _y: win.hwnd,
        sleep_fn=lambda _: None,
    )

    runner = AutoMatchRunner(
        win,
        config=RunnerConfig(allow_input=True, max_steps=10),
        engine=engine,
        logger=logger,
        game_input=safe_input,
        capture_bgr_fn=lambda _w: np.zeros((10, 10, 3), dtype=np.uint8),
        esc_pressed_fn=lambda: False,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )

    r1 = runner.step_once()
    assert r1.action == "CONTINUE"
    assert phase["stage"] == "hand"

    r2 = runner.step_once()
    assert r2.action == "PLAY"
    assert phase["stage"] == "settlement"
    # Clicked 5 cards + 1 play button (+ 1 transition click earlier = 7 total)
    assert len(clicks) == 7

    preds = logger.recent_predictions()
    assert len(preds) == 1
    assert preds[0].hand_name == "Flush"
    assert preds[0].predicted_score == 528


def test_auto_runner_halts_immediately_on_esc(tmp_path: Path) -> None:
    win = _dummy_window()
    runner = AutoMatchRunner(
        win,
        config=RunnerConfig(allow_input=True),
        logger=MatchLogger(db_path=tmp_path / "esc.db"),
        capture_bgr_fn=lambda _w: np.zeros((10, 10, 3), dtype=np.uint8),
        esc_pressed_fn=lambda: True,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    with pytest.raises(InputAbortError, match="ESC"):
        runner.step_once()


@pytest.mark.skipif(
    not (CAPTURES_DIR / "shop_r1.png").exists() or not ASSETS_DIR.exists(),
    reason="Local shop_r1.png capture or Hideout assets not present",
)
def test_shop_recognizer_on_live_shop_capture() -> None:
    rec = ShopRecognizer(assets_dir=ASSETS_DIR)
    items = rec.recognize_shop(cv2.imread(str(CAPTURES_DIR / "shop_r1.png")))
    assert len(items) == 4
    assert [it.price for it in items] == [5, 7, 3, 3]
    assert [it.category for it in items] == ["confidant", "confidant", "lager", "seal"]
    assert items[0].item_id == 10 and items[0].name == "Gemini Crown"
    assert items[1].item_id == 25 and items[1].name == "Commoner's Chronicle"
    assert items[2].name == "Unity Lager" and items[2].hand_name == "Flush"
    assert items[3].item_id == 18


@pytest.mark.skipif(
    not (CAPTURES_DIR / "debug_91.png").exists() or not ASSETS_DIR.exists(),
    reason="Local debug_91.png capture or Hideout assets not present",
)
def test_owned_confidant_recognizer_and_turn5_discard_choice() -> None:
    from scarlet_vine.vision import OwnedConfidantRecognizer

    rec = OwnedConfidantRecognizer(assets_dir=ASSETS_DIR)
    owned_r1 = rec.recognize_owned(cv2.imread(str(CAPTURES_DIR / "hand_r1.png")))
    assert owned_r1 == ()

    owned_t3 = rec.recognize_owned(cv2.imread(str(CAPTURES_DIR / "turn3_with_confidant.png")))
    assert [c.confidant_id for c in owned_t3] == [49]

    img_t5 = cv2.imread(str(CAPTURES_DIR / "debug_91.png"))
    owned_t5 = rec.recognize_owned(img_t5)
    assert [c.confidant_id for c in owned_t5] == [49, 8]

    # Dry-run on Turn 5 (my=117, opp=1500, discards=5, Flow Crown #8): MUST choose DISCARD, not 21-pt High Card!
    win = _dummy_window()
    runner = AutoMatchRunner(
        win,
        config=RunnerConfig(allow_input=False),
        capture_bgr_fn=lambda _w: img_t5,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    runner.engine.stability.required_consecutive = 1
    rep = runner.step_once()
    assert rep.action == "DRY_DISCARD", f"Expected DISCARD on Turn 5 with 5 discards left, got: {rep}"
    assert [c.confidant_id for c in runner.state.owned_confidants] == [49, 8]


def test_tactical_play_as_discard_preserves_straight_core_with_radiatio(tmp_path: Path) -> None:
    """When 0 discards remain with Straight and Narrow (#30) + Radiatio (#15), dump junk cards instead of burning K-J-9-8."""
    from scarlet_vine.rules import ActiveConfidant

    # Hand has K-Q-J-9 (1 card from Straight) + low pair 5-5 + junk 3, 2; target=12,000, discards=0, plays=3.
    hand_keys = ["Rose-K", "Moon-Q", "Feather-J", "Snowflake-9", "Moon-5", "Feather-5", "Rose-3", "Snowflake-2"]
    dets = tuple(
        DetectedCard(i, Card.from_deck_key(k), 0.96, 0.95, False, (600 + i * 150, 1074, 745 + i * 150, 1250))
        for i, k in enumerate(hand_keys)
    )
    obs = FrameObservation(
        ScreenClassification(ScreenState.HAND, 1.0, {}),
        HandRecognitionResult(cards=dets, hand_bbox=(600, 1074, 1800, 1250)),
        HudReading(
            money=20,
            turn_current=11,
            turn_total=12,
            my_score=3415,
            opponent_score=12000,
            discards_left=0,
            plays_left=3,
            hand_count=8,
            hand_limit=8,
            deck_remaining=32,
            deck_total=52,
        ),
    )

    engine = VisionEngine(required_consecutive=1)
    engine.analyze_frame = lambda _img: obs  # type: ignore[method-assign]
    runner = AutoMatchRunner(
        _dummy_window(),
        config=RunnerConfig(allow_input=False),
        engine=engine,
        logger=MatchLogger(db_path=tmp_path / "draw_play.db"),
        capture_bgr_fn=lambda _w: np.zeros((10, 10, 3), dtype=np.uint8),
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    # Equip Turn 11 Straight deck: Straight and Narrow (#30 x8), Elite Privilege (#32), Encore (#34), Radiatio (#15).
    runner.state.owned_confidants = [
        ActiveConfidant(6),
        ActiveConfidant(30),
        ActiveConfidant(32),
        ActiveConfidant(34),
        ActiveConfidant(15),
    ]
    runner.state.hand_levels["Straight"] = 4

    rep = runner.step_once()
    assert rep.action == "DRY_PLAY"
    assert "TACTICAL DRAW PLAY" in rep.detail, f"Expected TACTICAL DRAW PLAY, got: {rep.detail}"
    # Must dump low junk slots (5, 6, 7, 8) and PRESERVE Straight draw core K-Q-J-9 (slots 1, 2, 3, 4)!
    assert "[5, 6, 7, 8]" in rep.detail, f"Expected dumping junk slots [5, 6, 7, 8], got: {rep.detail}"

    # Counter-case: when plays_left == 2 and current hand already scores solidly (>=25% of remaining target),
    # MUST play the solid hand instead of gambling a 21-pt High Card dump!
    solid_keys = ["Rose-K", "Moon-K", "Feather-9", "Snowflake-9", "Moon-A", "Feather-Q", "Rose-7", "Snowflake-4"]
    solid_dets = tuple(
        DetectedCard(i, Card.from_deck_key(k), 0.96, 0.95, False, (600 + i * 150, 1074, 745 + i * 150, 1250))
        for i, k in enumerate(solid_keys)
    )
    solid_obs = FrameObservation(
        ScreenClassification(ScreenState.HAND, 1.0, {}),
        HandRecognitionResult(cards=solid_dets, hand_bbox=(600, 1074, 1800, 1250)),
        HudReading(
            money=20,
            turn_current=10,
            turn_total=12,
            my_score=4135,
            opponent_score=8000,
            discards_left=0,
            plays_left=2,
            hand_count=8,
            hand_limit=8,
            deck_remaining=32,
            deck_total=52,
        ),
    )
    engine2 = VisionEngine(required_consecutive=1)
    engine2.analyze_frame = lambda _img: solid_obs  # type: ignore[method-assign]
    runner2 = AutoMatchRunner(
        _dummy_window(),
        config=RunnerConfig(allow_input=False),
        engine=engine2,
        logger=MatchLogger(db_path=tmp_path / "no_dump.db"),
        capture_bgr_fn=lambda _w: np.zeros((10, 10, 3), dtype=np.uint8),
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    runner2.state.owned_confidants = [ActiveConfidant(7), ActiveConfidant(12), ActiveConfidant(32), ActiveConfidant(34)]
    runner2.state.hand_levels["Two Pair"] = 5
    rep2 = runner2.step_once()
    assert rep2.action == "DRY_PLAY"
    assert "TACTICAL DRAW PLAY" not in rep2.detail, f"Should play solid Two Pair on plays_left==2, got: {rep2.detail}"
