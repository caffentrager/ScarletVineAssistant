"""Tests for Wax Seal recognition/targeting/usage and 5/5 Confidant selling/replacement."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from scarlet_vine.advisor import (
    choose_next_shop_purchase,
    confidant_retain_score,
    plan_confidant_replacement,
    plan_hand_seal_use,
    plan_shop_seal_use,
)
from scarlet_vine.automation import AutoMatchRunner, RunnerConfig
from scarlet_vine.capture.windows import WindowInfo
from scarlet_vine.input import SafeGameInput
from scarlet_vine.rules import ActiveConfidant, Card
from scarlet_vine.storage import MatchLogger
from scarlet_vine.vision import (
    DetectedCard,
    DetectedOwnedConfidant,
    DetectedOwnedSeal,
    FrameObservation,
    HandRecognitionResult,
    HudReading,
    OwnedConfidantRecognizer,
    OwnedSealRecognizer,
    ScreenClassification,
    ScreenState,
    ShopSlotItem,
    VisionEngine,
    is_confidant_sell_button_open,
    is_seal_use_button_enabled,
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


def _seal(slot: int, sid: int, name: str) -> DetectedOwnedSeal:
    return DetectedOwnedSeal(
        slot_index=slot,
        seal_id=sid,
        name=name,
        confidence=0.80,
        click_norm=(0.818, 0.249),
        sell_button_norm=(0.818, 0.320),
        use_button_norm=(0.818, 0.374),
    )


def test_wax_seal_purchase_and_targeting_advisors() -> None:
    # 1. Data Leak (#4): bought when balance_after >= 6, skipped when too low, used immediately on SHOP.
    leak_shop = (ShopSlotItem(0, "seal", 4, "Data Leak", None, 4, 0.85, False, (0.45, 0.44)),)
    pick_hi = choose_next_shop_purchase(leak_shop, balance=14, owned_confidant_ids=set(), owned_seals_count=0)
    assert pick_hi is not None and pick_hi.category == "seal" and pick_hi.item_id == 4
    # Cannot buy when 2/2 seal slots are already full.
    assert choose_next_shop_purchase(leak_shop, balance=14, owned_confidant_ids=set(), owned_seals_count=2) is None
    # Skipped when balance=8 (8 - 4 = 4 < 6).
    assert choose_next_shop_purchase(leak_shop, balance=8, owned_confidant_ids=set(), owned_seals_count=0) is None

    shop_use = plan_shop_seal_use((_seal(0, 4, "Data Leak"),), balance=12)
    assert shop_use is not None and shop_use.use_in_shop is True and shop_use.target_card_indices == ()

    # 2. Spout Wings (#6 Feather converter): converts 3 highest non-Feather cards when >=2 Feather already in hand.
    hand = [
        Card.from_deck_key(k)
        for k in ("Snowflake-Q", "Feather-10", "Moon-9", "Feather-9", "Rose-7", "Snowflake-6", "Snowflake-4", "Feather-2")
    ]
    p_wings = plan_hand_seal_use((_seal(0, 6, "Spout Wings"),), hand)
    assert p_wings is not None
    assert p_wings.target_card_indices == (0, 2, 4)  # Snowflake-Q, Moon-9, Rose-7!

    # 3. Empowerment (#1: +4 Mult x2): targets 2 highest-value cards.
    p_emp = plan_hand_seal_use((_seal(0, 1, "Empowerment"),), hand)
    assert p_emp is not None and len(p_emp.target_card_indices) == 2 and 0 in p_emp.target_card_indices

    # 4. Disappearance (#10: Lurk x1.5 while held): targets a low-rank singleton card (not Q/10).
    p_lurk = plan_hand_seal_use((_seal(0, 10, "Disappearance"),), hand)
    assert p_lurk is not None and len(p_lurk.target_card_indices) == 1
    assert hand[p_lurk.target_card_indices[0]].rank.value <= 4

    # 5. Destroy (#18 붕괴): destroys up to 2 low off-suit singletons.
    p_dest = plan_hand_seal_use((_seal(0, 18, "Seal #18"),), hand)
    assert p_dest is not None and len(p_dest.target_card_indices) >= 1
    assert all(hand[i].rank.value <= 6 for i in p_dest.target_card_indices)

    # 6. Transformation (#9 Chaos): skipped without Radiatio/Commoner's, used with Commoner's Chronicle (#25).
    assert plan_hand_seal_use((_seal(0, 9, "Transformation"),), hand, owned_confidant_ids=set()) is None
    p_chaos = plan_hand_seal_use((_seal(0, 9, "Transformation"),), hand, owned_confidant_ids={25})
    assert p_chaos is not None and len(p_chaos.target_card_indices) == 1

    # 7. Offering (#11 Sacrifice): inside modal (in_modal=True), MUST return target even without HUD target/score!
    p_off_modal = plan_hand_seal_use((_seal(0, 11, "Offering"),), hand, in_modal=True)
    assert p_off_modal is not None and len(p_off_modal.target_card_indices) == 1

    # 8. Best-play targeting: if we're about to play Rose Straight Flush (slots 3..7), Empowerment (#1) buffs THOSE cards
    #    (not unplayed A/K), while Disappearance (#10 Lurk held) buffs an unplayed card!
    sf_hand = [
        Card.from_deck_key(k)
        for k in ("Moon-A", "Feather-K", "Snowflake-Q", "Rose-9", "Rose-8", "Rose-7", "Rose-6", "Rose-5")
    ]
    p_sf_emp = plan_hand_seal_use((_seal(0, 1, "Empowerment"),), sf_hand, best_play_indices=(3, 4, 5, 6, 7))
    assert p_sf_emp is not None and all(i in (3, 4, 5, 6, 7) for i in p_sf_emp.target_card_indices)
    p_sf_lurk = plan_hand_seal_use((_seal(0, 10, "Disappearance"),), sf_hand, best_play_indices=(3, 4, 5, 6, 7))
    assert p_sf_lurk is not None and p_sf_lurk.target_card_indices[0] not in (3, 4, 5, 6, 7)


def test_seal_cancel_blacklists_slot_preventing_open_cancel_loop(tmp_path: Path) -> None:
    """If SEAL_TARGET ever cancels (e.g. unrecognizable seal & no pending plan), it blacklists the slot and never loops."""
    win = _dummy_window()
    hand_keys = ["Rose-A", "Rose-K", "Rose-Q", "Rose-J", "Rose-10", "Moon-5", "Moon-4", "Moon-2"]
    state = {"screen": ScreenState.HAND, "popup": False}

    def make_bgr() -> np.ndarray:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        if state["popup"]:
            cx, cy = int(0.818 * 640), int(0.374 * 360)
            img[cy - 10 : cy + 10, cx - 24 : cx + 24] = (65, 130, 165)
        return img

    class _WeirdSealRec:
        def recognize_owned(self, _bgr, *, screen=ScreenState.HAND, min_confidence=0.42):
            return (_seal(0, 11, "Offering"),)

        def recognize_active_modal_seal(self, _bgr, *, min_confidence=0.42):
            return None  # Simulate unrecognized modal icon!

    class _EmptyConfRec:
        def recognize_owned(self, _bgr, *, screen=ScreenState.HAND, min_confidence=0.50):
            return ()

    def make_obs() -> FrameObservation:
        dets = tuple(
            DetectedCard(i, Card.from_deck_key(k), 0.96, 0.95, False, (600 + i * 150, 1010, 745 + i * 150, 1200))
            for i, k in enumerate(hand_keys)
        )
        return FrameObservation(
            ScreenClassification(state["screen"], 1.0, {}),
            HandRecognitionResult(cards=dets, hand_bbox=(600, 1010, 1800, 1200)),
            HudReading(money=10, turn_current=3, turn_total=12, my_score=0, opponent_score=9000, discards_left=4, plays_left=4),
        )

    def fake_click(sx: int, sy: int) -> int:
        nx, ny = sx / 2560.0, sy / 1440.0
        if state["screen"] is ScreenState.HAND:
            if abs(nx - 0.818) < 0.03 and abs(ny - 0.249) < 0.04:
                state["popup"] = True
            elif abs(nx - 0.818) < 0.03 and abs(ny - 0.374) < 0.03:
                state["popup"] = False
                state["screen"] = ScreenState.SEAL_TARGET
        elif state["screen"] is ScreenState.SEAL_TARGET:
            if abs(nx - 0.372) < 0.05 and abs(ny - 0.913) < 0.03:
                state["screen"] = ScreenState.HAND
        return 3

    engine = VisionEngine(required_consecutive=1)
    engine.analyze_frame = lambda _img: make_obs()  # type: ignore[method-assign]
    safe_in = SafeGameInput(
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
        config=RunnerConfig(allow_input=True),
        engine=engine,
        owned_confidant_recognizer=_EmptyConfRec(),  # type: ignore[arg-type]
        owned_seal_recognizer=_WeirdSealRec(),  # type: ignore[arg-type]
        logger=MatchLogger(db_path=tmp_path / "antiloop.db"),
        game_input=safe_in,
        capture_bgr_fn=lambda _w: make_bgr(),
        esc_pressed_fn=lambda: False,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    # 1. Offering (#11) opens modal and stores pending_seal_plan.
    r1 = runner.step_once()
    assert r1.action == "SEAL_OPEN"
    # Even if modal icon is unrecognized, clearing pending_seal_plan forces SEAL_CANCEL -> MUST blacklist slot 0!
    runner.state.pending_seal_plan = None
    r2 = runner.step_once()
    assert r2.action == "SEAL_CANCEL"
    assert 0 in runner.state.failed_seal_slots_this_turn
    # Next step on HAND MUST NOT reopen slot 0 (proceeds cleanly to normal action)!
    runner.config = RunnerConfig(allow_input=False)
    r3 = runner.step_once()
    assert r3.action != "DRY_SEAL_USE"


def test_confidant_replacement_upgrades_weak_and_protects_scaled_carry() -> None:
    owned_5 = (
        DetectedOwnedConfidant(0, 25, "Commoner's Chronicle", 0.80, (0.17, 0.257), (0.245, 0.257)),
        DetectedOwnedConfidant(1, 23, "Austerity", 0.85, (0.17, 0.317), (0.245, 0.317)),
        DetectedOwnedConfidant(2, 9, "Family Crown", 0.85, (0.17, 0.377), (0.245, 0.377)),
        DetectedOwnedConfidant(3, 14, "Lineage Crown", 0.85, (0.17, 0.437), (0.245, 0.437)),
        DetectedOwnedConfidant(4, 18, "Clemency", 0.85, (0.17, 0.497), (0.245, 0.497)),
    )
    shop_items = (
        ShopSlotItem(0, "confidant", 19, "Family Ties", None, 8, 0.92, False, (0.45, 0.44)),
    )

    plan = plan_confidant_replacement(
        shop_items,
        owned_5,
        balance=20,
        stack_counts={23: 5.0},
        remaining_turns=6,
    )
    assert plan is not None
    assert plan.sell_slot_index == 0
    assert plan.sell_confidant_id == 25  # Sells weak filler Commoner's Chronicle, NOT scaled Austerity!
    assert plan.buy_choice.item_id == 19
    assert plan.upgrade_delta >= 15.0

    # Scaled Austerity (#23 with 5 stacks) has huge retain score and is protected even if all other slots are strong.
    austerity_ret = confidant_retain_score(23, other_owned_ids={19, 9, 14, 18}, stack_count=5.0)
    assert austerity_ret >= 140.0

    # If all 5 slots are already S-tier engines, do NOT churn for a mediocre Crown (#1 Frost Crown).
    elite_5 = (
        DetectedOwnedConfidant(0, 19, "Family Ties", 0.90),
        DetectedOwnedConfidant(1, 30, "Straight and Narrow", 0.90),
        DetectedOwnedConfidant(2, 34, "Encore", 0.90),
        DetectedOwnedConfidant(3, 23, "Austerity", 0.90),
        DetectedOwnedConfidant(4, 42, "Final Throes", 0.90),
    )
    weak_shop = (ShopSlotItem(0, "confidant", 1, "Frost Crown", None, 4, 0.90, False, (0.45, 0.44)),)
    assert plan_confidant_replacement(weak_shop, elite_5, balance=30) is None


def test_auto_runner_executes_confidant_sell_and_hand_seal_use(tmp_path: Path) -> None:
    win = _dummy_window()

    # Build a synthetic SHOP image where slot 0 sell button glows red ONLY after slot 0 is clicked!
    shop_state = {"sell_open": False, "sold": False, "money": 20}

    def make_shop_bgr() -> np.ndarray:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        if shop_state["sell_open"]:
            # Paint bright red pill at (cx=0.245, cy=0.257)
            cx, cy = int(0.245 * 640), int(0.257 * 360)
            img[cy - 12 : cy + 12, cx - 28 : cx + 28] = (40, 45, 195)  # BGR red (HSV V~195, S~200)
        return img

    class _StubShopRec:
        def recognize_shop(self, _bgr):
            return (ShopSlotItem(0, "confidant", 19, "Family Ties", None, 8, 0.92, False, (0.45, 0.44)),)

    class _StubOwnedConfRec:
        def recognize_owned(self, _bgr, *, screen=ScreenState.HAND, min_confidence=0.50):
            if shop_state["sold"]:
                return (
                    DetectedOwnedConfidant(0, 23, "Austerity", 0.90),
                    DetectedOwnedConfidant(1, 9, "Family Crown", 0.90),
                    DetectedOwnedConfidant(2, 14, "Lineage Crown", 0.90),
                    DetectedOwnedConfidant(3, 18, "Clemency", 0.90),
                )
            return (
                DetectedOwnedConfidant(0, 25, "Commoner's Chronicle", 0.90, (0.169, 0.257), (0.245, 0.257)),
                DetectedOwnedConfidant(1, 23, "Austerity", 0.90, (0.169, 0.317), (0.245, 0.317)),
                DetectedOwnedConfidant(2, 9, "Family Crown", 0.90, (0.169, 0.377), (0.245, 0.377)),
                DetectedOwnedConfidant(3, 14, "Lineage Crown", 0.90, (0.169, 0.437), (0.245, 0.437)),
                DetectedOwnedConfidant(4, 18, "Clemency", 0.90, (0.169, 0.497), (0.245, 0.497)),
            )

    class _EmptySealRec:
        def recognize_owned(self, _bgr, *, screen=ScreenState.HAND, min_confidence=0.42):
            return ()

    def shop_obs() -> FrameObservation:
        return FrameObservation(
            ScreenClassification(ScreenState.SHOP, 1.0, {}),
            None,
            HudReading(money=shop_state["money"], deck_remaining=52),
        )

    def fake_shop_click(sx: int, sy: int) -> int:
        nx = sx / 2560.0
        if abs(nx - 0.169) < 0.03:
            shop_state["sell_open"] = True
        elif abs(nx - 0.245) < 0.03 and shop_state["sell_open"]:
            shop_state["sell_open"] = False
            shop_state["sold"] = True
            shop_state["money"] += 2
        return 3

    engine = VisionEngine(required_consecutive=1)
    engine.analyze_frame = lambda _img: shop_obs()  # type: ignore[method-assign]
    safe_in = SafeGameInput(
        win,
        engine,
        allow_input=True,
        capture_fn=lambda _w: shop_obs(),
        click_fn=fake_shop_click,
        foreground_hwnd_fn=lambda: win.hwnd,
        window_at_point_fn=lambda _x, _y: win.hwnd,
        sleep_fn=lambda _: None,
    )
    runner = AutoMatchRunner(
        win,
        config=RunnerConfig(allow_input=True),
        engine=engine,
        shop_recognizer=_StubShopRec(),  # type: ignore[arg-type]
        owned_confidant_recognizer=_StubOwnedConfRec(),  # type: ignore[arg-type]
        owned_seal_recognizer=_EmptySealRec(),  # type: ignore[arg-type]
        logger=MatchLogger(db_path=tmp_path / "replace.db"),
        game_input=safe_in,
        capture_bgr_fn=lambda _w: make_shop_bgr(),
        esc_pressed_fn=lambda: False,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    rep = runner.step_once()
    assert rep.action == "CONFIDANT_SELL"
    assert shop_state["sold"] is True
    assert shop_state["money"] == 22
    assert 25 not in {c.confidant_id for c in runner.state.owned_confidants}

    # --- Now verify 2-step HAND -> SEAL_OPEN -> SEAL_TARGET -> select -> 확인 -> SEAL_CONFIRM ---
    hand_keys = ["Snowflake-Q", "Feather-10", "Moon-9", "Feather-9", "Rose-7", "Snowflake-6", "Snowflake-4", "Feather-2"]
    sel_flags = [False] * 8
    seal_state = {"screen": ScreenState.HAND, "popup_open": False, "used": False}

    def make_hand_bgr() -> np.ndarray:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        if seal_state["popup_open"]:
            # Paint warm gold pill at (cx=0.818, cy=0.374)
            cx, cy = int(0.818 * 640), int(0.374 * 360)
            img[cy - 10 : cy + 10, cx - 24 : cx + 24] = (65, 130, 165)  # BGR gold (H~20, S~155, V~165)
        return img

    class _StubSealRec:
        def recognize_owned(self, _bgr, *, screen=ScreenState.HAND, min_confidence=0.42):
            return () if seal_state["used"] else (_seal(0, 6, "Spout Wings"),)

        def recognize_active_modal_seal(self, _bgr, *, min_confidence=0.42):
            return _seal(0, 6, "Spout Wings")

    def hand_obs() -> FrameObservation:
        st = seal_state["screen"]
        dets = tuple(
            DetectedCard(
                i,
                Card.from_deck_key(k),
                0.96,
                0.95,
                sel_flags[i],
                (600 + i * 150, 920 if sel_flags[i] else 1010, 745 + i * 150, 1200),
            )
            for i, k in enumerate(hand_keys)
        )
        return FrameObservation(
            ScreenClassification(st, 1.0, {}),
            HandRecognitionResult(cards=dets, hand_bbox=(600, 920, 1800, 1200)),
            HudReading(money=7, turn_current=2, turn_total=12, my_score=0, opponent_score=225, discards_left=4, plays_left=4),
        )

    def fake_hand_click(sx: int, sy: int) -> int:
        nx, ny = sx / 2560.0, sy / 1440.0
        if seal_state["screen"] is ScreenState.HAND:
            if abs(nx - 0.818) < 0.03 and abs(ny - 0.249) < 0.04:
                seal_state["popup_open"] = True
            elif abs(nx - 0.818) < 0.03 and abs(ny - 0.374) < 0.03 and seal_state["popup_open"]:
                seal_state["popup_open"] = False
                seal_state["screen"] = ScreenState.SEAL_TARGET
        elif seal_state["screen"] is ScreenState.SEAL_TARGET:
            if abs(nx - 0.628) < 0.05 and abs(ny - 0.913) < 0.03:
                seal_state["used"] = True
                seal_state["screen"] = ScreenState.HAND
            elif sy >= 900:
                slot = max(0, min(7, (sx - 600) // 150))
                sel_flags[slot] = not sel_flags[slot]
        return 3

    engine2 = VisionEngine(required_consecutive=1)
    engine2.analyze_frame = lambda _img: hand_obs()  # type: ignore[method-assign]
    safe_in2 = SafeGameInput(
        win,
        engine2,
        allow_input=True,
        capture_fn=lambda _w: hand_obs(),
        click_fn=fake_hand_click,
        foreground_hwnd_fn=lambda: win.hwnd,
        window_at_point_fn=lambda _x, _y: win.hwnd,
        sleep_fn=lambda _: None,
    )
    runner2 = AutoMatchRunner(
        win,
        config=RunnerConfig(allow_input=True),
        engine=engine2,
        owned_confidant_recognizer=_EmptySealRec(),  # type: ignore[arg-type]
        owned_seal_recognizer=_StubSealRec(),  # type: ignore[arg-type]
        logger=MatchLogger(db_path=tmp_path / "seal.db"),
        game_input=safe_in2,
        capture_bgr_fn=lambda _w: make_hand_bgr(),
        esc_pressed_fn=lambda: False,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    rep_open = runner2.step_once()
    assert rep_open.action == "SEAL_OPEN"
    assert seal_state["screen"] is ScreenState.SEAL_TARGET

    rep_confirm = runner2.step_once()
    assert rep_confirm.action == "SEAL_CONFIRM"
    assert seal_state["used"] is True
    assert seal_state["screen"] is ScreenState.HAND
    assert sel_flags == [True, False, True, False, True, False, False, False]


@pytest.mark.skipif(
    not (CAPTURES_DIR / "seal_clicked_hand.png").exists()
    or not (CAPTURES_DIR / "conf2_clicked_shop.png").exists()
    or not ASSETS_DIR.exists(),
    reason="Local seal/confidant captures not present",
)
def test_real_captures_owned_seals_shop_confidants_and_buttons() -> None:
    seal_rec = OwnedSealRecognizer(assets_dir=ASSETS_DIR)
    conf_rec = OwnedConfidantRecognizer(assets_dir=ASSETS_DIR)

    # 1. Owned Seals: 0/2, 1/2, 2/2 on SHOP & 0/2, 2/2 on HAND.
    assert seal_rec.recognize_owned(cv2.imread(str(CAPTURES_DIR / "shop_r1.png")), screen=ScreenState.SHOP) == ()
    s1 = seal_rec.recognize_owned(cv2.imread(str(CAPTURES_DIR / "seal_owned_1.png")), screen=ScreenState.SHOP)
    assert [s.seal_id for s in s1] == [6]

    s2_shop = seal_rec.recognize_owned(cv2.imread(str(CAPTURES_DIR / "seal2_conf_shop.png")), screen=ScreenState.SHOP)
    assert [s.seal_id for s in s2_shop] == [6, 9]

    assert seal_rec.recognize_owned(cv2.imread(str(CAPTURES_DIR / "hand_r1.png")), screen=ScreenState.HAND) == ()
    img_hand = cv2.imread(str(CAPTURES_DIR / "seal_clicked_hand.png"))
    s2_hand = seal_rec.recognize_owned(img_hand, screen=ScreenState.HAND)
    assert [s.seal_id for s in s2_hand] == [6, 9]

    # 2. Enabled vs Disabled '사용하기' button check.
    img_shop_clicked = cv2.imread(str(CAPTURES_DIR / "seal_clicked_shop.png"))
    assert is_seal_use_button_enabled(img_shop_clicked, s1[0].use_button_norm) is False
    assert is_seal_use_button_enabled(img_hand, s2_hand[0].use_button_norm) is True

    # 3. Owned Confidants on SHOP & HAND + red '판매' popup detection.
    img_c1 = cv2.imread(str(CAPTURES_DIR / "conf_clicked_shop.png"))
    c1 = conf_rec.recognize_owned(img_c1, screen=ScreenState.SHOP)
    assert [c.confidant_id for c in c1] == [25]
    assert is_confidant_sell_button_open(img_c1, c1[0].sell_button_norm) is True
    assert is_confidant_sell_button_open(cv2.imread(str(CAPTURES_DIR / "seal2_conf_shop.png")), c1[0].sell_button_norm) is False

    img_c2 = cv2.imread(str(CAPTURES_DIR / "conf2_clicked_shop.png"))
    c2 = conf_rec.recognize_owned(img_c2, screen=ScreenState.SHOP)
    assert [c.confidant_id for c in c2] == [25, 60]
    assert is_confidant_sell_button_open(img_c2, c2[1].sell_button_norm) is True

    c_hand = conf_rec.recognize_owned(img_hand, screen=ScreenState.HAND)
    assert [c.confidant_id for c in c_hand] == [25, 60]

    # 4. Dry-run AutoMatchRunner on seal_clicked_hand.png picks DRY_SEAL_USE for Spout Wings (#6) on [1, 3, 5]!
    runner = AutoMatchRunner(
        _dummy_window(),
        config=RunnerConfig(allow_input=False),
        capture_bgr_fn=lambda _w: img_hand,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    runner.engine.stability.required_consecutive = 1
    rep = runner.step_once()
    assert rep.action == "DRY_SEAL_USE", f"Expected DRY_SEAL_USE, got {rep}"
    assert "Spout Wings" in rep.detail and "[1, 3, 5]" in rep.detail

    # 5. Live SEAL_TARGET modal capture (seal_use_modal.png): classifies SEAL_TARGET, reads all 8 cards + active seal #6!
    modal_fp = CAPTURES_DIR / "seal_use_modal.png"
    if modal_fp.exists():
        img_modal = cv2.imread(str(modal_fp))
        obs_modal = VisionEngine(assets_dir=ASSETS_DIR).analyze_frame(img_modal)
        assert obs_modal.screen.state is ScreenState.SEAL_TARGET
        assert obs_modal.hand is not None and len(obs_modal.hand.cards) == 8
        assert obs_modal.hand.min_rank_confidence >= 0.94
        active = seal_rec.recognize_active_modal_seal(img_modal)
        assert active is not None and active.seal_id == 6

        runner_m = AutoMatchRunner(
            _dummy_window(),
            config=RunnerConfig(allow_input=False),
            capture_bgr_fn=lambda _w: img_modal,
            sleep_fn=lambda _: None,
            log_fn=lambda _: None,
        )
        runner_m.engine.stability.required_consecutive = 1
        rep_m = runner_m.step_once()
        assert rep_m.action == "DRY_SEAL_CONFIRM", f"Expected DRY_SEAL_CONFIRM, got {rep_m}"
        assert "Spout Wings" in rep_m.detail and "[1, 3, 5]" in rep_m.detail

    # 6. Live Chaos Insignia card capture (chaos_card_hand.png): recognizes Chaos on slot 8 without shifting slots 1..7!
    chaos_fp = CAPTURES_DIR / "chaos_card_hand.png"
    if chaos_fp.exists():
        img_chaos = cv2.imread(str(chaos_fp))
        obs_c = VisionEngine(assets_dir=ASSETS_DIR).analyze_frame(img_chaos)
        assert obs_c.screen.state is ScreenState.HAND
        assert obs_c.hand is not None and len(obs_c.hand.cards) == 8
        assert [c.card.deck_key for c in obs_c.hand.cards] == [
            "Feather-Q",
            "Feather-10",
            "Feather-9",
            "Feather-9",
            "Feather-7",
            "Snowflake-6",
            "Snowflake-4",
            "Chaos",
        ]
        assert obs_c.hand.cards[7].card.is_chaos is True
        assert obs_c.hand.min_rank_confidence >= 0.94

        runner_c = AutoMatchRunner(
            _dummy_window(),
            config=RunnerConfig(allow_input=False),
            capture_bgr_fn=lambda _w: img_chaos,
            sleep_fn=lambda _: None,
            log_fn=lambda _: None,
        )
        runner_c.engine.stability.required_consecutive = 1
        rep_c = runner_c.step_once()
        assert rep_c.action == "DRY_PLAY", f"Expected DRY_PLAY Feather Flush, got {rep_c}"
        assert "Flush" in rep_c.detail and "[1, 2, 3, 4, 5]" in rep_c.detail
