"""Unit tests for Stage 4 guarded Windows input and local SQLite prediction logger."""

from __future__ import annotations

from pathlib import Path

import pytest

from scarlet_vine.capture.windows import WindowInfo
from scarlet_vine.input import (
    InputAbortError,
    InputDisabledError,
    SafeGameInput,
    to_virtual_desktop_coords,
)
from scarlet_vine.rules import Card
from scarlet_vine.storage import MatchLogger
from scarlet_vine.vision import (
    DetectedCard,
    FrameObservation,
    HandRecognitionResult,
    ScreenClassification,
    ScreenState,
    VisionEngine,
)


def _dummy_window(hwnd: int = 0x1000) -> WindowInfo:
    return WindowInfo(
        hwnd=hwnd,
        title="SilverPalace  ",
        class_name="UnrealWindow",
        pid=999,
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


def _hand_obs(selected_slot0: bool) -> FrameObservation:
    card0 = DetectedCard(
        slot_index=0,
        card=Card.from_deck_key("Moon-A"),
        rank_confidence=0.96,
        suit_confidence=0.92,
        selected=selected_slot0,
        bbox=(700, 984 if selected_slot0 else 1074, 848, 1210 if selected_slot0 else 1300),
    )
    return FrameObservation(
        screen=ScreenClassification(ScreenState.HAND, 1.0, {}),
        hand=HandRecognitionResult(cards=(card0,), hand_bbox=card0.bbox),
        hud=None,
    )


def test_read_only_default_blocks_all_input() -> None:
    win = _dummy_window()
    ctrl = SafeGameInput(
        win,
        VisionEngine(),
        allow_input=False,
        capture_fn=lambda _: _hand_obs(False),
        click_fn=lambda x, y: 3,
        foreground_hwnd_fn=lambda: win.hwnd,
        window_at_point_fn=lambda x, y: win.hwnd,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(InputDisabledError):
        ctrl.click_normalized(0.5, 0.5, expected_state=ScreenState.HAND)


def test_aborts_on_focus_loss_occlusion_and_unexpected_screen() -> None:
    win = _dummy_window(hwnd=0x2000)

    # 1. Focus loss
    ctrl_focus = SafeGameInput(
        win,
        VisionEngine(),
        allow_input=True,
        capture_fn=lambda _: _hand_obs(False),
        click_fn=lambda x, y: 3,
        foreground_hwnd_fn=lambda: 0x9999,
        window_at_point_fn=lambda x, y: win.hwnd,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(InputAbortError, match="focus"):
        ctrl_focus.click_normalized(0.5, 0.5, expected_state=ScreenState.HAND, require_foreground=True)

    # 2. Occluded by popup / another window
    ctrl_occ = SafeGameInput(
        win,
        VisionEngine(),
        allow_input=True,
        capture_fn=lambda _: _hand_obs(False),
        click_fn=lambda x, y: 3,
        foreground_hwnd_fn=lambda: win.hwnd,
        window_at_point_fn=lambda x, y: 0x8888,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(InputAbortError, match="covered"):
        ctrl_occ.click_normalized(0.5, 0.5, expected_state=ScreenState.HAND)

    # 3. Unexpected screen state
    shop_obs = FrameObservation(ScreenClassification(ScreenState.SHOP, 1.0, {}), None, None)
    ctrl_state = SafeGameInput(
        win,
        VisionEngine(),
        allow_input=True,
        capture_fn=lambda _: shop_obs,
        click_fn=lambda x, y: 3,
        foreground_hwnd_fn=lambda: win.hwnd,
        window_at_point_fn=lambda x, y: win.hwnd,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(InputAbortError, match="Unexpected screen state"):
        ctrl_state.click_normalized(0.5, 0.5, expected_state=ScreenState.HAND)


def test_card_selection_verification_detects_ignored_input() -> None:
    win = _dummy_window()
    states = [_hand_obs(False), _hand_obs(False), _hand_obs(False)]  # Selection never flips!
    idx = {"i": 0}

    def fake_cap(_w):
        res = states[min(idx["i"], len(states) - 1)]
        idx["i"] += 1
        return res

    ctrl = SafeGameInput(
        win,
        VisionEngine(),
        allow_input=True,
        capture_fn=fake_cap,
        click_fn=lambda x, y: 3,
        foreground_hwnd_fn=lambda: win.hwnd,
        window_at_point_fn=lambda x, y: win.hwnd,
        sleep_fn=lambda _: None,
    )
    res = ctrl.click_card_and_verify(0, expected_selected=True)
    assert res.accepted is False
    assert "Selection mismatch" in res.detail


def test_virtual_desktop_coord_mapping() -> None:
    # Dual monitor setup (4480x1440 starting at x=0, y=0)
    nx, ny = to_virtual_desktop_coords(0, 0, vx=0, vy=0, vw=4480, vh=1440)
    assert (nx, ny) == (0, 0)
    nx2, ny2 = to_virtual_desktop_coords(4479, 1439, vx=0, vy=0, vw=4480, vh=1440)
    assert (nx2, ny2) == (65535, 65535)


def test_sqlite_match_logger_persists_predictions_and_probes(tmp_path: Path) -> None:
    logger = MatchLogger(db_path=tmp_path / "test_match.db")
    row_id = logger.log_prediction(
        hand_name="One Pair",
        played_cards=("Rose-J", "Snowflake-J"),
        predicted_score=100,
        observed_score_before=0,
        observed_score_after=100,
        turn_current=1,
        turn_total=10,
        notes="Live Round 1 verification",
    )
    assert row_id == 1

    preds = logger.recent_predictions()
    assert len(preds) == 1
    assert preds[0].observed_delta == 100
    assert preds[0].prediction_error == 0
    assert preds[0].played_cards == ("Rose-J", "Snowflake-J")

    probe_id = logger.log_input_probe(
        action="probe_shop_next_turn",
        accepted=True,
        state_before="shop",
        state_after="transition",
        detail="State changed shop -> transition",
    )
    assert probe_id == 1
    probes = logger.recent_probes()
    assert len(probes) == 1
    assert probes[0].accepted is True
