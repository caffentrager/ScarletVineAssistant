"""Tests for LOBBY, STAGE_SELECT, TUTORIAL_POPUP recognition and --auto-next runner flow."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from scarlet_vine.automation import AutoMatchRunner, RunnerConfig
from scarlet_vine.capture.windows import WindowInfo
from scarlet_vine.input import SafeGameInput
from scarlet_vine.storage import MatchLogger
from scarlet_vine.vision import (
    FrameObservation,
    ScreenClassification,
    ScreenState,
    StageSlotInfo,
    VisionEngine,
    classify_screen,
    inspect_stage_select,
    pick_next_stage,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CAPTURES_DIR = REPO_ROOT / "captures"


def _dummy_window() -> WindowInfo:
    return WindowInfo(
        hwnd=0x4000,
        title="SilverPalace  ",
        class_name="UnrealWindow",
        pid=2222,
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


def test_pick_next_stage_advances_and_stops_at_locked_boundary() -> None:
    slots = (
        StageSlotInfo(1, cleared=True, selected=False, locked=False, click_norm=(0.082, 0.168)),
        StageSlotInfo(2, cleared=True, selected=False, locked=False, click_norm=(0.082, 0.270)),
        StageSlotInfo(3, cleared=False, selected=True, locked=False, click_norm=(0.082, 0.372)),
        StageSlotInfo(4, cleared=False, selected=False, locked=True, click_norm=(0.082, 0.474)),
    )
    nxt = pick_next_stage(slots, repeat_cleared=False)
    assert nxt is not None and nxt.stage_number == 3

    all_cleared = (
        StageSlotInfo(1, cleared=True, selected=False, locked=False, click_norm=(0.082, 0.168)),
        StageSlotInfo(2, cleared=True, selected=True, locked=False, click_norm=(0.082, 0.270)),
        StageSlotInfo(3, cleared=False, selected=False, locked=True, click_norm=(0.082, 0.372)),
    )
    assert pick_next_stage(all_cleared, repeat_cleared=False) is None
    rep = pick_next_stage(all_cleared, repeat_cleared=True)
    assert rep is not None and rep.stage_number == 2


def test_auto_next_multi_run_state_sequence(tmp_path: Path) -> None:
    win = _dummy_window()
    seq = [
        ScreenState.RUN_END,
        ScreenState.LOBBY,
        ScreenState.STAGE_SELECT,
        ScreenState.TUTORIAL_POPUP,
        ScreenState.TRANSITION,
    ]
    idx = {"i": 0}
    clicks: list[tuple[int, int]] = []

    def cur_obs() -> FrameObservation:
        st = seq[min(idx["i"], len(seq) - 1)]
        return FrameObservation(ScreenClassification(st, 1.0, {}), None, None)

    def fake_click(sx: int, sy: int) -> int:
        clicks.append((sx, sy))
        idx["i"] += 1
        return 3

    engine = VisionEngine(required_consecutive=1)
    engine.analyze_frame = lambda _img: cur_obs()  # type: ignore[method-assign]
    safe_input = SafeGameInput(
        win,
        engine,
        allow_input=True,
        capture_fn=lambda _w: cur_obs(),
        click_fn=fake_click,
        foreground_hwnd_fn=lambda: win.hwnd,
        window_at_point_fn=lambda _x, _y: win.hwnd,
        sleep_fn=lambda _: None,
    )

    # Patch inspect_stage_select via a real-sized synthetic stage-select frame or monkeypatch in runner.
    import scarlet_vine.automation.runner as runner_mod

    orig_inspect = runner_mod.inspect_stage_select
    runner_mod.inspect_stage_select = lambda _bgr: (
        StageSlotInfo(5, cleared=False, selected=True, locked=False, click_norm=(0.082, 0.576)),
    )
    try:
        runner = AutoMatchRunner(
            win,
            config=RunnerConfig(allow_input=True, auto_next_run=True, max_runs=3),
            engine=engine,
            logger=MatchLogger(db_path=tmp_path / "autonext.db"),
            game_input=safe_input,
            capture_bgr_fn=lambda _w: np.zeros((10, 10, 3), dtype=np.uint8),
            esc_pressed_fn=lambda: False,
            sleep_fn=lambda _: None,
            log_fn=lambda _: None,
        )
        assert runner.step_once().action == "RUN_END_CONTINUE"
        assert runner.step_once().action == "LOBBY_CHALLENGE"
        assert runner.step_once().action == "STAGE_START"
        assert runner.step_once().action == "TUTORIAL_OK"
        assert runner.step_once().action == "CONTINUE"
        assert len(clicks) == 5
    finally:
        runner_mod.inspect_stage_select = orig_inspect


@pytest.mark.skipif(
    not (CAPTURES_DIR / "hall_select.png").exists()
    or not (CAPTURES_DIR / "next_round_check.png").exists(),
    reason="Local lobby/stage_select captures not present",
)
def test_local_lobby_and_stage_select_captures() -> None:
    cls_lobby = classify_screen(cv2.imread(str(CAPTURES_DIR / "next_round_check.png")))
    assert cls_lobby.state is ScreenState.LOBBY

    img_stage = cv2.imread(str(CAPTURES_DIR / "hall_select.png"))
    cls_stage = classify_screen(img_stage)
    assert cls_stage.state is ScreenState.STAGE_SELECT

    slots = inspect_stage_select(img_stage)
    assert len(slots) == 8
    assert [s.stage_number for s in slots if s.cleared] == [1, 2, 3, 4]
    assert [s.stage_number for s in slots if s.locked] == [6, 7, 8]
    nxt = pick_next_stage(slots)
    assert nxt is not None
    assert nxt.stage_number == 5
    assert nxt.selected is True
