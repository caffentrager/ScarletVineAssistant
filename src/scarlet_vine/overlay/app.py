"""Read-only, click-through PySide6 overlay showing recommended slots and score rationale."""

from __future__ import annotations

from dataclasses import dataclass

from scarlet_vine.advisor import interest_for_balance, recommend_discards, recommend_plays
from scarlet_vine.capture import capture_client_area, find_game_window
from scarlet_vine.rules import standard_deck
from scarlet_vine.vision import DetectedCard, ScreenState, StableState, VisionEngine


@dataclass(frozen=True)
class OverlayViewModel:
    screen_state: ScreenState
    stable: bool
    action: str  # "PLAY", "DISCARD", "HOLD", "INFO"
    headline: str
    subline: str
    highlight_indices: tuple[int, ...]
    cards: tuple[DetectedCard, ...]
    trace_lines: tuple[str, ...]
    status_line: str


class OverlayController:
    """Converts a `StableState` from `VisionEngine` into an `OverlayViewModel`."""

    def build_view_model(self, state: StableState) -> OverlayViewModel:
        obs = state.observation
        screen_name = obs.screen.state.value.upper()

        if not state.stable:
            return OverlayViewModel(
                screen_state=obs.screen.state,
                stable=False,
                action="HOLD",
                headline=f"[{screen_name}] 추천 보류",
                subline=state.reason,
                highlight_indices=(),
                cards=obs.hand.cards if obs.hand else (),
                trace_lines=(),
                status_line=f"State: {screen_name} | Stability: {state.consecutive_count}",
            )

        if obs.screen.state is ScreenState.SHOP:
            money = obs.hud.money if obs.hud else None
            deck_rem = obs.hud.deck_remaining if obs.hud else None
            if money is not None:
                cur_int = interest_for_balance(money)
                next_tier = ((money // 5) + 1) * 5 if cur_int < 5 else 25
                headline = f"[SHOP] 비밀 단서 {money} (이자 +{cur_int}/5)"
                subline = (
                    f"이자 상한 도달 (25+)"
                    if cur_int >= 5
                    else f"다음 이자 구간: {next_tier} (+{cur_int + 1}) | 잔액 유지선: {(money // 5) * 5}"
                )
            else:
                headline = "[SHOP] 테이블 서비스"
                subline = "잔액 인식 대기 중"
            return OverlayViewModel(
                screen_state=ScreenState.SHOP,
                stable=True,
                action="INFO",
                headline=headline,
                subline=subline,
                highlight_indices=(),
                cards=(),
                trace_lines=(f"덱 매수: {deck_rem}" if deck_rem is not None else "",),
                status_line=f"State: SHOP | Stable ({state.consecutive_count})",
            )

        if obs.screen.state is not ScreenState.HAND or obs.hand is None or not obs.hand.cards:
            return OverlayViewModel(
                screen_state=obs.screen.state,
                stable=True,
                action="INFO",
                headline=f"[{screen_name}] 대기 중",
                subline="손패 또는 상점 화면을 감지하면 추천을 표시합니다.",
                highlight_indices=(),
                cards=(),
                trace_lines=(),
                status_line=f"State: {screen_name} | Stable ({state.consecutive_count})",
            )

        detected = obs.hand.cards
        hand_cards = tuple(d.card for d in detected)
        hud = obs.hud

        remaining_target: int | None = None
        if hud and hud.opponent_score is not None:
            my_sc = hud.my_score or 0
            remaining_target = max(1, hud.opponent_score - my_sc)

        plays_recs = recommend_plays(hand_cards, target_score=remaining_target, top_k=2)
        best_play = plays_recs[0]
        play_card_keys = [c.deck_key for c in best_play.result.partition.played_cards]

        # Map chosen play cards back to slot indices cleanly (handling duplicate keys safely).
        used_slots: set[int] = set()
        play_indices: list[int] = []
        for target_key in play_card_keys:
            for d in detected:
                if d.slot_index not in used_slots and d.card.deck_key == target_key:
                    used_slots.add(d.slot_index)
                    play_indices.append(d.slot_index)
                    break

        discards_left = hud.discards_left if hud and hud.discards_left is not None else 0
        plays_left = hud.plays_left if hud and hud.plays_left is not None else 1

        # If best immediate play falls short of remaining target and discards remain, evaluate discards.
        should_check_discard = (
            remaining_target is not None
            and best_play.result.total_score < remaining_target
            and discards_left > 0
        )

        if should_check_discard and remaining_target is not None:
            hand_key_set = {c.deck_key for c in hand_cards}
            rem_deck = [c for c in standard_deck() if c.deck_key not in hand_key_set]
            disc_recs = recommend_discards(
                hand_cards,
                rem_deck,
                target_score=remaining_target,
                screen_samples=160,
                refine_samples=600,
                top_k=1,
            )
            if disc_recs and disc_recs[0].clear_probability >= 0.35:
                top_d = disc_recs[0]
                slot_nums = ", ".join(str(i + 1) for i in top_d.discard_indices)
                disc_names = ", ".join(c.deck_key for c in top_d.discard_cards)
                trace = (
                    f"현재 최고 제출: {best_play.result.hand_name} {best_play.result.total_score:,}점 (목표 {remaining_target:,}점 대비 부족)",
                    f"교체 대상 ({len(top_d.discard_indices)}장): [{slot_nums}번] {disc_names}",
                    f"1회 제출 클리어 확률: {top_d.clear_probability * 100:.1f}% | 기대 최고점: {top_d.expected_best_score:,.0f} ({top_d.method}, n={top_d.sample_count})",
                )
                return OverlayViewModel(
                    screen_state=ScreenState.HAND,
                    stable=True,
                    action="DISCARD",
                    headline=f"버리기 추천: {slot_nums}번 ({len(top_d.discard_indices)}장)",
                    subline=f"원턴킬 확률 {top_d.clear_probability * 100:.1f}% · 기대 {top_d.expected_best_score:,.0f}점",
                    highlight_indices=top_d.discard_indices,
                    cards=detected,
                    trace_lines=trace,
                    status_line=_format_hud_line(hud, state.consecutive_count),
                )

        slot_nums = ", ".join(str(i + 1) for i in sorted(play_indices))
        r = best_play.result
        margin_txt = ""
        if best_play.target_margin is not None:
            flag = "클리어" if best_play.clears_target else "부족"
            margin_txt = f" · 목표 {flag} ({best_play.target_margin:+,})"
        trace_lines = tuple(
            f"{step.source}: {step.detail} -> {step.chips_after:g} x {step.mult_after:g}"
            for step in r.steps[:6]
        )
        return OverlayViewModel(
            screen_state=ScreenState.HAND,
            stable=True,
            action="PLAY",
            headline=f"제출 추천: {slot_nums}번 [{r.hand_name} Lv.{r.hand_level}]",
            subline=f"예상 {r.total_score:,}점 ({r.chips:g} × {r.mult:g}){margin_txt} | 남은 제출 {plays_left}",
            highlight_indices=tuple(sorted(play_indices)),
            cards=detected,
            trace_lines=trace_lines,
            status_line=_format_hud_line(hud, state.consecutive_count),
        )


def _format_hud_line(hud, streak: int) -> str:
    if hud is None:
        return f"HAND | Stable ({streak})"
    return (
        f"턴 {hud.turn_current}/{hud.turn_total} | 나 {hud.my_score} / 상대 {hud.opponent_score} | "
        f"내기({hud.plays_left}) 버리기({hud.discards_left}) | 단서 {hud.money} | Stable({streak})"
    )


def run_overlay(*, poll_ms: int = 350, required_consecutive: int = 2) -> int:
    """Launch the read-only click-through PySide6 overlay over the Silver Palace window."""
    from PySide6.QtCore import QRect, Qt, QTimer
    from PySide6.QtGui import QColor, QFont, QPainter, QPen
    from PySide6.QtWidgets import QApplication, QWidget

    engine = VisionEngine(required_consecutive=required_consecutive)
    controller = OverlayController()

    class ScarletOverlayWindow(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("ScarletVineAssistant Overlay (Read-Only)")
            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
                | Qt.WindowType.WindowTransparentForInput
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            self._vm: OverlayViewModel | None = None
            self._client_w = 1280
            self._client_h = 720
            self._timer = QTimer(self)
            self._timer.timeout.connect(self._tick)
            self._timer.start(poll_ms)
            self._tick()

        def _tick(self) -> None:
            win = find_game_window()
            if win is None or win.is_minimized:
                self._vm = None
                self.hide()
                return

            dpr = self.devicePixelRatioF() or 1.0
            self.setGeometry(
                QRect(
                    int(win.client_left / dpr),
                    int(win.client_top / dpr),
                    int(win.client_width / dpr),
                    int(win.client_height / dpr),
                )
            )
            self._client_w = win.client_width
            self._client_h = win.client_height
            if not self.isVisible():
                self.show()

            try:
                cap = capture_client_area(win, backend="auto")
                stable_state = engine.step(cap.image_bgr)
                self._vm = controller.build_view_model(stable_state)
            except Exception as exc:
                self._vm = OverlayViewModel(
                    screen_state=ScreenState.UNKNOWN,
                    stable=False,
                    action="HOLD",
                    headline="캡처 대기 중",
                    subline=str(exc),
                    highlight_indices=(),
                    cards=(),
                    trace_lines=(),
                    status_line="Read-only overlay",
                )
            self.update()

        def paintEvent(self, _event) -> None:  # noqa: N802
            vm = self._vm
            if vm is None or vm.screen_state is ScreenState.UNKNOWN:
                return

            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            sx = self.width() / max(1, self._client_w)
            sy = self.height() / max(1, self._client_h)

            # 1. Draw recommended slot markers above detected cards
            if vm.action in ("PLAY", "DISCARD") and vm.cards:
                is_play = vm.action == "PLAY"
                badge_bg = QColor(24, 154, 96, 225) if is_play else QColor(214, 96, 42, 225)
                border_col = QColor(126, 245, 180, 240) if is_play else QColor(255, 195, 130, 240)
                badge_txt = "제출" if is_play else "버림"
                hi_set = set(vm.highlight_indices)

                badge_font = QFont("Malgun Gothic", 10, QFont.Weight.Bold)
                painter.setFont(badge_font)
                for det in vm.cards:
                    if det.slot_index not in hi_set:
                        continue
                    x0, y0, x1, y1 = det.bbox
                    rx0, ry0, rx1, ry1 = int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)
                    painter.setPen(QPen(border_col, 3))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRoundedRect(rx0, ry0, rx1 - rx0, ry1 - ry0, 6, 6)

                    pill_w, pill_h = 62, 24
                    px = rx0 + (rx1 - rx0 - pill_w) // 2
                    py = max(4, ry0 - pill_h - 6)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(badge_bg)
                    painter.drawRoundedRect(px, py, pill_w, pill_h, 6, 6)
                    painter.setPen(QColor(255, 255, 255))
                    painter.drawText(
                        QRect(px, py, pill_w, pill_h),
                        Qt.AlignmentFlag.AlignCenter,
                        f"{det.slot_index + 1}:{badge_txt}",
                    )

            # 2. Draw compact HUD panel (left side below Confidant header)
            panel_x = int(self.width() * 0.015)
            panel_y = int(self.height() * 0.42)
            panel_w = min(460, int(self.width() * 0.24))
            lines = [ln for ln in vm.trace_lines if ln]
            panel_h = 92 + len(lines) * 20

            painter.setPen(QPen(QColor(220, 185, 120, 180), 1.5))
            painter.setBrush(QColor(18, 16, 22, 205))
            painter.drawRoundedRect(panel_x, panel_y, panel_w, panel_h, 10, 10)

            painter.setPen(QColor(245, 224, 166))
            painter.setFont(QFont("Malgun Gothic", 11, QFont.Weight.Bold))
            painter.drawText(panel_x + 12, panel_y + 24, vm.headline)

            painter.setPen(QColor(235, 235, 240))
            painter.setFont(QFont("Malgun Gothic", 9))
            painter.drawText(panel_x + 12, panel_y + 46, vm.subline)

            painter.setPen(QColor(170, 178, 192))
            painter.setFont(QFont("Malgun Gothic", 8))
            painter.drawText(panel_x + 12, panel_y + 66, vm.status_line)

            painter.setPen(QColor(205, 215, 228))
            for idx, ln in enumerate(lines):
                painter.drawText(panel_x + 12, panel_y + 88 + idx * 19, ln)

            painter.end()

    app = QApplication.instance() or QApplication([])
    overlay = ScarletOverlayWindow()
    overlay.show()
    return app.exec()
