"""Read-only PySide6 overlay & dual-monitor companion dashboard for Scarlet Vine Match."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from scarlet_vine.advisor import (
    choose_next_shop_purchase,
    interest_for_balance,
    plan_confidant_replacement,
    plan_hand_seal_use,
    plan_shop_seal_use,
    recommend_discards,
    recommend_plays,
    should_reroll_shop,
)
from scarlet_vine.capture import capture_client_area, find_game_window
from scarlet_vine.rules import ActiveConfidant, PlayContext, standard_deck
from scarlet_vine.vision import (
    DetectedCard,
    OwnedConfidantRecognizer,
    OwnedSealRecognizer,
    ScreenState,
    ShopRecognizer,
    ShopSlotItem,
    StableState,
    VisionEngine,
    inspect_stage_select,
    pick_next_stage,
)

if TYPE_CHECKING:
    import numpy as np


_HAND_NAME_KO: dict[str, str] = {
    "Straight Flush": "스트레이트 동족",
    "Four of a Kind": "포카드",
    "Full House": "3·2 이중 증명",
    "Flush": "동족",
    "Straight": "스트레이트",
    "Three of a Kind": "트리플",
    "Two Pair": "더블샷",
    "One Pair": "페어",
    "High Card": "단편 증거",
}

_SHOP_SLOT_LABELS: tuple[str, ...] = ("좌상 1번", "우상 2번", "좌하 3번", "우하 4번")

# Matching normalized 2x2 Table Service card regions for on-game overlay highlighting.
_SHOP_CARD_BOXES_NORM: tuple[tuple[float, float, float, float], ...] = (
    (0.220, 0.252, 0.488, 0.464),
    (0.503, 0.252, 0.771, 0.464),
    (0.220, 0.456, 0.488, 0.668),
    (0.503, 0.456, 0.771, 0.668),
)


def _hand_label(hand_name: str, level: int) -> str:
    ko = _HAND_NAME_KO.get(hand_name)
    return f"{hand_name} ({ko}) Lv.{level}" if ko else f"{hand_name} Lv.{level}"


@dataclass(frozen=True)
class OverlayViewModel:
    screen_state: ScreenState
    stable: bool
    action: str  # "PLAY", "DISCARD", "SHOP_BUY", "SHOP_REROLL", "HOLD", "INFO"
    headline: str
    subline: str
    highlight_indices: tuple[int, ...]
    cards: tuple[DetectedCard, ...]
    trace_lines: tuple[str, ...]
    status_line: str
    owned_confidants: tuple[str, ...] = ()
    shop_items: tuple[ShopSlotItem, ...] = ()
    recommended_shop_slot: int | None = None
    secondary_line: str = ""


class OverlayController:
    """Converts a `StableState` (+ optional live frame BGR) into an `OverlayViewModel`."""

    def __init__(
        self,
        *,
        owned_confidant_recognizer: OwnedConfidantRecognizer | None = None,
        owned_seal_recognizer: OwnedSealRecognizer | None = None,
        shop_recognizer: ShopRecognizer | None = None,
        discard_clear_prob_threshold: float = 0.35,
    ) -> None:
        self.owned_confidant_recognizer = owned_confidant_recognizer or OwnedConfidantRecognizer()
        self.owned_seal_recognizer = owned_seal_recognizer or OwnedSealRecognizer()
        self.shop_recognizer = shop_recognizer or ShopRecognizer()
        self.discard_clear_prob_threshold = discard_clear_prob_threshold

        self._owned_confidants: list[ActiveConfidant] = []
        self._owned_names: list[str] = []
        self._seen_card_keys_this_round: set[str] = set()
        self._current_turn: int | None = None
        self._total_turns: int | None = None
        self._last_deck_remaining: int | None = None
        self._cached_hand_key: tuple | None = None
        self._cached_hand_vm: OverlayViewModel | None = None

    def _sync_owned_confidants(
        self, bgr: np.ndarray | None, *, screen: ScreenState = ScreenState.HAND
    ) -> tuple:
        if bgr is None or bgr.size == 0 or bgr.shape[0] < 200:
            return ()
        detected = self.owned_confidant_recognizer.recognize_owned(bgr, screen=screen)
        if not detected:
            if screen is ScreenState.HAND and self._current_turn == 1:
                self._owned_confidants.clear()
                self._owned_names.clear()
            return ()
        detected_ids = [d.confidant_id for d in detected]
        if detected_ids != [c.confidant_id for c in self._owned_confidants]:
            self._owned_confidants = [ActiveConfidant(cid) for cid in detected_ids]
            self._owned_names = [d.name for d in detected]
        return detected

    def _update_round_tracking(self, obs) -> None:
        hud = obs.hud
        if hud is not None:
            if hud.turn_current is not None:
                if self._current_turn is not None and hud.turn_current != self._current_turn:
                    self._seen_card_keys_this_round.clear()
                    if hud.turn_current == 1:
                        self._owned_confidants.clear()
                        self._owned_names.clear()
                self._current_turn = hud.turn_current
            if hud.turn_total is not None:
                self._total_turns = hud.turn_total
            if hud.deck_remaining is not None:
                if (
                    self._last_deck_remaining is not None
                    and hud.deck_remaining > self._last_deck_remaining + 5
                ):
                    self._seen_card_keys_this_round.clear()
                self._last_deck_remaining = hud.deck_remaining
        if obs.hand is not None:
            for d in obs.hand.cards:
                self._seen_card_keys_this_round.add(d.card.deck_key)

    def build_view_model(
        self,
        state: StableState,
        *,
        bgr: np.ndarray | None = None,
    ) -> OverlayViewModel:
        obs = state.observation
        screen = obs.screen.state
        screen_name = screen.value.upper()

        if not state.stable:
            return OverlayViewModel(
                screen_state=screen,
                stable=False,
                action="HOLD",
                headline=f"[{screen_name}] 화면 안정화 대기 중",
                subline=state.reason,
                highlight_indices=(),
                cards=obs.hand.cards if obs.hand else (),
                trace_lines=(),
                status_line=f"State: {screen_name} | Stability: {state.consecutive_count}",
                owned_confidants=tuple(self._owned_names),
            )

        if screen is ScreenState.SHOP:
            self._cached_hand_key = None
            return self._build_shop_vm(state, bgr=bgr)

        if screen is ScreenState.SEAL_TARGET and obs.hand is not None and obs.hand.cards:
            self._cached_hand_key = None
            detected = obs.hand.cards
            hand_cards = tuple(d.card for d in detected)
            active_seal = (
                self.owned_seal_recognizer.recognize_active_modal_seal(bgr)
                if (bgr is not None and bgr.size > 0 and bgr.shape[0] >= 200)
                else None
            )
            if active_seal is not None:
                splan = plan_hand_seal_use(
                    (active_seal,),
                    hand_cards,
                    owned_confidant_ids={c.confidant_id for c in self._owned_confidants},
                    in_modal=True,
                )
                if splan is not None and splan.target_card_indices:
                    slot_nums = ", ".join(str(i + 1) for i in splan.target_card_indices)
                    return OverlayViewModel(
                        screen_state=ScreenState.SEAL_TARGET,
                        stable=True,
                        action="PLAY",
                        headline=f"인장 적용 [{active_seal.name}]: {slot_nums}번 선택 후 '확인'",
                        subline=splan.reason,
                        highlight_indices=splan.target_card_indices,
                        cards=detected,
                        trace_lines=(f"적용 대상: [{slot_nums}번] 선택 → 우하단 '확인' 클릭",),
                        status_line=f"State: SEAL_TARGET | Stable ({state.consecutive_count})",
                        owned_confidants=tuple(self._owned_names),
                    )
            return OverlayViewModel(
                screen_state=ScreenState.SEAL_TARGET,
                stable=True,
                action="INFO",
                headline="[인장 적용] 대상 선택 화면",
                subline="적용할 카드를 선택하고 '확인'(또는 '취소')을 누르세요.",
                highlight_indices=(),
                cards=detected,
                trace_lines=(),
                status_line=f"State: SEAL_TARGET | Stable ({state.consecutive_count})",
                owned_confidants=tuple(self._owned_names),
            )

        if screen is ScreenState.STAGE_SELECT:
            self._cached_hand_key = None
            sub = "난이도를 선택하고 '경쟁 시작'을 누르세요."
            trace: list[str] = []
            if bgr is not None and bgr.size > 0:
                slots = inspect_stage_select(bgr)
                nxt = pick_next_stage(slots, repeat_cleared=False)
                if nxt is not None:
                    sub = f"다음 미클리어 추천: Stage {nxt.stage_number}"
                else:
                    sub = "해금된 스테이지를 모두 클리어했습니다."
                for s in slots:
                    st = "잠금" if s.locked else ("클리어" if s.cleared else "도전 가능")
                    sel = " [선택됨]" if s.selected else ""
                    trace.append(f"Stage {s.stage_number}: {st}{sel}")
            return OverlayViewModel(
                screen_state=screen,
                stable=True,
                action="INFO",
                headline="[STAGE SELECT] 난이도 선택",
                subline=sub,
                highlight_indices=(),
                cards=(),
                trace_lines=tuple(trace),
                status_line=f"State: STAGE_SELECT | Stable ({state.consecutive_count})",
            )

        if screen in (
            ScreenState.TRANSITION,
            ScreenState.SETTLEMENT,
            ScreenState.FINALE_CHOICE,
            ScreenState.LOBBY,
            ScreenState.RUN_END,
            ScreenState.TUTORIAL_POPUP,
            ScreenState.ANIMATING,
        ):
            self._cached_hand_key = None
            if screen is ScreenState.RUN_END:
                self._seen_card_keys_this_round.clear()
            messages: dict[ScreenState, tuple[str, str]] = {
                ScreenState.TRANSITION: ("[TRANSITION] 라운드 전환", "화면을 클릭하여 다음 턴으로 진행하세요."),
                ScreenState.SETTLEMENT: ("[SETTLEMENT] 라운드 정산", "화면을 클릭하여 테이블 서비스(상점)로 이동하세요."),
                ScreenState.FINALE_CHOICE: (
                    "[FINALE] 스칼렛 바인의 끝 선택",
                    "계속 도전하려면 '스칼렛 바인의 끝', 마치려면 '정산'을 선택하세요.",
                ),
                ScreenState.LOBBY: ("[LOBBY] 스칼렛 바인 매치", "'도전'을 클릭하여 스테이지 선택으로 이동하세요."),
                ScreenState.RUN_END: ("[RUN END] 매치 종료", "결과를 확인한 뒤 화면을 클릭해 계속하세요."),
                ScreenState.TUTORIAL_POPUP: ("[POPUP] 안내 팝업", "'확인' 버튼을 눌러 팝업을 닫으세요."),
                ScreenState.ANIMATING: ("[ANIMATING] 점수 집계 중...", "애니메이션이 끝나면 자동으로 다음 패를 분석합니다."),
            }
            headline, subline = messages[screen]
            return OverlayViewModel(
                screen_state=screen,
                stable=True,
                action="INFO",
                headline=headline,
                subline=subline,
                highlight_indices=(),
                cards=(),
                trace_lines=(),
                status_line=f"State: {screen_name} | Stable ({state.consecutive_count})",
                owned_confidants=tuple(self._owned_names),
            )

        if screen is not ScreenState.HAND or obs.hand is None or not obs.hand.cards:
            self._cached_hand_key = None
            return OverlayViewModel(
                screen_state=screen,
                stable=True,
                action="INFO",
                headline=f"[{screen_name}] 게임 화면 대기 중",
                subline="손패 또는 테이블 서비스(상점) 화면이 감지되면 실시간 추천을 표시합니다.",
                highlight_indices=(),
                cards=(),
                trace_lines=(),
                status_line=f"State: {screen_name} | Stable ({state.consecutive_count})",
                owned_confidants=tuple(self._owned_names),
            )

        return self._build_hand_vm(state, bgr=bgr)

    def _build_shop_vm(self, state: StableState, *, bgr: np.ndarray | None) -> OverlayViewModel:
        obs = state.observation
        money = obs.hud.money if obs.hud else None
        deck_rem = obs.hud.deck_remaining if obs.hud else None
        remaining_turns = max(
            1,
            (self._total_turns - self._current_turn)
            if (self._total_turns is not None and self._current_turn is not None)
            else 5,
        )
        owned_on_shop = self._sync_owned_confidants(bgr, screen=ScreenState.SHOP)
        owned_seals = (
            self.owned_seal_recognizer.recognize_owned(bgr, screen=ScreenState.SHOP)
            if (bgr is not None and bgr.size > 0 and bgr.shape[0] >= 200)
            else ()
        )
        items: tuple[ShopSlotItem, ...] = (
            self.shop_recognizer.recognize_shop(bgr)
            if (bgr is not None and bgr.size > 0 and bgr.shape[0] >= 200)
            else ()
        )
        owned_ids = {c.confidant_id for c in self._owned_confidants}

        item_lines: list[str] = []
        for it in items:
            lbl = _SHOP_SLOT_LABELS[it.slot_index] if it.slot_index < 4 else f"#{it.slot_index + 1}"
            if it.sold_out or it.category == "empty":
                item_lines.append(f"[{lbl}] 판매 완료 / 비어 있음")
            else:
                cat_ko = {"confidant": "정보원", "lager": "라거", "seal": "인장"}.get(it.category, it.category)
                extra = f" ({_HAND_NAME_KO.get(it.hand_name, it.hand_name)} 강화)" if it.hand_name else ""
                price_txt = f"{it.price} 단서" if it.price is not None else "가격 미인식"
                item_lines.append(f"[{lbl}] {cat_ko} · {it.name}{extra} — {price_txt}")
        if deck_rem is not None:
            item_lines.append(f"덱 매수: {deck_rem}장 | 보유 정보원: {len(owned_ids)}/5")

        if money is None:
            return OverlayViewModel(
                screen_state=ScreenState.SHOP,
                stable=True,
                action="INFO",
                headline="[SHOP] 테이블 서비스",
                subline="비밀 단서 잔액 인식 대기 중",
                highlight_indices=(),
                cards=(),
                trace_lines=tuple(item_lines),
                status_line=f"State: SHOP | Stable ({state.consecutive_count})",
                owned_confidants=tuple(self._owned_names),
                shop_items=items,
            )

        cur_int = interest_for_balance(money)
        next_tier = ((money // 5) + 1) * 5 if cur_int < 5 else 25
        int_note = (
            f"단서 {money} (이자 +{cur_int}/5 · 상한 도달)"
            if cur_int >= 5
            else f"단서 {money} (이자 +{cur_int}/5 · 다음 구간 {next_tier})"
        )

        if items:
            if owned_seals:
                shop_seal = plan_shop_seal_use(owned_seals, balance=money)
                if shop_seal is not None:
                    return OverlayViewModel(
                        screen_state=ScreenState.SHOP,
                        stable=True,
                        action="SHOP_BUY",
                        headline=f"인장 사용 추천: {shop_seal.name} (즉시 비밀 단서 2배)",
                        subline=shop_seal.reason,
                        highlight_indices=(),
                        cards=(),
                        trace_lines=tuple(item_lines),
                        status_line=f"SHOP | {int_note} | Stable({state.consecutive_count})",
                        owned_confidants=tuple(self._owned_names),
                        shop_items=items,
                    )

            choice = choose_next_shop_purchase(
                items,
                balance=money,
                owned_confidant_ids=owned_ids,
                owned_seals_count=len(owned_seals),
                remaining_turns=remaining_turns,
            )
            if choice is not None:
                lbl = _SHOP_SLOT_LABELS[choice.slot_index] if choice.slot_index < 4 else f"#{choice.slot_index + 1}"
                cat_ko = {"confidant": "정보원", "lager": "라거", "seal": "인장"}.get(choice.category, choice.category)
                an = choice.analysis
                return OverlayViewModel(
                    screen_state=ScreenState.SHOP,
                    stable=True,
                    action="SHOP_BUY",
                    headline=f"구매 추천 [{lbl}]: {choice.name} ({choice.price} 단서)",
                    subline=(
                        f"{cat_ko} · 잔액 {money} → {an.balance_after} · "
                        f"이자 +{an.interest_before} → +{an.interest_after} (가치 점수 {choice.score:.1f})"
                    ),
                    highlight_indices=(),
                    cards=(),
                    trace_lines=tuple(item_lines),
                    status_line=f"SHOP | {int_note} | Stable({state.consecutive_count})",
                    owned_confidants=tuple(self._owned_names),
                    shop_items=items,
                    recommended_shop_slot=choice.slot_index,
                )

            if len(owned_on_shop) >= 5:
                rep = plan_confidant_replacement(
                    items,
                    owned_on_shop,
                    balance=money,
                    remaining_turns=remaining_turns,
                )
                if rep is not None:
                    lbl = _SHOP_SLOT_LABELS[rep.buy_choice.slot_index] if rep.buy_choice.slot_index < 4 else f"#{rep.buy_choice.slot_index + 1}"
                    return OverlayViewModel(
                        screen_state=ScreenState.SHOP,
                        stable=True,
                        action="SHOP_BUY",
                        headline=f"정보원 교체 추천: {rep.sell_slot_index + 1}번 [{rep.sell_name}] 판매 → [{rep.buy_choice.name}] 구매",
                        subline=f"슬롯 [{lbl}] · 판매 +{rep.sell_value} / 구매 -{rep.buy_choice.price} (업그레이드 +{rep.upgrade_delta:.1f})",
                        highlight_indices=(),
                        cards=(),
                        trace_lines=tuple(item_lines),
                        status_line=f"SHOP | {int_note} | Stable({state.consecutive_count})",
                        owned_confidants=tuple(self._owned_names),
                        shop_items=items,
                        recommended_shop_slot=rep.buy_choice.slot_index,
                    )

            want_reroll, reroll_cost = should_reroll_shop(
                balance=money,
                rerolls_done=0,
                owned_confidants_count=len(owned_ids),
                remaining_turns=remaining_turns,
            )
            if want_reroll:
                return OverlayViewModel(
                    screen_state=ScreenState.SHOP,
                    stable=True,
                    action="SHOP_REROLL",
                    headline=f"교체(리롤) 추천 — 예상 비용 {reroll_cost} 단서",
                    subline=f"이자 상한(25) 유지 가능 ({money} → {money - reroll_cost}) · 추천 매물 없음",
                    highlight_indices=(),
                    cards=(),
                    trace_lines=tuple(item_lines),
                    status_line=f"SHOP | {int_note} | Stable({state.consecutive_count})",
                    owned_confidants=tuple(self._owned_names),
                    shop_items=items,
                )

            return OverlayViewModel(
                screen_state=ScreenState.SHOP,
                stable=True,
                action="INFO",
                headline=f"[SHOP] 구매 보류 → 다음 턴 진행 추천",
                subline=int_note + " · 현재 매물 대비 단서 보존 유리",
                highlight_indices=(),
                cards=(),
                trace_lines=tuple(item_lines),
                status_line=f"SHOP | {int_note} | Stable({state.consecutive_count})",
                owned_confidants=tuple(self._owned_names),
                shop_items=items,
            )

        return OverlayViewModel(
            screen_state=ScreenState.SHOP,
            stable=True,
            action="INFO",
            headline=f"[SHOP] 비밀 단서 {money} (이자 +{cur_int}/5)",
            subline=(
                "이자 상한 도달 (25+)"
                if cur_int >= 5
                else f"다음 이자 구간: {next_tier} (+{cur_int + 1}) | 잔액 유지선: {(money // 5) * 5}"
            ),
            highlight_indices=(),
            cards=(),
            trace_lines=tuple(item_lines),
            status_line=f"State: SHOP | Stable ({state.consecutive_count})",
            owned_confidants=tuple(self._owned_names),
        )

    def _build_hand_vm(self, state: StableState, *, bgr: np.ndarray | None) -> OverlayViewModel:
        obs = state.observation
        assert obs.hand is not None
        self._update_round_tracking(obs)
        self._sync_owned_confidants(bgr)

        detected = obs.hand.cards
        hud = obs.hud
        conf_ids_key = tuple(c.confidant_id for c in self._owned_confidants)
        cache_key = (
            tuple((d.slot_index, d.card.deck_key) for d in detected),
            hud.my_score if hud else None,
            hud.opponent_score if hud else None,
            hud.plays_left if hud else None,
            hud.discards_left if hud else None,
            hud.money if hud else None,
            conf_ids_key,
        )
        if self._cached_hand_key == cache_key and self._cached_hand_vm is not None:
            # Refresh live `cards` (so selected-state visuals update immediately) and streak counter!
            prev = self._cached_hand_vm
            return OverlayViewModel(
                screen_state=prev.screen_state,
                stable=True,
                action=prev.action,
                headline=prev.headline,
                subline=prev.subline,
                highlight_indices=prev.highlight_indices,
                cards=detected,
                trace_lines=prev.trace_lines,
                status_line=_format_hud_line(hud, state.consecutive_count),
                owned_confidants=tuple(self._owned_names),
                secondary_line=prev.secondary_line,
            )

        hand_cards = tuple(d.card for d in detected)
        remaining_target: int | None = None
        if hud and hud.opponent_score is not None:
            my_sc = hud.my_score or 0
            remaining_target = max(1, hud.opponent_score - my_sc)

        discards_left = hud.discards_left if hud and hud.discards_left is not None else 0
        plays_left = hud.plays_left if hud and hud.plays_left is not None else 1
        per_play_goal = (
            max(1, (remaining_target + plays_left - 1) // plays_left)
            if remaining_target is not None
            else None
        )

        ctx = PlayContext(
            discards_remaining=discards_left,
            plays_remaining_after_this=max(0, plays_left - 1),
        )
        active_confs = tuple(self._owned_confidants)

        plays_recs = recommend_plays(
            hand_cards,
            confidants=active_confs,
            context=ctx,
            target_score=remaining_target,
            top_k=2,
        )
        best_play = plays_recs[0]
        play_card_keys = [c.deck_key for c in best_play.result.partition.played_cards]

        used_slots: set[int] = set()
        play_indices: list[int] = []
        for target_key in play_card_keys:
            for d in detected:
                if d.slot_index not in used_slots and d.card.deck_key == target_key:
                    used_slots.add(d.slot_index)
                    play_indices.append(d.slot_index)
                    break

        secondary_line = ""
        if bgr is not None and bgr.size > 0 and bgr.shape[0] >= 200:
            owned_seals = self.owned_seal_recognizer.recognize_owned(bgr, screen=ScreenState.HAND)
            if owned_seals:
                splan = plan_hand_seal_use(
                    owned_seals,
                    hand_cards,
                    owned_confidant_ids={c.confidant_id for c in active_confs},
                    balance=hud.money if hud and hud.money is not None else 0,
                    remaining_target=remaining_target,
                    best_play_score=best_play.result.total_score,
                )
                if splan is not None:
                    slot_txt = ", ".join(str(i + 1) for i in splan.target_card_indices)
                    secondary_line = (
                        f"인장 사용 추천 [{splan.name}]: {slot_txt}번 선택 후 사용하기 ({splan.reason})"
                        if slot_txt
                        else f"인장 사용 추천 [{splan.name}]: 바로 사용하기 ({splan.reason})"
                    )
        if not secondary_line and len(plays_recs) > 1:
            alt = plays_recs[1].result
            secondary_line = (
                f"차선 제출: {_hand_label(alt.hand_name, alt.hand_level)} "
                f"{alt.total_score:,}점 ({alt.chips:g}×{alt.mult:g})"
            )

        owns_austerity = any(c.confidant_id == 23 for c in active_confs)
        austerity_floor = 3 if owns_austerity else 0

        should_check_discard = (
            remaining_target is not None
            and best_play.result.total_score < remaining_target
            and discards_left > 0
        )

        if should_check_discard and remaining_target is not None:
            rem_deck = [
                c
                for c in standard_deck()
                if c.deck_key not in self._seen_card_keys_this_round
            ]
            if not rem_deck:
                hand_key_set = {c.deck_key for c in hand_cards}
                rem_deck = [c for c in standard_deck() if c.deck_key not in hand_key_set]

            disc_recs = recommend_discards(
                hand_cards,
                rem_deck,
                target_score=remaining_target,
                per_play_goal=per_play_goal,
                confidants=active_confs,
                context=ctx,
                screen_samples=160,
                refine_samples=600,
                top_k=1,
            )
            if disc_recs:
                top_d = disc_recs[0]
                cur_sc = best_play.result.total_score
                below_pace = per_play_goal is not None and cur_sc < per_play_goal
                improves_ev = top_d.expected_best_score > cur_sc * 1.10
                big_ev_jump = top_d.expected_best_score >= cur_sc * 1.35
                strong_oneshot = top_d.clear_probability >= self.discard_clear_prob_threshold
                preserve_for_austerity = (
                    owns_austerity
                    and discards_left <= austerity_floor
                    and not below_pace
                )
                if (not preserve_for_austerity) and (
                    (below_pace and improves_ev) or strong_oneshot or big_ev_jump
                ):
                    slot_nums = ", ".join(str(i + 1) for i in top_d.discard_indices)
                    disc_names = ", ".join(c.deck_key for c in top_d.discard_cards)
                    play_slots_txt = ", ".join(str(i + 1) for i in sorted(play_indices))
                    trace = (
                        f"즉시 제출 시: [{play_slots_txt}번] {_hand_label(best_play.result.hand_name, best_play.result.hand_level)} {cur_sc:,}점 (목표 {remaining_target:,}점)",
                        f"교체 대상 ({len(top_d.discard_indices)}장): [{slot_nums}번] {disc_names}",
                        f"원턴킬 확률 {top_d.clear_probability * 100:.1f}% | 페이스 달성 {top_d.pace_probability * 100:.1f}% | 기대 {top_d.expected_best_score:,.0f}점 ({top_d.method}, n={top_d.sample_count})",
                    )
                    vm = OverlayViewModel(
                        screen_state=ScreenState.HAND,
                        stable=True,
                        action="DISCARD",
                        headline=f"버리기 추천: {slot_nums}번 ({len(top_d.discard_indices)}장)",
                        subline=f"원턴킬 {top_d.clear_probability * 100:.1f}% · 페이스 {top_d.pace_probability * 100:.1f}% · 기대 {top_d.expected_best_score:,.0f}점",
                        highlight_indices=top_d.discard_indices,
                        cards=detected,
                        trace_lines=trace,
                        status_line=_format_hud_line(hud, state.consecutive_count),
                        owned_confidants=tuple(self._owned_names),
                        secondary_line=f"그냥 낼 경우: [{play_slots_txt}번] {cur_sc:,}점",
                    )
                    self._cached_hand_key = cache_key
                    self._cached_hand_vm = vm
                    return vm

        slot_nums = ", ".join(str(i + 1) for i in sorted(play_indices))
        r = best_play.result
        margin_txt = ""
        if best_play.target_margin is not None:
            flag = "클리어" if best_play.clears_target else "부족"
            margin_txt = f" · 목표 {flag} ({best_play.target_margin:+,})"
        trace_lines = tuple(
            f"{step.source}: {step.detail} -> {step.chips_after:g} × {step.mult_after:g}"
            for step in r.steps[:6]
        )
        vm = OverlayViewModel(
            screen_state=ScreenState.HAND,
            stable=True,
            action="PLAY",
            headline=f"제출 추천: {slot_nums}번 [{_hand_label(r.hand_name, r.hand_level)}]",
            subline=f"예상 {r.total_score:,}점 ({r.chips:g} × {r.mult:g}){margin_txt} | 남은 제출 {plays_left}",
            highlight_indices=tuple(sorted(play_indices)),
            cards=detected,
            trace_lines=trace_lines,
            status_line=_format_hud_line(hud, state.consecutive_count),
            owned_confidants=tuple(self._owned_names),
            secondary_line=secondary_line,
        )
        self._cached_hand_key = cache_key
        self._cached_hand_vm = vm
        return vm


def _format_hud_line(hud, streak: int) -> str:
    if hud is None:
        return f"HAND | Stable ({streak})"
    turn_txt = f"턴 {hud.turn_current}/{hud.turn_total}" if hud.turn_current is not None else "턴 -/-"
    my_txt = f"{hud.my_score:,}" if hud.my_score is not None else "-"
    opp_txt = f"{hud.opponent_score:,}" if hud.opponent_score is not None else "-"
    money_txt = f"{hud.money}" if hud.money is not None else "-"
    int_txt = f"(+{interest_for_balance(hud.money)})" if hud.money is not None else ""
    return (
        f"{turn_txt} | 나 {my_txt} / 상대 {opp_txt} | "
        f"내기({hud.plays_left}) 버리기({hud.discards_left}) | 단서 {money_txt}{int_txt}"
    )


def run_overlay(
    *,
    poll_ms: int = 350,
    required_consecutive: int = 2,
    companion: bool = False,
) -> int:
    """Launch the read-only PySide6 overlay (`companion=False`) or dual-monitor dashboard (`companion=True`)."""
    from PySide6.QtCore import QRect, Qt, QTimer
    from PySide6.QtGui import QColor, QFont, QPainter, QPen
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QFrame,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QVBoxLayout,
        QWidget,
    )

    engine = VisionEngine(required_consecutive=required_consecutive)
    controller = OverlayController()

    if companion:
        return _run_companion_window(
            engine=engine,
            controller=controller,
            poll_ms=poll_ms,
            QApplication=QApplication,
            QCheckBox=QCheckBox,
            QFrame=QFrame,
            QGridLayout=QGridLayout,
            QHBoxLayout=QHBoxLayout,
            QLabel=QLabel,
            QVBoxLayout=QVBoxLayout,
            QWidget=QWidget,
            Qt=Qt,
            QTimer=QTimer,
        )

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
                    int(round(win.client_left / dpr)),
                    int(round(win.client_top / dpr)),
                    int(round(win.client_width / dpr)),
                    int(round(win.client_height / dpr)),
                )
            )
            self._client_w = win.client_width
            self._client_h = win.client_height
            if not self.isVisible():
                self.show()

            try:
                cap = capture_client_area(win, backend="auto")
                stable_state = engine.step(cap.image_bgr)
                self._vm = controller.build_view_model(stable_state, bgr=cap.image_bgr)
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

            # 1. Draw recommended slot markers above detected cards on HAND
            if vm.action in ("PLAY", "DISCARD") and vm.cards:
                is_play = vm.action == "PLAY"
                badge_bg = QColor(24, 154, 96, 230) if is_play else QColor(214, 96, 42, 230)
                border_col = QColor(126, 245, 180, 245) if is_play else QColor(255, 195, 130, 245)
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

                    pill_w, pill_h = 66, 24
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

            # 2. Highlight recommended Shop card on Table Service
            if vm.action == "SHOP_BUY" and vm.recommended_shop_slot is not None:
                if 0 <= vm.recommended_shop_slot < len(_SHOP_CARD_BOXES_NORM):
                    nx0, ny0, nx1, ny1 = _SHOP_CARD_BOXES_NORM[vm.recommended_shop_slot]
                    rx0, ry0 = int(nx0 * self.width()), int(ny0 * self.height())
                    rx1, ry1 = int(nx1 * self.width()), int(ny1 * self.height())
                    painter.setPen(QPen(QColor(246, 206, 98, 245), 3.5))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRoundedRect(rx0, ry0, rx1 - rx0, ry1 - ry0, 10, 10)
                    pill_w, pill_h = 92, 26
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(186, 134, 24, 235))
                    painter.drawRoundedRect(rx0 + 10, max(4, ry0 - pill_h - 4), pill_w, pill_h, 6, 6)
                    painter.setPen(QColor(255, 255, 255))
                    painter.setFont(QFont("Malgun Gothic", 10, QFont.Weight.Bold))
                    painter.drawText(
                        QRect(rx0 + 10, max(4, ry0 - pill_h - 4), pill_w, pill_h),
                        Qt.AlignmentFlag.AlignCenter,
                        "구매 추천",
                    )

            # 3. Draw compact HUD panel (left side below Confidant stack)
            panel_x = int(self.width() * 0.015)
            panel_y = int(self.height() * 0.44)
            panel_w = min(500, int(self.width() * 0.25))
            lines = [ln for ln in vm.trace_lines if ln]
            if vm.owned_confidants:
                lines.insert(0, "보유 정보원: " + ", ".join(vm.owned_confidants))
            panel_h = 96 + len(lines) * 19

            painter.setPen(QPen(QColor(220, 185, 120, 185), 1.5))
            painter.setBrush(QColor(18, 16, 22, 212))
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
            for idx, ln in enumerate(lines[:8]):
                painter.drawText(panel_x + 12, panel_y + 88 + idx * 19, ln)

            painter.end()

    app = QApplication.instance() or QApplication([])
    overlay = ScarletOverlayWindow()
    overlay.show()
    return app.exec()


_SUIT_VISUAL: dict[str, tuple[str, str]] = {
    "Rose": ("🌹", "#ff6b7d"),
    "Moon": ("🌙", "#c79bff"),
    "Snowflake": ("❄", "#6dd5ff"),
    "Feather": ("🪶", "#f5d77f"),
}


def _run_companion_window(
    *,
    engine: VisionEngine,
    controller: OverlayController,
    poll_ms: int,
    QApplication,
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
    Qt,
    QTimer,
) -> int:
    app = QApplication.instance() or QApplication([])

    class CompanionDashboardWindow(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("ScarletVineAssistant — 실시간 전략 오버레이 (읽기 전용)")
            self.resize(740, 560)
            self.setStyleSheet(
                """
                QWidget {
                    background-color: #141219;
                    color: #e9e6ee;
                    font-family: "Malgun Gothic", "Segoe UI", sans-serif;
                }
                QFrame#CardBox {
                    background-color: #1d1924;
                    border: 1px solid #352d40;
                    border-radius: 10px;
                }
                QFrame#HeroBox {
                    background-color: #211c2a;
                    border: 1.5px solid #c9a25e;
                    border-radius: 12px;
                }
                """
            )

            root = QVBoxLayout(self)
            root.setContentsMargins(14, 14, 14, 12)
            root.setSpacing(10)

            # 1. Top status bar
            top_row = QHBoxLayout()
            self.state_badge = QLabel("INIT")
            self.state_badge.setStyleSheet(
                "background:#392c46; color:#f7df9d; font-weight:bold; "
                "padding:4px 10px; border-radius:6px; font-size:12px;"
            )
            self.hud_label = QLabel("Silver Palace 창 탐색 중...")
            self.hud_label.setStyleSheet("color:#cfc9da; font-size:12px;")
            self.topmost_cb = QCheckBox("항상 위")
            self.topmost_cb.setStyleSheet("color:#b9b0c7; font-size:11px;")
            self.topmost_cb.toggled.connect(self._toggle_topmost)
            top_row.addWidget(self.state_badge)
            top_row.addWidget(self.hud_label, 1)
            top_row.addWidget(self.topmost_cb)
            root.addLayout(top_row)

            # 2. Hero recommendation box
            self.hero_box = QFrame()
            self.hero_box.setObjectName("HeroBox")
            hero_lay = QVBoxLayout(self.hero_box)
            hero_lay.setContentsMargins(14, 12, 14, 12)
            hero_lay.setSpacing(4)

            head_row = QHBoxLayout()
            self.action_pill = QLabel("대기")
            self.action_pill.setStyleSheet(
                "background:#474154; color:#ffffff; font-weight:bold; "
                "padding:4px 12px; border-radius:8px; font-size:13px;"
            )
            self.headline_label = QLabel("게임 화면 연결 대기 중...")
            self.headline_label.setWordWrap(True)
            self.headline_label.setStyleSheet("color:#f9e6b3; font-size:17px; font-weight:bold;")
            head_row.addWidget(self.action_pill)
            head_row.addWidget(self.headline_label, 1)
            hero_lay.addLayout(head_row)

            self.subline_label = QLabel("손패 또는 테이블 서비스(상점)에 진입하면 자동으로 계산합니다.")
            self.subline_label.setWordWrap(True)
            self.subline_label.setStyleSheet("color:#eae6f2; font-size:13px;")
            hero_lay.addWidget(self.subline_label)

            self.secondary_label = QLabel("")
            self.secondary_label.setWordWrap(True)
            self.secondary_label.setStyleSheet("color:#a9a1b8; font-size:11px;")
            self.secondary_label.hide()
            hero_lay.addWidget(self.secondary_label)
            root.addWidget(self.hero_box)

            # 3. Owned Confidants bar
            self.conf_label = QLabel("보유 정보원: 없음")
            self.conf_label.setWordWrap(True)
            self.conf_label.setStyleSheet(
                "background:#1a1721; border:1px solid #2e2838; border-radius:8px; "
                "padding:6px 10px; color:#d8c494; font-size:12px;"
            )
            root.addWidget(self.conf_label)

            # 4. Visual Board (Hand cards OR Shop 2x2 grid)
            self.board_frame = QFrame()
            self.board_frame.setObjectName("CardBox")
            self.board_layout = QVBoxLayout(self.board_frame)
            self.board_layout.setContentsMargins(10, 10, 10, 10)
            self.board_title = QLabel("현재 카드 / 상점 보드")
            self.board_title.setStyleSheet("color:#b6aec4; font-size:11px; font-weight:bold;")
            self.board_layout.addWidget(self.board_title)

            self.cards_container = QWidget()
            self.cards_row = QHBoxLayout(self.cards_container)
            self.cards_row.setContentsMargins(2, 4, 2, 4)
            self.cards_row.setSpacing(6)
            self.board_layout.addWidget(self.cards_container)

            self.shop_container = QWidget()
            self.shop_grid = QGridLayout(self.shop_container)
            self.shop_grid.setContentsMargins(2, 4, 2, 4)
            self.shop_grid.setSpacing(8)
            self.shop_container.hide()
            self.board_layout.addWidget(self.shop_container)
            root.addWidget(self.board_frame)

            # 5. Calculation trace box
            self.trace_box = QFrame()
            self.trace_box.setObjectName("CardBox")
            trace_lay = QVBoxLayout(self.trace_box)
            trace_lay.setContentsMargins(12, 10, 12, 10)
            trace_lay.setSpacing(4)
            t_title = QLabel("계산 근거 / 상세")
            t_title.setStyleSheet("color:#b6aec4; font-size:11px; font-weight:bold;")
            self.trace_label = QLabel("-")
            self.trace_label.setWordWrap(True)
            self.trace_label.setStyleSheet("color:#d5d9e6; font-size:12px; line-height:1.4;")
            trace_lay.addWidget(t_title)
            trace_lay.addWidget(self.trace_label)
            root.addWidget(self.trace_box, 1)

            # 6. Footer
            footer = QLabel("읽기 전용 모드 (Read-Only · 자동 클릭 없음) | OpenCV + 로컬 룰 엔진")
            footer.setStyleSheet("color:#7d758c; font-size:10px;")
            root.addWidget(footer)

            self._position_on_secondary_monitor()

            self._timer = QTimer(self)
            self._timer.timeout.connect(self._tick)
            self._timer.start(poll_ms)
            self._tick()

        def _position_on_secondary_monitor(self) -> None:
            screens = QApplication.screens()
            if len(screens) >= 2:
                geo = screens[1].availableGeometry()
                self.move(geo.x() + 40, geo.y() + 40)
            elif screens:
                geo = screens[0].availableGeometry()
                self.move(geo.x() + 30, geo.y() + 30)

        def _toggle_topmost(self, checked: bool) -> None:
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, checked)
            self.show()

        def _clear_layout(self, layout) -> None:
            while layout.count():
                item = layout.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.deleteLater()

        def _render_cards(self, vm: OverlayViewModel) -> None:
            self._clear_layout(self.cards_row)
            if not vm.cards:
                lbl = QLabel("감지된 손패 없음")
                lbl.setStyleSheet("color:#7a7288; font-size:12px; padding:12px;")
                lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self.cards_row.addWidget(lbl)
                return

            hi = set(vm.highlight_indices)
            is_play = vm.action == "PLAY"
            is_disc = vm.action == "DISCARD"

            for det in vm.cards:
                if det.card.is_chaos:
                    icon, suit_col = ("🌀", "#b8bdc9")
                    rank_str = "혼돈"
                else:
                    suit_name = det.card.suit.value
                    rank_str = det.card.rank.label
                    icon, suit_col = _SUIT_VISUAL.get(suit_name, ("•", "#ffffff"))
                recommended = det.slot_index in hi and (is_play or is_disc)

                if recommended and is_play:
                    border = "2.5px solid #59f0a4"
                    bg = "#173328"
                    tag_txt = "제출"
                    tag_bg = "#1b9b60"
                elif recommended and is_disc:
                    border = "2.5px solid #ffaa5c"
                    bg = "#362015"
                    tag_txt = "버림"
                    tag_bg = "#d46028"
                elif det.selected:
                    border = "2px solid #e6c670"
                    bg = "#2a2534"
                    tag_txt = "선택됨"
                    tag_bg = "#705d2c"
                else:
                    border = "1px solid #3c344a"
                    bg = "#25212f"
                    tag_txt = ""
                    tag_bg = "transparent"

                tile = QFrame()
                tile.setMinimumWidth(68)
                tile.setMaximumWidth(86)
                tile.setMinimumHeight(104)
                tile.setStyleSheet(
                    f"QFrame {{ background:{bg}; border:{border}; border-radius:8px; }}"
                )
                t_lay = QVBoxLayout(tile)
                t_lay.setContentsMargins(4, 5, 4, 5)
                t_lay.setSpacing(2)

                slot_lbl = QLabel(f"{det.slot_index + 1}번")
                slot_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                slot_lbl.setStyleSheet("border:none; background:transparent; color:#aba2bc; font-size:10px;")

                rank_lbl = QLabel(f"{icon} {rank_str}")
                rank_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                rank_lbl.setStyleSheet(
                    f"border:none; background:transparent; color:{suit_col}; font-size:17px; font-weight:bold;"
                )

                tag_lbl = QLabel(tag_txt or ("✓" if det.selected else ""))
                tag_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                if tag_txt:
                    tag_lbl.setStyleSheet(
                        f"border:none; background:{tag_bg}; color:#ffffff; "
                        "border-radius:4px; font-size:10px; font-weight:bold; padding:2px 4px;"
                    )
                else:
                    tag_lbl.setStyleSheet("border:none; background:transparent; color:#6d667a; font-size:10px;")

                t_lay.addWidget(slot_lbl)
                t_lay.addWidget(rank_lbl, 1)
                t_lay.addWidget(tag_lbl)
                self.cards_row.addWidget(tile)

        def _render_shop(self, vm: OverlayViewModel) -> None:
            self._clear_layout(self.shop_grid)
            for it in vm.shop_items:
                r, c = divmod(it.slot_index, 2)
                lbl = _SHOP_SLOT_LABELS[it.slot_index] if it.slot_index < 4 else f"#{it.slot_index + 1}"
                is_rec = vm.action == "SHOP_BUY" and vm.recommended_shop_slot == it.slot_index
                border = "2.5px solid #f4ca64" if is_rec else "1px solid #3c344a"
                bg = "#302719" if is_rec else "#221e2b"

                card = QFrame()
                card.setStyleSheet(
                    f"QFrame {{ background:{bg}; border:{border}; border-radius:8px; }}"
                )
                lay = QVBoxLayout(card)
                lay.setContentsMargins(10, 8, 10, 8)
                lay.setSpacing(2)

                if it.sold_out or it.category == "empty":
                    t1 = QLabel(f"[{lbl}] 판매 완료")
                    t1.setStyleSheet("border:none; background:transparent; color:#777086; font-size:12px;")
                    lay.addWidget(t1)
                else:
                    cat_ko = {"confidant": "정보원", "lager": "라거", "seal": "인장"}.get(it.category, it.category)
                    badge = " ★ 구매 추천" if is_rec else ""
                    t1 = QLabel(f"[{lbl}] {cat_ko}{badge}")
                    t1.setStyleSheet(
                        "border:none; background:transparent; "
                        f"color:{'#f8d474' if is_rec else '#a89fb8'}; font-size:11px; font-weight:bold;"
                    )
                    t2 = QLabel(it.name)
                    t2.setStyleSheet("border:none; background:transparent; color:#ffffff; font-size:13px; font-weight:bold;")
                    extra = f" · {_HAND_NAME_KO.get(it.hand_name, it.hand_name)} 강화" if it.hand_name else ""
                    price_txt = f"{it.price} 단서" if it.price is not None else "가격 미인식"
                    t3 = QLabel(f"{price_txt}{extra}")
                    t3.setStyleSheet("border:none; background:transparent; color:#d8d0e4; font-size:11px;")
                    lay.addWidget(t1)
                    lay.addWidget(t2)
                    lay.addWidget(t3)

                self.shop_grid.addWidget(card, r, c)

        def _apply_vm(self, vm: OverlayViewModel) -> None:
            self.state_badge.setText(vm.screen_state.value.upper())
            self.hud_label.setText(vm.status_line)

            action_style: dict[str, tuple[str, str, str]] = {
                "PLAY": ("제출", "#189a60", "#59f0a4"),
                "DISCARD": ("버림", "#d6602a", "#ffaa5c"),
                "SHOP_BUY": ("구매", "#c68b18", "#f4ca64"),
                "SHOP_REROLL": ("교체", "#2d7ec8", "#7ec3ff"),
                "HOLD": ("보류", "#665c78", "#8c819e"),
                "INFO": ("안내", "#4b435e", "#c9a25e"),
            }
            pill_txt, pill_bg, hero_border = action_style.get(vm.action, ("안내", "#4b435e", "#c9a25e"))
            self.action_pill.setText(pill_txt)
            self.action_pill.setStyleSheet(
                f"background:{pill_bg}; color:#ffffff; font-weight:bold; "
                "padding:4px 12px; border-radius:8px; font-size:13px;"
            )
            self.hero_box.setStyleSheet(
                f"QFrame#HeroBox {{ background-color:#211c2a; border:1.5px solid {hero_border}; border-radius:12px; }}"
            )
            self.headline_label.setText(vm.headline)
            self.subline_label.setText(vm.subline)
            if vm.secondary_line:
                self.secondary_label.setText(vm.secondary_line)
                self.secondary_label.show()
            else:
                self.secondary_label.hide()

            if vm.owned_confidants:
                self.conf_label.setText(
                    f"보유 정보원 ({len(vm.owned_confidants)}/5): " + " · ".join(vm.owned_confidants)
                )
            else:
                self.conf_label.setText("보유 정보원: 없음 (손패 진입 시 자동 인식)")

            if vm.screen_state is ScreenState.SHOP and vm.shop_items:
                self.board_title.setText("테이블 서비스 (2×2 매물)")
                self.cards_container.hide()
                self.shop_container.show()
                self._render_shop(vm)
            else:
                self.board_title.setText(f"현재 손패 ({len(vm.cards)}장)")
                self.shop_container.hide()
                self.cards_container.show()
                self._render_cards(vm)

            lines = [ln for ln in vm.trace_lines if ln]
            self.trace_label.setText("\n".join(f"• {ln}" for ln in lines) if lines else "표시할 상세 정보 없음")

        def _tick(self) -> None:
            win = find_game_window()
            if win is None or win.is_minimized:
                self._apply_vm(
                    OverlayViewModel(
                        screen_state=ScreenState.UNKNOWN,
                        stable=False,
                        action="HOLD",
                        headline="Silver Palace 창 대기 중",
                        subline="게임 창을 열거나 최소화 해제하면 자동으로 화면을 읽습니다.",
                        highlight_indices=(),
                        cards=(),
                        trace_lines=(),
                        status_line="창 미감지",
                    )
                )
                return

            try:
                cap = capture_client_area(win, backend="auto")
                stable_state = engine.step(cap.image_bgr)
                vm = controller.build_view_model(stable_state, bgr=cap.image_bgr)
                self._apply_vm(vm)
            except Exception as exc:
                self._apply_vm(
                    OverlayViewModel(
                        screen_state=ScreenState.UNKNOWN,
                        stable=False,
                        action="HOLD",
                        headline="화면 캡처 대기 중",
                        subline=str(exc),
                        highlight_indices=(),
                        cards=(),
                        trace_lines=(),
                        status_line="Read-only companion",
                    )
                )

    window = CompanionDashboardWindow()
    window.show()
    return app.exec()
