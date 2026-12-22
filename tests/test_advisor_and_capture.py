"""Tests for exhaustive play recommendation and window selection logic."""

from __future__ import annotations

from scarlet_vine.advisor import recommend_plays
from scarlet_vine.capture.windows import WindowInfo, select_game_window
from scarlet_vine.rules import ActiveConfidant, Card, InsigniaType, PlayContext


def _cards(*keys: str) -> tuple[Card, ...]:
    return tuple(Card.from_deck_key(k) for k in keys)


def test_recommend_plays_ranks_flush_above_pairs_on_eight_card_hand() -> None:
    hand = _cards(
        "Rose-A",
        "Rose-K",
        "Rose-9",
        "Rose-6",
        "Rose-2",
        "Moon-K",
        "Feather-Q",
        "Snowflake-4",
    )
    recs = recommend_plays(
        hand,
        confidants=(ActiveConfidant(9), ActiveConfidant(19)),
        context=PlayContext(hand_levels={"Flush": 2}),
        target_score=5000,
        top_k=3,
    )
    assert len(recs) == 3
    best = recs[0]
    assert best.result.hand_name == "Flush"
    assert best.clears_target is True
    assert best.result.total_score > recs[1].result.total_score


def test_recommend_plays_preserves_sacrifice_cards_when_clearing_target() -> None:
    hand = (
        Card.from_deck_key("Rose-A"),
        Card.from_deck_key("Moon-A"),
        Card.from_deck_key("Feather-K", insignia=InsigniaType.SACRIFICE),
        Card.from_deck_key("Snowflake-K", insignia=InsigniaType.SACRIFICE),
    )
    # One Pair of Aces: 30 + 11 + 11 = 52 x 2 = 104 >= 100 without risking Sacrifice break!
    recs = recommend_plays(hand, target_score=100, top_k=3, preserve_sacrifice_when_clearing=True)
    assert recs[0].clears_target is True
    assert recs[0].sacrifice_cards_played == 0


def test_select_game_window_prefers_unreal_and_excludes_browser() -> None:
    windows = [
        WindowInfo(
            hwnd=1,
            title="Silver Palace Mini-games | Hideout Guides - Chrome",
            class_name="Chrome_WidgetWin_1",
            pid=100,
            client_left=0,
            client_top=0,
            client_width=2560,
            client_height=1390,
            window_left=0,
            window_top=0,
            window_width=2560,
            window_height=1390,
            is_minimized=False,
        ),
        WindowInfo(
            hwnd=2,
            title="SilverPalace  ",
            class_name="UnrealWindow",
            pid=200,
            client_left=0,
            client_top=0,
            client_width=2560,
            client_height=1440,
            window_left=0,
            window_top=0,
            window_width=2560,
            window_height=1440,
            is_minimized=False,
        ),
    ]
    chosen = select_game_window(windows)
    assert chosen is not None
    assert chosen.hwnd == 2
    assert chosen.class_name == "UnrealWindow"
