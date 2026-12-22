"""Integrity tests for the bundled Hideout Guides Scarlet Gambit dataset."""

from __future__ import annotations

from scarlet_vine.data import load_dataset
from scarlet_vine.rules import standard_deck


def test_dataset_counts_and_version() -> None:
    ds = load_dataset()
    assert ds.source_version == "1.0.0.17"
    assert ds.name == "Scarlet Gambit"
    assert len(ds.suits) == 4
    assert len(ds.deck_images) == 52
    assert len(ds.hands) == 9
    assert len(ds.confidants) == 72
    assert len(ds.lagers) == 9
    assert len(ds.seals) == 18
    assert len(ds.insignias) == 8
    assert len(ds.editions) == 5
    assert len(ds.packs) == 3
    assert len(ds.players) == 6
    assert len(ds.halls) == 23


def test_rules_config_matches_hideout_rules_n() -> None:
    cfg = load_dataset().rules_config
    assert cfg.initial_hands == 4
    assert cfg.initial_discards == 4
    assert cfg.hand_limit == 8
    assert cfg.max_confidant_slots == 5
    assert cfg.max_consumable_slots == 2
    assert cfg.initial_insider_info == 5
    assert cfg.shop_refresh_cost == 4
    assert cfg.shop_refresh_cost_add == 1
    assert cfg.left_hands_reward == 1
    assert cfg.sacrifice_break_chance_pct == 25


def test_standard_deck_matches_deck_image_keys() -> None:
    ds = load_dataset()
    deck_keys = {card.deck_key for card in standard_deck()}
    assert len(deck_keys) == 52
    assert deck_keys == set(ds.deck_images.keys())


def test_lagers_cover_every_hand_and_growth_values() -> None:
    ds = load_dataset()
    lager_hands = {lager.hand for lager in ds.lagers}
    hand_names = {hand.name for hand in ds.hands}
    assert lager_hands == hand_names

    # Spot-check Lv.1 vs Lv.3 growth calculations from Hideout data.
    sf = ds.hand_by_name("Straight Flush")
    assert sf.values_at_level(1) == (100, 10)
    assert sf.values_at_level(3) == (180, 20)

    pair = ds.hand_by_name("One Pair")
    assert pair.values_at_level(1) == (30, 2)
    assert pair.values_at_level(4) == (75, 8)


def test_upstream_placeholders_and_unnamed_entries_are_flagged() -> None:
    ds = load_dataset()
    unnamed_confidants = [c.id for c in ds.confidants if c.is_unnamed]
    assert unnamed_confidants == list(range(60, 73))

    placeholder_confidants = [c.id for c in ds.confidants if c.has_placeholder_value]
    assert placeholder_confidants == [16, 26, 27, 35, 41, 46]

    unnamed_seals = [s.id for s in ds.seals if s.is_unnamed]
    assert unnamed_seals == [17, 18]
    assert ds.seals[3].id == 4 and ds.seals[3].has_placeholder_value

    opportune = next(i for i in ds.insignias if i.name == "Opportune Moment")
    assert opportune.has_placeholder_value

    # Every normalized text/name/img field is a str (never None).
    for c in ds.confidants:
        assert isinstance(c.name, str) and isinstance(c.text, str) and isinstance(c.img, str)
    for s in ds.seals:
        assert isinstance(s.name, str) and isinstance(s.text, str) and isinstance(s.img, str)
    for ins in ds.insignias:
        assert isinstance(ins.name, str) and isinstance(ins.text, str) and isinstance(ins.img, str)
