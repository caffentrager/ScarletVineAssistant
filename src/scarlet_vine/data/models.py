"""Dataclass definitions matching the Hideout Guides Scarlet Gambit dataset."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RuleSection:
    title: str
    bullets: tuple[str, ...]


@dataclass(frozen=True)
class RulesConfig:
    initial_hands: int
    initial_discards: int
    hand_limit: int
    max_confidant_slots: int
    max_consumable_slots: int
    initial_insider_info: int
    shop_refresh_cost: int
    shop_refresh_cost_add: int
    left_hands_reward: int
    sacrifice_break_chance_pct: int


@dataclass(frozen=True)
class SuitInfo:
    name: str
    img: str


@dataclass(frozen=True)
class HandDefinition:
    hand_type: int
    name: str
    desc: str
    cards: int
    chips: int
    mult: int
    growth_chips: int
    growth_mult: int
    img: str

    def values_at_level(self, level: int) -> tuple[int, int]:
        if level < 1:
            raise ValueError(f"Hand level must be >= 1, got {level}")
        extra = level - 1
        return (
            self.chips + extra * self.growth_chips,
            self.mult + extra * self.growth_mult,
        )


@dataclass(frozen=True)
class Confidant:
    id: int
    name: str
    rarity: int
    rarity_name: str
    buy: int
    buy_max: int
    sell: int
    text: str
    invite: bool
    odds: float
    img: str

    @property
    def is_unnamed(self) -> bool:
        return not self.name.strip()

    @property
    def has_placeholder_value(self) -> bool:
        return any(tok in self.text for tok in ("×X", "+X", "X%", " X "))


@dataclass(frozen=True)
class Lager:
    name: str
    hand: str
    buy: int
    sell: int
    text: str
    img: str


@dataclass(frozen=True)
class WaxSeal:
    id: int
    name: str
    buy: int
    sell: int
    text: str
    img: str

    @property
    def is_unnamed(self) -> bool:
        return not self.name.strip()

    @property
    def has_placeholder_value(self) -> bool:
        return " X" in self.text or "X." in self.text or "X%" in self.text


@dataclass(frozen=True)
class Insignia:
    name: str
    text: str
    img: str

    @property
    def has_placeholder_value(self) -> bool:
        return "X%" in self.text or " X " in self.text


@dataclass(frozen=True)
class Edition:
    name: str
    text: str


@dataclass(frozen=True)
class ShopPack:
    name: str
    price: int
    shows: int
    keep: int
    art: str


@dataclass(frozen=True)
class PlayerCharacter:
    id: int
    slug: str
    intel_level: int
    back: str
    portrait: str
    art: str
    stage: str


@dataclass(frozen=True)
class Hall:
    id: int
    player_id: int
    name: str
    goals: tuple[int, ...]
    finale_round: int | None
    rewards: tuple[tuple[int, int], ...]
    chamber: bool


@dataclass(frozen=True)
class ScarletGambitDataset:
    source_url: str
    source_version: str
    fetched_at: str
    name: str
    intro: str
    free_time_cost: int
    rules: tuple[RuleSection, ...]
    rules_config: RulesConfig
    rarities: tuple[str, ...]
    suits: tuple[SuitInfo, ...]
    deck_images: dict[str, str]
    hands: tuple[HandDefinition, ...]
    confidants: tuple[Confidant, ...]
    lagers: tuple[Lager, ...]
    seals: tuple[WaxSeal, ...]
    insignias: tuple[Insignia, ...]
    editions: tuple[Edition, ...]
    packs: tuple[ShopPack, ...]
    players: tuple[PlayerCharacter, ...]
    halls: tuple[Hall, ...]

    def hand_by_name(self, name: str) -> HandDefinition:
        for hand in self.hands:
            if hand.name == name:
                return hand
        raise KeyError(f"Unknown hand name: {name!r}")

    def hand_by_type(self, hand_type: int) -> HandDefinition:
        for hand in self.hands:
            if hand.hand_type == hand_type:
                return hand
        raise KeyError(f"Unknown hand type: {hand_type!r}")

    def confidant_by_id(self, confidant_id: int) -> Confidant:
        for item in self.confidants:
            if item.id == confidant_id:
                return item
        raise KeyError(f"Unknown confidant id: {confidant_id!r}")

    def confidant_by_name(self, name: str) -> Confidant:
        for item in self.confidants:
            if item.name == name:
                return item
        raise KeyError(f"Unknown confidant name: {name!r}")

    def hall_by_id(self, hall_id: int) -> Hall:
        for hall in self.halls:
            if hall.id == hall_id:
                return hall
        raise KeyError(f"Unknown hall id: {hall_id!r}")

    def halls_for_player(self, player_id: int) -> tuple[Hall, ...]:
        return tuple(h for h in self.halls if h.player_id == player_id)
