"""Core card, rank, suit, insignia, edition, and partition types."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum


class Suit(str, Enum):
    ROSE = "Rose"
    FEATHER = "Feather"
    SNOWFLAKE = "Snowflake"
    MOON = "Moon"


class Rank(IntEnum):
    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    JACK = 11
    QUEEN = 12
    KING = 13
    ACE = 14

    @property
    def label(self) -> str:
        return _RANK_TO_LABEL[self]

    @property
    def base_chips(self) -> int:
        if self is Rank.ACE:
            return 11
        if self in (Rank.JACK, Rank.QUEEN, Rank.KING):
            return 10
        return int(self)

    @property
    def is_face(self) -> bool:
        return self in (Rank.JACK, Rank.QUEEN, Rank.KING)

    @property
    def is_odd(self) -> bool:
        # Matches Hideout Guides text: Odd-ranked cards (A, 9, 7, 5, and 3)
        return self in (Rank.ACE, Rank.NINE, Rank.SEVEN, Rank.FIVE, Rank.THREE)

    @property
    def is_even(self) -> bool:
        # Matches Hideout Guides text: Even-ranked cards (10, 8, 6, 4, and 2)
        return self in (Rank.TEN, Rank.EIGHT, Rank.SIX, Rank.FOUR, Rank.TWO)

    @classmethod
    def from_label(cls, label: str) -> Rank:
        key = label.strip().upper()
        if key not in _LABEL_TO_RANK:
            raise ValueError(f"Unknown rank label: {label!r}")
        return _LABEL_TO_RANK[key]


_RANK_TO_LABEL: dict[Rank, str] = {
    Rank.TWO: "2",
    Rank.THREE: "3",
    Rank.FOUR: "4",
    Rank.FIVE: "5",
    Rank.SIX: "6",
    Rank.SEVEN: "7",
    Rank.EIGHT: "8",
    Rank.NINE: "9",
    Rank.TEN: "10",
    Rank.JACK: "J",
    Rank.QUEEN: "Q",
    Rank.KING: "K",
    Rank.ACE: "A",
}
_LABEL_TO_RANK: dict[str, Rank] = {v: k for k, v in _RANK_TO_LABEL.items()}


class InsigniaType(str, Enum):
    SEIZE = "Seize"
    BELLOW = "Bellow"
    MORPH = "Morph"
    SACRIFICE = "Sacrifice"
    LURK = "Lurk"
    BIND = "Bind"
    OPPORTUNE_MOMENT = "Opportune Moment"
    CHAOS = "Chaos"


class EditionType(str, Enum):
    FEAR = "Fear"
    CUNNING = "Cunning"
    DELIGHT = "Delight"
    FERVOUR = "Fervour"
    FATE = "Fate"


_ALLIANCE_GROUPS: dict[Suit, frozenset[Suit]] = {
    Suit.SNOWFLAKE: frozenset({Suit.SNOWFLAKE, Suit.ROSE}),
    Suit.ROSE: frozenset({Suit.SNOWFLAKE, Suit.ROSE}),
    Suit.MOON: frozenset({Suit.MOON, Suit.FEATHER}),
    Suit.FEATHER: frozenset({Suit.MOON, Suit.FEATHER}),
}


@dataclass(frozen=True)
class Card:
    rank: Rank
    suit: Suit
    insignia: InsigniaType | None = None
    edition: EditionType | None = None
    bonus_chips: int = 0

    @property
    def deck_key(self) -> str:
        if self.is_chaos:
            return "Chaos"
        return f"{self.suit.value}-{self.rank.label}"

    @property
    def is_chaos(self) -> bool:
        return self.insignia is InsigniaType.CHAOS

    @property
    def card_chips(self) -> int:
        if self.is_chaos:
            return 50 + self.bonus_chips
        return self.rank.base_chips + self.bonus_chips

    def matches_suit(self, target: Suit, *, alliance: bool = False) -> bool:
        if self.is_chaos:
            return False
        if self.insignia is InsigniaType.MORPH:
            return True
        if alliance:
            return target in _ALLIANCE_GROUPS[self.suit]
        return self.suit is target

    def is_face_card(self, *, ensemble: bool = False) -> bool:
        if self.is_chaos:
            return False
        return ensemble or self.rank.is_face

    @classmethod
    def from_deck_key(
        cls,
        key: str,
        *,
        insignia: InsigniaType | None = None,
        edition: EditionType | None = None,
        bonus_chips: int = 0,
    ) -> Card:
        if key.strip().lower() == "chaos":
            return cls(
                rank=Rank.TWO,
                suit=Suit.ROSE,
                insignia=InsigniaType.CHAOS,
                edition=edition,
                bonus_chips=bonus_chips,
            )
        suit_str, rank_str = key.split("-", 1)
        return cls(
            rank=Rank.from_label(rank_str),
            suit=Suit(suit_str),
            insignia=insignia,
            edition=edition,
            bonus_chips=bonus_chips,
        )


@dataclass(frozen=True)
class ActiveConfidant:
    """An owned Confidant in slot order with optional edition and scaling state."""

    confidant_id: int
    edition: EditionType | None = None
    stack_count: float = 0.0


@dataclass(frozen=True)
class HandPartition:
    """Separates scoring played cards, unscored played cards, and cards held in hand."""

    scoring_cards: tuple[Card, ...]
    unscored_played_cards: tuple[Card, ...]
    held_cards: tuple[Card, ...]

    @property
    def played_cards(self) -> tuple[Card, ...]:
        return self.scoring_cards + self.unscored_played_cards


def standard_deck() -> tuple[Card, ...]:
    """Build the standard 52-card Scarlet Vine deck."""
    return tuple(
        Card(rank=rank, suit=suit)
        for suit in (Suit.ROSE, Suit.FEATHER, Suit.SNOWFLAKE, Suit.MOON)
        for rank in (
            Rank.ACE,
            Rank.KING,
            Rank.QUEEN,
            Rank.JACK,
            Rank.TEN,
            Rank.NINE,
            Rank.EIGHT,
            Rank.SEVEN,
            Rank.SIX,
            Rank.FIVE,
            Rank.FOUR,
            Rank.THREE,
            Rank.TWO,
        )
    )
