"""Loader for the bundled Scarlet Gambit dataset."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .models import (
    Confidant,
    Edition,
    Hall,
    HandDefinition,
    Insignia,
    Lager,
    PlayerCharacter,
    RuleSection,
    RulesConfig,
    ScarletGambitDataset,
    ShopPack,
    SuitInfo,
    WaxSeal,
)

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "scarlet_gambit.json"
_PACK_NAMES = ("Confidant pack", "Lager pack", "Wax Seal pack")


def _parse_dataset(payload: dict) -> ScarletGambitDataset:
    g = payload["gambit"]
    rn = g["rules_n"]
    rarities = tuple(g["rarity"])

    rules_config = RulesConfig(
        initial_hands=int(rn["InitialHands"]),
        initial_discards=int(rn["InitialDiscards"]),
        hand_limit=int(rn["HandLimit"]),
        max_confidant_slots=int(rn["MaxJokerSlots"]),
        max_consumable_slots=int(rn["MaxConsumableSlots"]),
        initial_insider_info=int(rn["InitialMoney"]),
        shop_refresh_cost=int(rn["ShopRefreshCost"]),
        shop_refresh_cost_add=int(rn["ShopRefreshCostAdd"]),
        left_hands_reward=int(rn["LeftHandsReward"]),
        sacrifice_break_chance_pct=int(rn["GlassCardBreakChance"]),
    )

    rules = tuple(
        RuleSection(title=sec["title"], bullets=tuple(sec["bullets"]))
        for sec in g["rules"]
    )
    suits = tuple(SuitInfo(name=s["name"], img=s["img"]) for s in g["suits"])
    hands = tuple(
        HandDefinition(
            hand_type=int(h["type"]),
            name=h["name"],
            desc=h["desc"],
            cards=int(h["cards"]),
            chips=int(h["chips"]),
            mult=int(h["mult"]),
            growth_chips=int(h["gChips"]),
            growth_mult=int(h["gMult"]),
            img=h["img"],
        )
        for h in g["hands"]
    )
    confidants = tuple(
        Confidant(
            id=int(c["id"]),
            name=c.get("name") or "",
            rarity=int(c["rarity"]),
            rarity_name=rarities[int(c["rarity"]) - 1],
            buy=int(c["buy"]),
            buy_max=int(c["buyMax"]),
            sell=int(c["sell"]),
            text=c.get("text") or "",
            invite=bool(c["invite"]),
            odds=float(c["odds"]),
            img=c.get("img") or "",
        )
        for c in g["confidants"]
    )
    lagers = tuple(
        Lager(
            name=item.get("name") or "",
            hand=item["hand"],
            buy=int(item["buy"]),
            sell=int(item["sell"]),
            text=item.get("text") or "",
            img=item.get("img") or "",
        )
        for item in g["lagers"]
    )
    seals = tuple(
        WaxSeal(
            id=int(s["id"]),
            name=s.get("name") or "",
            buy=int(s["buy"]),
            sell=int(s["sell"]),
            text=s.get("text") or "",
            img=s.get("img") or "",
        )
        for s in g["seals"]
    )
    insignias = tuple(
        Insignia(
            name=ins.get("name") or "",
            text=ins.get("text") or "",
            img=ins.get("img") or "",
        )
        for ins in g["insignias"]
    )
    editions = tuple(Edition(name=ed["name"], text=ed["text"]) for ed in g["editions"])

    pack_art = g.get("packArt", [])
    packs = tuple(
        ShopPack(
            name=_PACK_NAMES[idx] if idx < len(_PACK_NAMES) else f"Pack {idx + 1}",
            price=int(p["price"]),
            shows=int(p["shows"]),
            keep=int(p["keep"]),
            art=pack_art[idx] if idx < len(pack_art) else "",
        )
        for idx, p in enumerate(g["packs"])
    )
    players = tuple(
        PlayerCharacter(
            id=int(p["id"]),
            slug=p["char"],
            intel_level=int(p["intel"]),
            back=p["back"],
            portrait=p["portrait"],
            art=p["art"],
            stage=p["stage"],
        )
        for p in g["players"]
    )
    halls = tuple(
        Hall(
            id=int(h["id"]),
            player_id=int(h["player"]),
            name=h["name"],
            goals=tuple(int(goal) for goal in h["goals"]),
            finale_round=int(h["finale"]) if h["finale"] is not None else None,
            rewards=tuple((int(r[0]), int(r[1])) for r in h["reward"]),
            chamber=bool(h["chamber"]),
        )
        for h in g["halls"]
    )

    return ScarletGambitDataset(
        source_url=payload["source_url"],
        source_version=str(payload["source_version"]),
        fetched_at=payload["fetched_at"],
        name=g["name"],
        intro=g["intro"],
        free_time_cost=int(g["free"]),
        rules=rules,
        rules_config=rules_config,
        rarities=rarities,
        suits=suits,
        deck_images=dict(g["deck"]),
        hands=hands,
        confidants=confidants,
        lagers=lagers,
        seals=seals,
        insignias=insignias,
        editions=editions,
        packs=packs,
        players=players,
        halls=halls,
    )


@lru_cache(maxsize=4)
def _load_cached(resolved_path: str) -> ScarletGambitDataset:
    raw = json.loads(Path(resolved_path).read_text(encoding="utf-8"))
    return _parse_dataset(raw)


def load_dataset(path: str | Path | None = None) -> ScarletGambitDataset:
    target = Path(path) if path is not None else DEFAULT_DATASET_PATH
    return _load_cached(str(target.resolve()))
