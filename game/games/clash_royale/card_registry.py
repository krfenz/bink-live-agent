"""卡牌注册表：把「卡牌 id ↔ 花费/角色/类型/召唤单位」统一成一处。

数据源：移植的 crbot 命名空间（111 张卡，含 cost / units / id），叠加本项目的
角色与中文别名，再用 **KataCR 移植数据**（:mod:`katacr_data`）补齐 crbot 缺的卡
（进化卡 ``_ev1`` / ``mini_pekka``）与权威花费。提供**双向映射**，供「对手单位 → 卡牌」
识别与策略使用。
"""

from __future__ import annotations

from dataclasses import dataclass

from . import katacr_data as katacr
from .constants import CARD_COSTS, CARD_ROLES
from .lessons import CARD_ALIASES
from .vision.crbot.namespaces.cards import Card, Cards
from .vision.crbot.namespaces.units import Unit, UnitCategory, Units

#: bink 进化卡后缀（KataCR 用 ``-evolution``，已规范化成 ``_ev1``）。
_EVO_SUFFIX = "_ev1"

#: 不能打空中单位的小法术（其余法术按「能打空」处理）
NON_AIR_SPELLS = {"the_log", "earthquake", "barbarian_barrel", "tornado",
                  "clone", "mirror", "rage"}


@dataclass(frozen=True)
class CardInfo:
    id: str
    name_cn: str
    cost: int
    role: str          # win_condition / tank / mini_tank / swarm / building / support /
                       # big_spell / small_spell / cycle / unknown
    kind: str          # troop / spell / building
    spawn_units: tuple[str, ...]
    target_anywhere: bool

    @property
    def is_spell(self) -> bool:
        return self.kind == "spell"

    @property
    def is_building(self) -> bool:
        return self.kind == "building"


class CardRegistry:
    def __init__(self):
        self._cards: dict[str, CardInfo] = {}
        self._unit_to_cards: dict[str, list[str]] = {}
        self._unit_target: dict[str, str] = {}
        self._unit_transport: dict[str, str] = {}
        self._build()

    def _build(self) -> None:
        for unit in vars(Units).values():
            if isinstance(unit, Unit):
                self._unit_target[unit.name] = str(unit.target)
                self._unit_transport[unit.name] = str(unit.transport)
        for card in vars(Cards).values():
            if not isinstance(card, Card) or card.name == "blank":
                continue
            info = self._make(card)
            self._cards[card.name] = info
            for unit in card.units:
                self._unit_to_cards.setdefault(unit.name, []).append(card.name)
        self._add_katacr_gaps()
        self._merge_katacr_unit2cards()

    def _add_katacr_gaps(self) -> None:
        """补齐 crbot 缺、但 KataCR 有的卡（主要是进化卡 ``_ev1``）。"""
        for name in katacr.CARD_COSTS:
            if name in self._cards:
                continue
            base = name[: -len(_EVO_SUFFIX)] if name.endswith(_EVO_SUFFIX) else ""
            src = self._cards.get(base)
            cost = int(CARD_COSTS.get(name) or katacr.CARD_COSTS.get(name) or 4)
            role = CARD_ROLES.get(name) or (src.role if src else "unknown")
            name_cn = (CARD_ALIASES.get(name) or [name])[0]
            if src is not None:
                # 进化卡与基础卡同召唤单位/同类型，只花费/名字不同。
                self._cards[name] = CardInfo(
                    id=name, name_cn=name_cn, cost=cost,
                    role=role, kind=src.kind, spawn_units=src.spawn_units,
                    target_anywhere=src.target_anywhere,
                )
                for unit in src.spawn_units:
                    self._unit_to_cards.setdefault(unit, []).append(name)
            else:
                kind = "spell" if name in katacr.SPELL_UNITS else "troop"
                self._cards[name] = CardInfo(
                    id=name, name_cn=name_cn, cost=cost,
                    role=role, kind=kind, spawn_units=(), target_anywhere=kind == "spell",
                )

    def _merge_katacr_unit2cards(self) -> None:
        """把 KataCR 的「单位 -> 卡牌」多对一映射并入（只收已知卡）。"""
        for unit, cards in katacr.UNIT2CARDS.items():
            bucket = self._unit_to_cards.setdefault(unit, [])
            for c in cards:
                if c in self._cards and c not in bucket:
                    bucket.append(c)

    def _make(self, card: Card) -> CardInfo:
        units = tuple(u.name for u in card.units)
        # target_anywhere=True 就是法术（即使会召唤单位，如墓园/哥布林飞桶）。
        if card.target_anywhere:
            kind = "spell"
        elif units and card.units[0].category == UnitCategory.BUILDING:
            kind = "building"
        else:
            kind = "troop"
        aliases = CARD_ALIASES.get(card.name) or [card.name]
        return CardInfo(
            id=card.name,
            name_cn=aliases[0],
            cost=int(CARD_COSTS.get(card.name) or katacr.CARD_COSTS.get(card.name) or card.cost),
            role=CARD_ROLES.get(card.name, "unknown"),
            kind=kind,
            spawn_units=units,
            target_anywhere=bool(card.target_anywhere),
        )

    # ------------------------------------------------------------------ 查询
    def get(self, card: str) -> CardInfo | None:
        return self._cards.get(card)

    def __contains__(self, card: str) -> bool:
        return card in self._cards

    def cost(self, card: str) -> int:
        info = self._cards.get(card)
        return info.cost if info else 4

    def role(self, card: str) -> str:
        info = self._cards.get(card)
        return info.role if info else "unknown"

    def name_cn(self, card: str) -> str:
        info = self._cards.get(card)
        return info.name_cn if info else card

    def cards_of_unit(self, unit: str) -> tuple[str, ...]:
        """某单位可能来自哪些卡（多对一，如 barbarian 来自 barbarians/hut/barrel）。"""
        return tuple(self._unit_to_cards.get(unit, ()))

    def units_of(self, card: str) -> tuple[str, ...]:
        info = self._cards.get(card)
        return info.spawn_units if info else ()

    # ------------------------------------------------------------------ 对空
    def unit_can_hit_air(self, unit: str) -> bool:
        return self._unit_target.get(unit) in ("air", "all")

    def unit_is_air(self, unit: str) -> bool:
        if unit in self._unit_transport:
            return self._unit_transport[unit] == "air"
        return katacr.is_air(unit)

    def card_can_hit_air(self, card: str) -> bool:
        info = self._cards.get(card)
        if info is None:
            return False
        if info.is_spell:
            return card not in NON_AIR_SPELLS
        return any(self.unit_can_hit_air(u) for u in info.spawn_units)

    def pool(self) -> list[str]:
        return sorted(self._cards)

    def all(self) -> list[CardInfo]:
        return list(self._cards.values())


#: 全局单例（只读，构建一次）。
registry = CardRegistry()
