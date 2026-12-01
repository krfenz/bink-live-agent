"""皇室战争：卡牌角色、状态归一化、战术解析。

> **P0 重构**：常量（``CARD_ROLES`` / ``CARD_COSTS`` / ``DEFENSE_PRIORITY`` / ``role_of`` /
> ``cost_of``）已迁到 :mod:`constants`；``normalize`` 已迁到 :mod:`state_schema`。
> 本模块现在只做 re-export + 战术解析（``resolve_tactic``），后续会整体迁到 ``decision/actions.py``。

决策树只输出**高层战术**（defend / counter_push / spell_value / cycle / wait），
具体「放哪张牌、放哪个位置」由 :func:`resolve_tactic` 依据当前手牌和战场算出来。

坐标系：竞技场归一化 ``x,y ∈ [0,1]``，``y`` 向下增大。
``y<0.5`` 是敌方半场，``y>0.5`` 是我方半场；左路 ``x≈0.25``，右路 ``x≈0.75``。
"""

from __future__ import annotations

from .constants import (
    CARD_COSTS,
    CARD_ROLES,
    DEFENSE_PRIORITY,
    cost_of,
    role_of,
)
from .state_schema import normalize

__all__ = [
    "CARD_ROLES", "CARD_COSTS", "DEFENSE_PRIORITY",
    "role_of", "cost_of", "normalize", "resolve_tactic",
]


def _lane_of(x: float) -> str:
    return "left" if x < 0.5 else "right"


# ------------------------------------------------------------------ 战术解析
def _first_role_in_hand(hand: list[str], roles: dict, wanted: list[str],
                        afford=None) -> tuple[str, int] | None:
    """按 ``wanted`` 的优先级挑牌，而不是按手牌顺序。afford 用于过滤圣水不够的牌。"""
    for role in wanted:
        for idx, card in enumerate(hand):
            if role_of(card, roles) == role and (afford is None or afford(card)):
                return card, idx
    return None


def _cheapest_in_hand(hand: list[str], costs: dict, afford=None) -> tuple[str, int] | None:
    if not hand:
        return None
    idxs = [i for i in range(len(hand)) if afford is None or afford(hand[i])]
    if not idxs:
        return None
    idx = min(idxs, key=lambda i: cost_of(hand[i], costs))
    return hand[idx], idx


def _cluster_point(en_units: list[dict]) -> tuple[float, float] | None:
    pts = [(u.get("x"), u.get("y")) for u in en_units
           if isinstance(u, dict) and isinstance(u.get("x"), (int, float))
           and isinstance(u.get("y"), (int, float))]
    if not pts:
        return None
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def resolve_tactic(tactic: dict, state: dict, roles: dict | None = None,
                   costs: dict | None = None) -> dict | None:
    """把高层战术变成具体部署 ``{"action":"deploy","card","slot","x","y"}``。"""
    name = (tactic or {}).get("action")
    hand = list(state.get("hand") or [])
    if not hand or name in (None, "wait"):
        return None

    # 圣水不够的牌不能出（避免 0.8s 硬刷同一张把圣水浪费掉）。
    elixir = state.get("elixir")

    def afford(card):
        if not card or card in ("unknown", "blank"):
            return False
        if elixir is None:
            return True
        return cost_of(card, costs or {}) <= elixir

    def deploy(card, slot, x, y):
        return {"action": "deploy", "card": card, "slot": slot,
                "x": round(float(x), 3), "y": round(float(y), 3)}

    if name == "defend":
        pick = None
        # 敌方有空中单位时，优先出「能打空」的防守牌。
        if state.get("en_has_air"):
            from .card_registry import registry

            for role in DEFENSE_PRIORITY:
                for idx, card in enumerate(hand):
                    if role_of(card, roles) == role and afford(card) \
                            and registry.card_can_hit_air(card):
                        pick = (card, idx)
                        break
                if pick is not None:
                    break
            if pick is None:  # 常规防守位里没有对空牌，就全手牌找一张对空牌
                for idx, card in enumerate(hand):
                    if afford(card) and registry.card_can_hit_air(card):
                        pick = (card, idx)
                        break
        if pick is None:
            pick = _first_role_in_hand(hand, roles or {}, DEFENSE_PRIORITY, afford)
        if pick is None:
            return None
        card, slot = pick
        lane = state.get("threat_lane", "right")
        x = 0.20 if lane == "left" else 0.80
        return deploy(card, slot, x, 0.70)          # 塔前一点

    if name == "counter_push":
        pick = _first_role_in_hand(hand, roles or {}, ["win_condition", "tank", "mini_tank"], afford)
        if pick is None:
            return None
        card, slot = pick
        # 优先推敌方塔血较低的一路（已破的塔=0 要算作最弱，而不是当成缺失）。
        towers = state.get("towers") or {}

        def hp(key):
            v = towers.get(key)
            return v if isinstance(v, (int, float)) else 9999

        lane = "left" if hp("en_left") <= hp("en_right") else "right"
        x = 0.17 if lane == "left" else 0.78
        return deploy(card, slot, x, 0.56)          # 桥头（我方一侧）

    if name == "spell_value":
        point = _cluster_point(state.get("en_units") or [])
        pick = _first_role_in_hand(hand, roles or {}, ["big_spell", "small_spell"], afford)
        if pick is None or point is None:
            return None
        card, slot = pick
        return deploy(card, slot, point[0], point[1])

    if name == "cycle":
        pick = _cheapest_in_hand(hand, costs or {}, afford)
        if pick is None:
            return None
        card, slot = pick
        return deploy(card, slot, 0.5, 0.95)        # 国王塔后过牌

    return None
