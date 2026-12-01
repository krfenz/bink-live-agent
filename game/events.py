"""从状态差分里提取游戏事件（给吐槽通道用）。

事件是「触发式」的：只有受伤、拾取、击败、死亡这类明确变化才产生事件，
避免每秒调用 LLM。事件与决策通道完全独立。
"""

from __future__ import annotations

from dataclasses import dataclass

from game.state import GameState


@dataclass
class GameEvent:
    kind: str          # damage / death / pickup / kill / levelup / other
    detail: str = ""


def _get(state: dict, path: list[str], default=None):
    cur = state
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _health(state: dict):
    for path in (["player", "health"], ["health"], ["hp"], ["player", "hp"]):
        v = _get(state, path)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def _count(state: dict, paths: list[list[str]]) -> int | None:
    for path in paths:
        v = _get(state, path)
        if isinstance(v, list):
            return len(v)
        if isinstance(v, (int, float)):
            return int(v)
    return None


def detect_events(prev: GameState | None, cur: GameState) -> list[GameEvent]:
    if prev is None:
        return []
    events: list[GameEvent] = []
    old, new = prev.raw, cur.raw

    h_old, h_new = _health(old), _health(new)
    if h_old is not None and h_new is not None:
        if h_new <= 0 < h_old:
            events.append(GameEvent("death", "角色死亡"))
        elif h_new < h_old:
            events.append(GameEvent("damage", f"生命 {h_old:.0f} -> {h_new:.0f}"))

    for name, paths in (
        ("pickup", [["nearby_items"], ["inventory"], ["items"]]),
        ("kill", [["nearby_enemies"], ["enemies"], ["monsters"]]),
    ):
        c_old = _count(old, paths)
        c_new = _count(new, paths)
        if c_old is not None and c_new is not None:
            if name == "pickup" and c_new > c_old:
                events.append(GameEvent("pickup", f"物品 {c_old} -> {c_new}"))
            if name == "kill" and c_new < c_old:
                events.append(GameEvent("kill", f"敌人 {c_old} -> {c_new}"))

    return events
