"""皇室战争事件检测（给吐槽通道用，与决策完全独立）。"""

from __future__ import annotations

from game.events import GameEvent
from game.outcome import MatchResult
from game.state import GameState

_MY_TOWERS = [("my_king", "国王塔"), ("my_left", "左塔"), ("my_right", "右塔")]
_EN_TOWERS = [("en_king", "敌方国王塔"), ("en_left", "敌方左塔"), ("en_right", "敌方右塔")]

_ENEMY_TEAMS = {"enemy", "en", "opp", "opponent", "them"}


def _enemy_count(raw) -> int:
    """StateV2 只有合并的 ``units``（带 ``team``），``en_units`` 只在 normalize 后才出现。

    事件检测读的是**原始 raw**，所以这里直接从 ``units`` 里数敌方单位，否则
    ``enemy_push`` 永远不触发。
    """
    if not isinstance(raw, dict):
        return 0
    en = raw.get("en_units")
    if isinstance(en, list):
        return len(en)
    units = raw.get("units") or []
    return sum(1 for u in units if isinstance(u, dict)
               and str(u.get("team", "")).lower() in _ENEMY_TEAMS)


def detect_cr_events(prev: GameState | None, cur: GameState) -> list[GameEvent]:
    if prev is None:
        return []
    events: list[GameEvent] = []
    pt = prev.raw.get("towers") or {}
    ct = cur.raw.get("towers") or {}

    for key, label in _MY_TOWERS:
        a, b = pt.get(key), ct.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b < a:
            events.append(GameEvent("damage", f"{label} {int(a)}->{int(b)}"))
    for key, label in _EN_TOWERS:
        a, b = pt.get(key), ct.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b < a:
            events.append(GameEvent("tower_damage", f"{label} {int(a)}->{int(b)}"))

    elixir = cur.raw.get("elixir")
    if isinstance(elixir, (int, float)) and elixir >= 9.5:
        events.append(GameEvent("elixir_full", "圣水将满"))

    en_now = _enemy_count(cur.raw)
    en_prev = _enemy_count(prev.raw)
    if en_now - en_prev >= 2:
        events.append(GameEvent("enemy_push", f"敌方推进 {en_now} 个单位"))

    return events


def _destroyed(towers: dict, keys: list[str]) -> int:
    return sum(1 for k in keys if isinstance(towers.get(k), (int, float)) and towers[k] <= 0)


def infer_match_result(state: GameState | None) -> MatchResult | None:
    """结果屏出现时，用塔数（皇冠）粗略判断胜负。

    很多 extractor 拿不到国王塔血，但结果屏是「对局确实结束了」的可靠信号；
    这里用被摧毁的塔数（我方 vs 敌方）推断 win/loss/draw。
    """
    if state is None or not isinstance(state.raw, dict):
        return None
    towers = state.raw.get("towers") or {}
    if not towers:
        return None
    my_keys = ["my_king", "my_left", "my_right"]
    en_keys = ["en_king", "en_left", "en_right"]
    my_down = _destroyed(towers, my_keys)
    en_down = _destroyed(towers, en_keys)
    if en_down > my_down:
        result = "win"
    elif my_down > en_down:
        result = "loss"
    else:
        result = "draw"
    return MatchResult(result, my_towers=3 - my_down, en_towers=3 - en_down)


def detect_cr_match_end(prev: GameState | None, cur: GameState) -> MatchResult | None:
    """国王塔被打掉即判定一局结束（胜负）。"""
    if prev is None:
        return None
    pt = prev.raw.get("towers") or {}
    ct = cur.raw.get("towers") or {}
    my_keys = ["my_king", "my_left", "my_right"]
    en_keys = ["en_king", "en_left", "en_right"]

    en_prev, en_now = pt.get("en_king"), ct.get("en_king")
    if isinstance(en_prev, (int, float)) and isinstance(en_now, (int, float)) and en_now <= 0 < en_prev:
        return MatchResult("win", my_towers=3 - _destroyed(ct, my_keys), en_towers=0)

    my_prev, my_now = pt.get("my_king"), ct.get("my_king")
    if isinstance(my_prev, (int, float)) and isinstance(my_now, (int, float)) and my_now <= 0 < my_prev:
        return MatchResult("loss", my_towers=0, en_towers=3 - _destroyed(ct, en_keys))

    return None
