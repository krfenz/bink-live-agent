"""皇室战争状态契约（StateV2）+ 兼容适配器。

设计目标（借鉴 KataCR 的 ``build_feature``）：**感知层与决策层之间只传一份规范化状态**，
决策层永远不碰像素。本模块是这份契约的唯一定义处。

StateV2 顶层字段（白名单见 :data:`STATE_FIELDS`）::

    {
      "schema_version": 2,
      "screen": "in_game",           # lobby / in_game / result / unknown
      "t": 92.0,                     # 本局已进行秒数（可选）
      "phase": "mid",                # 阶段（由 FSM 填，可选）
      "elixir": 6.0,                 # 0~10
      "hand": ["hog_rider", ...],    # 4 张
      "next_card": "zap",            # 下一张
      "ready": [0, 2],               # 圣水够的槽位下标（可选）
      "towers": {"my_king":1.0,"my_left":0.7,"my_right":1.0,
                 "en_king":1.0,"en_left":1.0,"en_right":1.0},   # 0~1 血量比
      "units": [{"track_id":7,"card":"hog_rider","team":"enemy",
                 "gx":12,"gy":9,"x":0.69,"y":0.30,"conf":0.91,"hp":0.8}],
      "grid": {"w":18,"h":32},
      "fps": 10.0,                   # 可选
    }

* ``units`` 是**合并列表**，用 ``team`` 区分敌我（对标 KataCR 的 ``bel``），
  避免 ``my_units`` / ``en_units`` 两份数据漂移；
* 坐标优先给**网格** ``gx,gy``（分辨率无关），``x,y`` 是归一化冗余，方便旧代码；
* :func:`normalize` 是**兼容适配器**：把 StateV2 展开成旧决策层需要的派生字段
  （``my_units`` / ``en_units`` / ``hand_roles`` / ``threat_lane`` / ``en_unit_count`` …），
  所以 ``GameAgent`` / ``BehaviorModel`` 无需改动。

> 旧路径 ``schema.normalize`` 现从本模块 re-export，行为完全一致。
"""

from __future__ import annotations

from .constants import role_of

SCHEMA_VERSION = 2

#: StateV2 顶层字段白名单（感知层可增减，决策层只读这些）。
STATE_FIELDS = (
    "schema_version", "screen", "t", "phase", "elixir", "hand", "next_card",
    "ready", "towers", "units", "grid", "fps",
)

_ALLY_TEAMS = {"ally", "my", "mine", "self", "us"}
_ENEMY_TEAMS = {"enemy", "en", "opp", "opponent", "them"}


def _lane_of(x: float) -> str:
    return "left" if x < 0.5 else "right"


def validate(raw: dict) -> dict:
    """轻量校验：补齐必需字段、打版本号。不抛异常，坏数据也能降级。"""
    data = dict(raw or {})
    data.setdefault("schema_version", SCHEMA_VERSION)
    if not isinstance(data.get("hand"), list):
        data["hand"] = []
    if not isinstance(data.get("units"), list):
        data["units"] = []
    if not isinstance(data.get("towers"), dict):
        data["towers"] = {}
    return data


def split_units(data: dict) -> None:
    """StateV2 的 ``units`` 合并列表 -> 旧代码用的 ``my_units`` / ``en_units``。"""
    units = data.get("units")
    if not isinstance(units, list):
        return
    if "my_units" not in data:
        data["my_units"] = [
            u for u in units
            if isinstance(u, dict) and str(u.get("team", "")).lower() in _ALLY_TEAMS
        ]
    if "en_units" not in data:
        data["en_units"] = [
            u for u in units
            if isinstance(u, dict) and str(u.get("team", "")).lower() in _ENEMY_TEAMS
        ]


def normalize(raw: dict, roles: dict | None = None) -> dict:
    """补全角色/威胁路/敌方单位数等派生字段，供决策树/行为模型使用。"""
    data = validate(raw)
    split_units(data)

    hand = list(data.get("hand") or [])
    data["hand"] = hand
    data["hand_roles"] = [role_of(c, roles) for c in hand]
    data["next_role"] = role_of(data.get("next_card", ""), roles) if data.get("next_card") else "unknown"

    for key in ("my_units", "en_units"):
        units = data.get(key)
        if isinstance(units, list):
            for u in units:
                if isinstance(u, dict) and "role" not in u:
                    u["role"] = role_of(u.get("card", ""), roles)

    en = data.get("en_units") or []
    data["en_unit_count"] = len(en)

    # 威胁路：我方半场敌方单位最多的一路。
    threat = {"left": 0, "right": 0}
    for u in en:
        if isinstance(u, dict) and isinstance(u.get("x"), (int, float)):
            threat[_lane_of(u["x"])] += 1
    data["threat_lane"] = "left" if threat["left"] >= threat["right"] else "right"
    data["en_has_win_condition"] = any(
        isinstance(u, dict) and u.get("role") in ("win_condition", "tank") for u in en
    )

    # 我方较弱的塔（用于决定推哪一路）。
    towers = data.get("towers") or {}
    data["my_weak_lane"] = (
        "left" if (towers.get("my_left") or 0) <= (towers.get("my_right") or 0) else "right"
    )
    return data
