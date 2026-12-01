"""皇室战争常量（**唯一数据源**）。

原先散落在 ``knowledge.py``（规则/界面）与 ``schema.py``（角色/花费）的数据统一收拢到这里，
避免同一份常识在多处维护。``knowledge.py`` / ``schema.py`` 现在只做 re-export 与函数逻辑。

分四块：

* :data:`RULES` —— 规则常识（圣水/塔/加时/觉醒/英雄/精英等）；
* :data:`EVOLUTIONS` / :data:`CHAMPIONS` / :data:`SUPER_CARDS` —— 特殊卡集合；
* :data:`CARD_ROLES` / :data:`CARD_COSTS` / :data:`DEFENSE_PRIORITY` + :func:`role_of` /
  :func:`cost_of` —— 卡牌角色与圣水花费；
* :data:`UI_MAP` —— 界面按键坐标（1080×2400 归一化）。

> 竞技场/比例/网格等几何常量见 :mod:`geometry`（本模块只放「知识」类常量）。
"""

from __future__ import annotations

# ---------------------------------------------------------------------- 知识数据（喂给 bink）
# 由 DeepSeek 生成的皇室战争知识（机制 + 卡牌属性），**不是写死的**。
import json as _json
from pathlib import Path as _Path

_KNOWLEDGE_PATH = _Path(__file__).resolve().parent / "knowledge_data.json"


def _load_knowledge() -> tuple[dict, dict]:
    try:
        d = _json.loads(_KNOWLEDGE_PATH.read_text(encoding="utf-8"))
        return d.get("mechanics", {}) or {}, d.get("cards", {}) or {}
    except Exception:
        return {}, {}


MECHANICS, _CARDS = _load_knowledge()

#: 规则常识：来自知识数据（机制）。加/改常识只改数据文件。
RULES: dict = dict(MECHANICS)

# ---------------------------------------------------------------------- 特殊卡集合
#: 觉醒卡（本地卡图库 _ev1）
EVOLUTIONS: set[str] = {
    "archers", "barbarians", "bats", "firecracker", "ice_spirit",
    "knight", "mortar", "royal_giant", "royal_recruits", "skeletons",
}

#: 英雄（带主动技能；含 crbot 卡图库里的 champion）
CHAMPIONS: set[str] = {
    "archer_queen", "golden_knight", "skeleton_king", "mighty_miner",
    "monk", "little_prince",
}

#: 超级卡（活动/模式）
SUPER_CARDS: set[str] = {
    "super_archers", "super_hog_rider", "super_ice_golem", "super_lava_hound",
    "super_magic_archer", "super_mini_pekka", "super_witch",
}

# ---------------------------------------------------------------------- 卡牌属性（来自数据）
# 角色/花费/目标/稀有度：全部来自 knowledge_data.json（不写死）。
CARD_ROLES: dict[str, str] = {k: str(v.get("role")) for k, v in _CARDS.items() if v.get("role")}
CARD_COSTS: dict[str, int] = {k: int(v["cost"]) for k, v in _CARDS.items()
                              if isinstance(v.get("cost"), (int, float))}
CARD_TARGET: dict[str, str] = {k: str(v.get("target", "")) for k, v in _CARDS.items()}
CARD_RARITY: dict[str, str] = {k: str(v.get("rarity", "")) for k, v in _CARDS.items()}

#: 防守牌优先顺序（越靠前越先用来防守）
DEFENSE_PRIORITY = ["building", "swarm", "mini_tank", "support", "small_spell", "big_spell"]

#: 默认卡组（仅在还没自主认卡前兜底；真实卡组由 DeckLabeler 认到后写入
#: ``memory/cr_deck.json``）。
DEFAULT_DECK = ["firecracker", "berserker", "skeletons", "earthquake",
                "hog_rider", "ice_spirit", "cannon", "the_log"]


def role_of(card: str, roles: dict | None = None) -> str:
    table = dict(CARD_ROLES)
    if roles:
        table.update(roles)
    return table.get(card, "unknown")


def cost_of(card: str, costs: dict | None = None) -> int:
    table = dict(CARD_COSTS)
    if costs:
        table.update(costs)
    return table.get(card, 4)


# ---------------------------------------------------------------------- 界面坐标
#: 界面按键坐标：来自数据文件 ``ui_data.json``（**不是写死的代码**）。
def _load_ui_data() -> dict:
    try:
        p = _Path(__file__).resolve().parent / "ui_data.json"
        return _json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


_UI_DATA = _load_ui_data()
UI_MAP: dict = _UI_DATA.get("ui_map", {})

