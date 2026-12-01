"""皇室战争常识与技能（agent 的「知识库」）。

数据源已统一到 :mod:`constants`（``RULES`` / ``UI_MAP`` / 特殊卡集合）。本模块只保留
**函数逻辑**（卡图库查询、规则简报、界面坐标解析）。

包含：

* :func:`rules_brief` —— 规则简报（注入提示词）；
* :func:`resolve` —— 把「按键名 / 卡格 card_r1c1 / "x,y"」解析成归一化坐标；
* :func:`all_card_names` / :func:`is_evolution` / :func:`is_champion` / :func:`is_super`。
"""

from __future__ import annotations

from pathlib import Path

from .constants import (
    CHAMPIONS,
    EVOLUTIONS,
    RULES,
    SUPER_CARDS,
    UI_MAP,
)

__all__ = [
    "RULES", "UI_MAP", "EVOLUTIONS", "CHAMPIONS", "SUPER_CARDS",
    "all_card_names", "is_evolution", "is_champion", "is_super",
    "rules_brief", "ui_hint", "resolve", "summary",
]

CARDS_DIR = (Path(__file__).resolve().parent / "vision" / "crbot"
             / "assets" / "images" / "cards")


def all_card_names() -> list[str]:
    """本地卡图库里的全部卡名（基础卡 + 觉醒后缀）。"""
    if not CARDS_DIR.exists():
        return []
    return sorted(p.stem for p in CARDS_DIR.glob("*.jpg"))


def is_evolution(card: str) -> bool:
    return card.endswith("_ev1") or card in EVOLUTIONS


def is_champion(card: str) -> bool:
    return card in CHAMPIONS


def is_super(card: str) -> bool:
    return card in SUPER_CARDS


def rules_brief(max_chars: int = 700) -> str:
    """给提示词用的「常识」简报（来自知识数据，通用输出）。"""
    lines = ["【皇室战争常识（知识数据）】"]
    for _k, v in RULES.items():
        lines.append(f"- {v}")
    lines.append(f"- 本地卡图库共 {len(all_card_names())} 张；觉醒卡 {len(EVOLUTIONS)} 张；"
                 f"英雄 {len(CHAMPIONS)} 张；超级卡 {len(SUPER_CARDS)} 张。")
    text = "\n".join(lines)
    return text[:max_chars]


def ui_hint(screen: str, key: str):
    """取某界面某按键的坐标（归一化）；没有返回 None。"""
    return UI_MAP.get(screen, {}).get(key)


def resolve(target: str, screen: str = ""):
    """把「目标名」解析成归一化坐标 (x, y)；支持：

    * 卡格 ``card_r{row}c{col}``（卡组 4×2）；
    * 直接 ``x,y`` 字符串；
    * UI_MAP 里的按键名（先查指定 screen，再全局查）。
    """
    import re

    t = (target or "").strip()
    m = re.fullmatch(r"card_r(\d)c(\d)", t)
    if m:
        r, c = int(m.group(1)) - 1, int(m.group(2)) - 1
        g = UI_MAP["deck"]
        try:
            return g["grid_cols"][c], g["grid_rows"][r]
        except IndexError:
            return None
    if "," in t:
        try:
            x, y = (float(v) for v in t.split(",", 1))
            return x, y
        except ValueError:
            pass
    if screen and t in UI_MAP.get(screen, {}):
        v = UI_MAP[screen][t]
        if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(n, (int, float)) for n in v):
            return float(v[0]), float(v[1])
    for s in UI_MAP.values():
        v = s.get(t) if isinstance(s, dict) else None
        if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(n, (int, float)) for n in v):
            return float(v[0]), float(v[1])
    return None


def summary() -> dict:
    return {
        "cards": len(all_card_names()),
        "evolutions": sorted(EVOLUTIONS),
        "champions": sorted(CHAMPIONS),
        "supers": sorted(SUPER_CARDS),
        "ui_screens": list(UI_MAP),
    }
