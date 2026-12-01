"""界面语义命名：用界面上的文字关键词判断「这是哪个界面」。

替代无意义的哈希 id（``s_0003``），让界面图/记忆/日志可读、可被策略按名字寻路。
"""

from __future__ import annotations

#: (界面名, 关键词列表)。命中关键词越多越优先；``screen_of`` 默认要求命中 >=2 个，
#: 避免底部导航的通用词（对战/收藏…）把很多界面误判成同一类。
SCREEN_KEYWORDS: list[tuple[str, list[str]]] = [
    ("card_detail", ["已强化", "升级", "移除", "皇室星级", "卡牌信息"]),
    ("deck", ["我的牌库", "已收集", "按等级排列", "按名称", "卡组"]),
    ("replay", ["回放", "重放", "观战"]),
    ("battle_log", ["对战记录", "战斗记录", "历史", "战斗日志"]),
    ("shop", ["免费", "可获得", "特惠", "礼包", "购买", "宝石", "令牌"]),
    ("clan", ["部落战", "成员", "捐赠", "请求", "部落"]),
    ("events", ["活动", "挑战", "锦标赛", "赛季"]),
    ("settings", ["设置", "语言", "关联", "声音", "帮助"]),
    ("battle_result", ["胜利", "失败", "平局", "皇冠", "再战"]),
    ("lobby", ["皇室令牌", "开始战斗", "对战", "活动", "部落"]),
]


def _load_from_data():
    """从数据文件 ``ui_data.json`` 覆盖关键词（非写死）。找不到就用上面的兜底。"""
    try:
        import json
        from pathlib import Path

        p = (Path(__file__).resolve().parents[1] / "game" / "games"
             / "clash_royale" / "ui_data.json")
        if p.exists():
            kw = json.loads(p.read_text(encoding="utf-8")).get("screen_keywords")
            if kw:
                return [(n, list(k)) for n, k in kw]
    except Exception:
        pass
    return None


_LOADED = _load_from_data()
if _LOADED:
    SCREEN_KEYWORDS = _LOADED


def screen_of(texts, min_score: int = 2) -> str:
    """根据 OCR 文本列表判断界面名；判不出返回 ``""``。默认需命中 >=2 个关键词。"""
    blob = " ".join(getattr(t, "text", "") for t in texts)
    if not blob:
        return ""
    best, best_score = "", 0
    for name, kws in SCREEN_KEYWORDS:
        score = sum(1 for kw in kws if kw in blob)
        if score > best_score:
            best, best_score = name, score
    return best if best_score >= min_score else ""


__all__ = ["SCREEN_KEYWORDS", "screen_of"]
