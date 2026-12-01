"""意图解析：把用户的一句话判成「实时指挥」并生成 :class:`Directive`。

P1 只做指挥；教学/回答/闲聊仍走 BotEngine 原有逻辑（parse_lesson / VoiceCoach / LLM）。
解析优先用关键词（快、稳、零依赖），认不出就返回 ``None``（交给后面的环节）。
"""

from __future__ import annotations

from mind.command import Directive

#: 停手
STOP_WORDS = ("停手", "停下", "别动", "住手", "暂停", "别打了", "先停")
#: 留着 / 别放
HOLD_WORDS = ("别放", "不要放", "别出", "不要出", "别下", "不要下", "先别", "留着", "先留")
#: 放开
RELEASE_WORDS = ("可以放", "放吧", "出吧", "可以出", "可以下", "放出来")
#: 放牌动词
DEPLOY_VERBS = ("下", "放", "出", "扔", "丢", "来张", "来一个", "来个", "来只",
                "给我", "上", "打个")
#: 发表情
EMOTE_WORDS = ("发表情", "来个表情", "表情", "嘲讽", "嘲笑", "挑衅", "鼓掌",
               "干得漂亮", "得意", "点赞", "打招呼", "谢谢", "大哭", "求饶")
#: 教学口吻（出现这些词就当经验，不当指挥）
TEACH_MARKERS = ("一般", "通常", "平时", "记住", "记得", "以后", "习惯", "应该", "都放", "都出")

#: 位置名（用于确认语）
_Y_NAMES = [(0.56, "桥头"), (0.70, "塔前"), (0.90, "家里"), (0.50, "中场")]


def _card_aliases() -> dict[str, list[str]]:
    from game.games.clash_royale.lessons import CARD_ALIASES

    return CARD_ALIASES


def _find_card(text: str) -> str:
    """取**最长匹配**的卡名（避免「电击」抢走「电击车」这类歧义）。"""
    best, best_len = "", 0
    for cid, names in _card_aliases().items():
        for n in names:
            if n in text and len(n) > best_len:
                best, best_len = cid, len(n)
    return best


def _find_lane(text: str) -> str:
    from game.games.clash_royale.lessons import LANE_KEYWORDS

    for kw, x in LANE_KEYWORDS:
        if kw in text:
            return "left" if x < 0.5 else "right"
    return ""


def _find_pos(text: str) -> tuple[float | None, float | None]:
    from game.games.clash_royale.lessons import POSITION_KEYWORDS

    for kw, y in POSITION_KEYWORDS:
        if kw in text:
            return None, float(y)
    return None, None


def _find_tactic(text: str) -> str:
    from game.games.clash_royale.lessons import TACTIC_KEYWORDS

    for kw, tactic in TACTIC_KEYWORDS:
        if kw in text:
            return tactic
    return ""


def _is_teaching(text: str) -> bool:
    return any(m in text for m in TEACH_MARKERS)


def is_teaching_phrase(text: str) -> bool:
    """判断一句话更像「教经验」还是「实时指挥」。

    教学口吻（一般/记住/…）或「卡名 + 具体位置（桥头/塔前/家里…）」都算经验；
    这样「野猪下左路桥头」会被当成经验记下来，而「下野猪左路」仍算实时指挥。
    """
    t = (text or "").strip()
    if not t:
        return False
    if _is_teaching(t):
        return True
    if _find_card(t) and _find_pos(t)[1] is not None:
        return True
    return False


def _cn(card: str) -> str:
    names = _card_aliases().get(card)
    return names[0] if names else card


def parse_command(text: str) -> Directive | None:
    """把一句话解析成指挥指令；不是指挥返回 None。"""
    t = (text or "").strip()
    if not t:
        return None

    # 1) 停手（最高优先）
    if any(k in t for k in STOP_WORDS):
        return Directive(kind="stop", note=t)

    # 1.5) 发表情
    if any(k in t for k in EMOTE_WORDS):
        return Directive(kind="emote", note=t)

    # 2) 留着 / 放开（点名了牌）
    card = _find_card(t)
    if card and any(k in t for k in HOLD_WORDS):
        return Directive(kind="hold", card=card, note=t)
    if card and any(k in t for k in RELEASE_WORDS):
        return Directive(kind="release", card=card, note=t)

    # 3) 强制战术（短句，且不是教学口吻）
    if not _is_teaching(t):
        tactic = _find_tactic(t)
        if tactic and len(t) <= 10:
            return Directive(kind="tactic", tactic=tactic, ttl=8.0, note=t)

    # 4) 放牌：动词 + 牌名
    if card and any(v in t for v in DEPLOY_VERBS) and not _is_teaching(t):
        _, y = _find_pos(t)
        return Directive(kind="deploy", card=card, lane=_find_lane(t), y=y, note=t)

    return None


#: 通用指挥（**非对战**）：一句话 -> 世界模型里的目标名
TASK_KEYWORDS: list[tuple[tuple[str, ...], str]] = [
    (("领奖励", "领取奖励", "领宝箱", "开宝箱", "领一下", "领个"), "claim_rewards"),
    (("看回放", "回放", "看录像", "看对战记录"), "view_replay"),
    (("认卡组", "学卡组", "认一下卡组", "认认卡组"), "learn_deck"),
    (("配卡组", "改卡组", "编辑卡组", "换卡组", "调卡组"), "configure_deck"),
    (("复制卡组", "抄卡组", "复制一套", "抄一套"), "copy_deck"),
    (("卡详情", "看详情", "看卡牌详情", "卡牌详情"), "card_detail"),
]
#: 「去某界面 / 打开某处」的引导词
GOTO_WORDS = ("去", "打开", "进入", "切到", "切回", "看看", "看下", "看一下", "回")
#: 回大厅的说法
LOBBY_WORDS = ("回大厅", "回主页", "回主界面", "回首页", "回大厅去", "回大本营")


def parse_task_command(text: str) -> Directive | None:
    """把「非对战」的指挥解析成 :class:`Directive`（kind=``task``）。

    ``tactic`` 是**世界模型里的目标名**（claim_rewards/…）或 ``lobby``/``seek``，
    ``note`` 携带原文/目标文字，交给 :class:`~game.games.clash_royale.tasks.TaskRunner` 执行。
    """
    t = (text or "").strip()
    if not t or len(t) > 20:
        return None
    if any(k in t for k in LOBBY_WORDS):
        return Directive(kind="task", tactic="lobby", note=t)
    # 查询：你学会哪些操作了
    if any(k in t for k in ("你会什么", "会哪些", "学过什么", "记住哪些",
                            "会什么操作", "会啥", "学会什么")):
        return Directive(kind="task", tactic="list_skills", note=t)
    # 由你发起对局
    if any(k in t for k in ("打一局", "打一把", "开一局", "开始对战", "开始打",
                            "来一局", "匹配", "打游戏")):
        return Directive(kind="task", tactic="battle", note=t)
    for kws, goal in TASK_KEYWORDS:
        if any(k in t for k in kws):
            return Directive(kind="task", tactic=goal, note=t)
    # 「去/打开 X」-> 用 OCR 找 X 并点（去卡牌界面 -> 找「卡牌」）
    for w in GOTO_WORDS:
        i = t.find(w)
        if i < 0:
            continue
        target = t[i + len(w):].strip(" 一下看下个把去")
        for suf in ("界面", "页面", "那", "那里", "那里去"):
            if target.endswith(suf):
                target = target[: -len(suf)]
        if target and target != t:
            return Directive(kind="task", tactic="seek", note=target)
    # 执行已教的 UI 技能：「做一遍X」「按X来」「执行X」
    for w in ("做一遍", "跑一遍", "来一遍", "执行", "按"):
        if w in t:
            name = t.split(w, 1)[1].strip(" 一下遍个来去技能")
            if name:
                return Directive(kind="task", tactic="ui_skill", note=name)
    return None


def describe_directive(d: Directive) -> str:
    """生成给用户看的确认语。"""
    if d.kind == "stop":
        return "好，停手～"
    if d.kind == "emote":
        return "嘿嘿，看我表情～"
    if d.kind == "task":
        names = {"claim_rewards": "去领奖励", "view_replay": "去看回放",
                 "learn_deck": "去认卡组", "configure_deck": "去配卡组",
                 "copy_deck": "去复制卡组", "card_detail": "去看卡牌详情",
                 "lobby": "回大厅", "list_skills": "报一下我会的操作",
                 "ui_skill": "照你教的操作来", "battle": "开一局对战"}
        if d.tactic in names:
            return f"好，{names[d.tactic]}～"
        return f"好，去找「{d.note}」～"
    if d.kind == "hold":
        return f"行，{_cn(d.card)}先留着不放。"
    if d.kind == "release":
        return f"好，{_cn(d.card)}可以放了。"
    if d.kind == "tactic":
        name = {"defend": "防守", "counter_push": "进攻", "spell_value": "法术清场",
                "cycle": "过牌"}.get(d.tactic, d.tactic)
        return f"明白，接下来先{name}。"
    if d.kind == "deploy":
        where = ""
        if d.lane:
            where += "左路" if d.lane == "left" else "右路"
        if d.y is not None:
            where += min(_Y_NAMES, key=lambda kv: abs(kv[0] - d.y))[1]
        where = where or "场上"
        return f"好，马上放{_cn(d.card)}到{where}！"
    return "收到。"
