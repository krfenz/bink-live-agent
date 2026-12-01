"""皇室战争「玩家技能」：把基础界面操作写成**声明式常识 + 肌肉记忆**。

每条 :class:`Skill` = 前置界面 + 步骤序列 + 目标界面。步骤里的坐标用
:func:`knowledge.resolve`（按键名 / 卡格 card_r1c1 / "x,y"）解析；界面判断与恢复
交给现有的 ``ui`` 感知（ScreenMemory/UiObserver）与 ``ui.navigator``。

这样「怎么看卡牌详情 / 配卡组(移除添加) / 看回放 / 部落回消息发表情」等操作都是**数据**，
agent 直接执行、可复用、可被状态机/决策调用；新增操作只加一条 Skill。

坐标来源：``knowledge.UI_MAP``（实测/标定）。没确认的位置标 ``TBD``，由实机标定后补。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from loguru import logger

from . import knowledge


@dataclass
class Step:
    action: str                  # tap / swipe / wait / back
    target: str = ""             # 按键名 / card_r1c1 / "x,y" / 滑动方向
    wait: float = 1.2            # 该步后等待秒数
    note: str = ""


@dataclass
class Skill:
    name: str
    screen: str                  # 前置界面（信息用）
    steps: list[Step] = field(default_factory=list)
    goal: str = ""               # 目标界面
    safe: bool = True            # 是否安全（不消费/不破坏卡组）
    notes: str = ""


#: 基础界面操作库（数据）。带 (TBD) 的坐标待实机标定。
DEFAULT_SKILLS: dict[str, Skill] = {
    "open_deck": Skill(
        "open_deck", "lobby",
        [Step("tap", "nav_cards", wait=2.0)],
        goal="deck", notes="大厅 → 底部导航「收藏/卡牌」进入卡组界面",
    ),
    "open_collection_tab": Skill(
        "open_collection_tab", "deck",
        [Step("tap", "tab_collection", wait=1.5)],
        goal="collection", notes="切到「收藏」标签",
    ),
    "select_card": Skill(
        "select_card", "deck",
        [Step("tap", "card_r1c1", wait=1.2)],
        goal="card_selected", notes="点一张卡 → 弹出「信息/移除」并显示卡名",
    ),
    "view_card_detail": Skill(
        "view_card_detail", "card_selected",
        [Step("tap", "card_select_info", wait=1.5)],
        goal="card_detail", notes="选中卡后点「信息」查看详情",
    ),
    "remove_card": Skill(
        "remove_card", "card_selected",
        [Step("tap", "card_select_remove", wait=1.2)],
        goal="deck", safe=False, notes="选中卡后点「移除」（会改卡组）",
    ),
    "confirm": Skill(
        "confirm", "*",
        [Step("tap", "confirm", wait=1.5)],
        goal="", notes="底部「确定」",
    ),
    "close_card_detail": Skill(
        "close_card_detail", "card_detail",
        [Step("tap", "close_x", wait=1.2)],
        goal="deck", notes="卡牌详情面板右上角 X",
    ),
    "upgrade_card": Skill(
        "upgrade_card", "card_detail",
        [Step("tap", "upgrade", wait=1.5)],
        goal="card_detail", safe=False, notes="卡牌详情「升级」（花金币，safe=False）",
    ),
    "open_shop": Skill(
        "open_shop", "lobby",
        [Step("tap", "nav_shop", wait=2.0)],
        goal="shop", notes="大厅 → 底部最左「商店」(礼包页)",
    ),
    "claim_free_gift": Skill(
        "claim_free_gift", "shop",
        [Step("swipe", "down", wait=1.0), Step("tap", "free_gift", wait=1.5)],
        goal="", notes="商店向下滚 → 点「N/N 可获得」免费奖励轨道领取",
    ),
    "open_clan": Skill(
        "open_clan", "lobby",
        [Step("tap", "nav_clan", wait=2.0)],
        goal="clan", notes="大厅 → 底部「部落」(盾牌)",
    ),
    "open_events": Skill(
        "open_events", "lobby",
        [Step("tap", "nav_events", wait=2.0)],
        goal="events", notes="大厅 → 底部最右「活动/令牌」",
    ),
    "close_popup": Skill(
        "close_popup", "*",
        [Step("tap", "close_x", wait=1.2)],
        goal="", notes="通用弹窗右上角 X",
    ),
    "watch_replay": Skill(
        "watch_replay", "lobby",
        [Step("tap", "TBD_profile", wait=1.5), Step("tap", "TBD_battle_log", wait=1.5),
         Step("tap", "TBD_replay", wait=3.0)],
        goal="replay", safe=False, notes="看对战回放（入口坐标 TBD，需实机标定）",
    ),
    "clan_reply": Skill(
        "clan_reply", "clan",
        [Step("tap", "TBD_chat_input", wait=1.0), Step("wait", wait=0.5),
         Step("tap", "TBD_send", wait=1.0)],
        goal="", safe=False, notes="部落回消息（坐标 TBD）",
    ),
    "clan_emote": Skill(
        "clan_emote", "clan",
        [Step("tap", "TBD_emote_btn", wait=1.0), Step("tap", "TBD_emote_pick", wait=1.0)],
        goal="", safe=False, notes="部落发表情（坐标 TBD）",
    ),
}


class SkillRunner:
    """用观察者执行技能：解析坐标 → 发动作 → 等待；失败可交给导航恢复。"""

    def __init__(self, observer, navigator=None, skills: dict | None = None):
        self.obs = observer            # ui.observer.UiObserver（有 .act(Action)）
        self.navigator = navigator
        self.skills = skills or DEFAULT_SKILLS

    def list_skills(self) -> list[str]:
        return sorted(self.skills)

    def run(self, name: str, dry_run: bool = False) -> dict:
        from ui.actions import Action

        skill = self.skills.get(name)
        if skill is None:
            return {"ok": False, "detail": f"未知技能 {name}"}
        trace = []
        for i, step in enumerate(skill.steps):
            if step.action == "wait":
                if not dry_run:
                    time.sleep(max(0.1, step.wait))
                trace.append({"step": i, "action": "wait"})
                continue
            if step.action == "back":
                if not dry_run:
                    self.obs.act(Action(type="back"), source="skill")
                trace.append({"step": i, "action": "back"})
                time.sleep(0.5)
                continue
            if step.action == "swipe":
                act = Action(type="scroll", direction=step.target or "down")
            else:  # tap
                xy = knowledge.resolve(step.target, skill.screen)
                if xy is None:
                    return {"ok": False, "detail": f"技能 {name} 第 {i} 步坐标未标定：{step.target}",
                            "trace": trace}
                act = Action(type="tap", x=xy[0], y=xy[1])
            if not dry_run:
                res = self.obs.act(act, source="skill")
                if not res.get("ok"):
                    logger.warning(f"[技能] {name} 第 {i} 步失败：{res.get('detail')}")
            trace.append({"step": i, "action": step.action, "target": step.target,
                          "xy": None if act.type != "tap" else (act.x, act.y)})
            if not dry_run:
                time.sleep(max(0.1, step.wait))
        return {"ok": True, "skill": name, "trace": trace, "goal": skill.goal}
