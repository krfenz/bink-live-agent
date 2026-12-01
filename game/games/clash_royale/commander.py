"""自然语言指挥解释器（**不写死关键词**）。

主播说一句话，bink 用 LLM 结合**当前界面**（界面名 + 界面上真实存在的文字 + 是否对局中 +
手牌）理解意图，输出**动作计划**并执行。所以「去卡组 / 把收藏关了 / 领奖励 / 下野猪左路 /
打一局 / 你会啥」都能懂；不懂就当聊天。

动作空间（LLM 只输出 JSON）::

    {"plan": [动作...], "reply": "要说的一句话"}
    {"act":"tap","text":"界面上的文字"}     点某个文字（首选）
    {"act":"tap_xy","x":0.5,"y":0.8}       点归一化坐标
    {"act":"back"}                         返回/关闭
    {"act":"battle"}                       开始一局
    {"act":"deploy","card":"card_id","x":0.2,"y":0.56}
    {"act":"say","text":"..."} / {"act":"none"}

设计原则：**只把「当前界面上真实存在的文字」作为可点目标**（从观察者取），避免瞎点。
"""

from __future__ import annotations

import json
import re
import time

from loguru import logger

_SYSTEM = """你是 bink 的「指挥解释器」。bink 是一个在直播玩皇室战争的 AI，主播会对它说一句话。
你要判断主播想让 bink 做什么，输出一个 JSON 动作计划。

你会收到：当前界面名、当前界面上**真实存在的文字**、是否在对局中、当前手牌。
只能输出 JSON，格式：
{"plan": [动作...], "reply": "用一句口语中文说出的话"}

可用动作（按优先级）：
- {"act":"tap","text":"界面上的文字"}   点这个文字按钮（**首选**，text 必须取自界面文字）
- {"act":"tap_xy","x":0.5,"y":0.8}     点归一化坐标（0~1，仅在没有合适文字时用）
- {"act":"back"}                       返回/关闭当前界面
- {"act":"battle"}                     开始一局对战
- {"act":"deploy","card":"<英文卡ID>","x":0.2,"y":0.56}   对局中放牌（x 左0.2/右0.8，y 越大小越靠家）
- {"act":"say","text":"..."}           只是回话
- {"act":"none"}                       什么都不做

规则：
- 主播只是聊天/提问 -> plan=[{"act":"none"}]，reply 正常回答。
- 主播想操作 -> 用 tap/back/battle/deploy；text 必须是**上面列出的界面文字之一**。
- 主播的话里有卡名（中文）时，deploy 的 card 用对应英文 ID（如 野猪->royal_hogs、牢笼->goblin_cage）。
- 信息不足/拿不准 -> {"act":"none"}，并在 reply 里问清楚。
只输出 JSON，不要任何解释。"""


def _extract_json(text: str) -> dict | None:
    if not text:
        return None
    t = re.sub(r"```[a-zA-Z]*", "", text).replace("```", "").strip()
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        obj = json.loads(t[a:b + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


class Commander:
    """自然语言 -> 动作计划 -> 执行。"""

    def __init__(self, channel=None, ui=None, tasks=None, world=None, executor=None,
                 deck=None):
        self.channel = channel
        self.ui = ui
        self.tasks = tasks
        self.world = world
        self.executor = executor
        self.deck = list(deck or [])
        self.last_plan: list = []

    # ------------------------------------------------------------------ 上下文
    def _screen_texts(self) -> list[str]:
        out = []
        for t in getattr(self.ui, "current_texts", []) or []:
            s = (getattr(t, "text", "") or "").strip()
            if s and s not in out:
                out.append(s)
        return out

    def _context(self, in_match: bool, hand: list | None) -> str:
        cur = getattr(self.ui, "current", None) if self.ui else None
        name = cur.display() if cur else "未知"
        texts = self._screen_texts()
        lines = [f"当前界面：{name}",
                 "界面文字：" + ("、".join(texts[:40]) if texts else "（没读到文字）"),
                 f"对局中：{'是' if in_match else '否'}"]
        if hand:
            lines.append("手牌：" + "、".join(str(h) for h in hand if h))
        if self.deck:
            lines.append("我的卡组：" + "、".join(self.deck))
        return "\n".join(lines)

    # ------------------------------------------------------------------ 解释
    def interpret(self, text: str, in_match: bool = False, hand: list | None = None) -> dict:
        self.last_plan = []
        if not self.channel or not getattr(self.channel, "available", False):
            return {"plan": [], "reply": ""}
        user = self._context(in_match, hand) + f"\n\n主播说：{text}"
        try:
            raw = self.channel.complete(_SYSTEM, user)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[指挥NL] LLM 失败：{e}")
            return {"plan": [], "reply": ""}
        obj = _extract_json(raw)
        if not obj:
            return {"plan": [], "reply": ""}
        plan = obj.get("plan")
        if not isinstance(plan, list):
            plan = []
        self.last_plan = [a for a in plan if isinstance(a, dict)]
        reply = (obj.get("reply") or "").strip()
        # 全是 none/say 且没实际操作 -> 视为聊天（交回正常对话链路）
        acts = [a.get("act") for a in self.last_plan]
        is_action = any(a not in (None, "none", "say") for a in acts)
        if not is_action:
            self.last_plan = []
            return {"plan": [], "reply": "" if not acts else reply}
        return {"plan": self.last_plan, "reply": reply}

    # ------------------------------------------------------------------ 执行
    def execute(self, plan: list, hand: list | None = None) -> list:
        from ui.actions import Action

        done = []
        for a in plan:
            act = (a.get("act") or "").strip()
            try:
                if act == "tap":
                    txt = (a.get("text") or "").strip()
                    tb = self.ui.find_text([txt]) if self.ui else None
                    if tb is not None:
                        self.ui.act(Action(type="tap", x=tb.cx, y=tb.cy), source="nl_cmd")
                        done.append(f"tap:{txt}")
                        time.sleep(1.2)
                    else:
                        logger.info(f"[指挥NL] 界面上找不到「{txt}」")
                elif act == "tap_xy":
                    if self.executor is not None and hasattr(self.executor, "adb"):
                        x, y = float(a.get("x", 0.5)), float(a.get("y", 0.5))
                        self._tap_xy(x, y)
                        done.append(f"tap_xy:({x},{y})")
                        time.sleep(1.0)
                elif act == "back":
                    if self.ui is not None:
                        self.ui.back(source="nl_cmd")
                    done.append("back")
                    time.sleep(1.0)
                elif act == "battle":
                    if self.executor is not None and hasattr(self.executor, "start_match"):
                        self.executor.start_match()
                    elif self.tasks is not None:
                        self.tasks.seek(["对战", "开始战斗"])
                    done.append("battle")
                elif act == "deploy":
                    card = (a.get("card") or "").strip()
                    if card and self.executor is not None:
                        from game.action_set import Command
                        # 槽位必须按**当前手牌**解析：执行器点的是槽位，不是卡名。
                        slot = 0
                        if hand:
                            known = [c for c in hand if c]
                            if card in known:
                                slot = known.index(card)
                        self.executor.execute(Command(action="deploy", params={
                            "card": card, "slot": slot,
                            "x": round(float(a.get("x", 0.5)), 3),
                            "y": round(float(a.get("y", 0.56)), 3),
                            "tactic": "user"}))
                        done.append(f"deploy:{card}")
                elif act in ("say", "none"):
                    continue
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[指挥NL] 动作 {act} 失败：{e}")
        return done

    def _tap_xy(self, x: float, y: float) -> None:
        """按归一化坐标点一下（用执行器的 adb；没有就退回 ui 动作）。"""
        ex = self.executor
        if ex is not None and getattr(ex, "adb", None) is not None:
            w, h = getattr(ex, "width", 0), getattr(ex, "height", 0)
            if not (w and h):
                try:
                    w, h = ex.adb.resolution() or (0, 0)
                except Exception:
                    w, h = 0, 0
            if w and h:
                ex.adb.tap(int(x * w), int(y * h))
                return
        if self.ui is not None:
            from ui.actions import Action
            self.ui.act(Action(type="tap", x=x, y=y), source="nl_cmd")

    # ------------------------------------------------------------------ 一步到位
    def run(self, text: str, in_match: bool = False, hand: list | None = None) -> str | None:
        """解释 + 执行；是操作返回要说的话，不是操作返回 None（交给聊天链路）。"""
        res = self.interpret(text, in_match=in_match, hand=hand)
        if not res.get("plan"):
            return None
        done = self.execute(res["plan"], hand=hand)
        logger.info(f"[指挥NL] 「{text}」-> {done}")
        reply = res.get("reply") or ""
        return reply or ("好，照你说的做～" if done else "这个我没做成功…")


__all__ = ["Commander"]
