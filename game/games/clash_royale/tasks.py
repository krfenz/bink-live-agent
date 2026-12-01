"""目标执行器（通用）。

**任务知识 = 世界模型里的数据**（:data:`model.DEFAULT_GOALS`），不是这里的指令。
本模块只做**通用执行**：读目标 -> 用界面图/OCR 到达并点击。加目标只往世界模型加数据。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from loguru import logger

from .model import DEFAULT_GOALS


@dataclass
class Task:
    name: str
    entry: list[str] = field(default_factory=list)   # 进入任务界面的入口文字（大厅导航等）
    steps: list[list[str]] = field(default_factory=list)  # 每步：候选文字，命中即点
    note: str = ""
    kind: str = "tap"          # tap（默认）/ learn_deck（调 DeckLabeler）/ copy_deck
    goal: str = ""             # 目标界面名（用学到的界面图 goto_screen 寻路）


def _task_from_spec(name: str, spec: dict) -> Task:
    return Task(name=name, entry=list(spec.get("entry", [])),
                steps=[list(s) for s in spec.get("steps", [])],
                note=spec.get("note", ""), kind=spec.get("kind", "tap"),
                goal=spec.get("goal", ""))


#: 兜底目标表（来自世界模型的默认数据；有 model 时以 model.goals 为准）。
DEFAULT_TASKS: dict[str, Task] = {k: _task_from_spec(k, v) for k, v in DEFAULT_GOALS.items()}


class TaskRunner:
    def __init__(self, observer, ask=None, deck_labeler=None, model=None, ui_skills=None):
        self.observer = observer
        self.ask = ask
        self.deck_labeler = deck_labeler
        self.model = model
        self.ui_skills = ui_skills
        self.tasks = dict(DEFAULT_TASKS)

    def run_ui_skill(self, name: str) -> dict:
        """执行「连麦教过的 UI 技能」——把学到的操作串进任务。"""
        if self.ui_skills is None:
            return {"ok": False, "detail": "无 UI 技能库"}
        key = self.ui_skills.find(name) or name
        return self.ui_skills.run(key, self.observer)

    # ------------------------------------------------------------------ 基础
    def _refresh(self, frame=None):
        """刷新界面观察（拿到最新 OCR 文字）。"""
        if self.observer is None:
            return None
        f = frame
        if f is None:
            f = self.observer.space.adb.screencap() if self.observer.space.adb else None
        if f is None:
            return None
        return self.observer.observe(f)

    def _has(self, keywords) -> bool:
        return self.observer.find_text(list(keywords)) is not None

    def _tap(self, keywords) -> bool:
        tb = self.observer.find_text(list(keywords))
        if tb is None:
            return False
        logger.info(f"[任务] 点文字「{tb.text}」@({tb.cx:.2f},{tb.cy:.2f})")
        from ui.actions import Action

        self.observer.act(Action(type="tap", x=tb.cx, y=tb.cy), source="task")
        return True

    def _dismiss(self, tries: int = 2) -> bool:
        """关掉挡路的弹窗/结算（关闭/确定/取消）。"""
        hit = False
        for _ in range(tries):
            self._refresh()
            if self._tap(["关闭", "确定", "取消", "知道了"]):
                hit = True
                time.sleep(1.2)
            else:
                break
        return hit

    def goto_lobby(self, tries: int = 3) -> bool:
        for _ in range(tries):
            self._refresh()
            if self._has(["对战", "开始战斗", "皇室令牌"]):
                return True
            self._dismiss(1)
            if self._tap(["对战", "返回", "大厅"]):
                time.sleep(1.5)
        return self._has(["对战"])

    def _open_menu(self) -> bool:
        """打开右上角菜单（找不到「菜单」文字就点右上角三横）。"""
        if self._tap(["菜单", "设置", "更多"]):
            time.sleep(1.2)
            return True
        from ui.actions import Action

        self.observer.act(Action(type="tap", x=0.935, y=0.128), source="task")
        time.sleep(1.2)
        return True

    def seek(self, entry, tries: int = 4) -> bool:
        """在当前界面 / 大厅 / 菜单里找入口文字并点击。"""
        for _ in range(tries):
            self._refresh()
            if self._tap(entry):
                time.sleep(1.5)
                return True
            if not self._has(["对战", "开始战斗"]):
                self.goto_lobby()
            self._open_menu()
        return False

    def goto_screen(self, name: str, max_hops: int = 8) -> bool:
        """用**学到的界面图**从当前界面导航到指定界面名（节点名来自 OCR 命名）。

        这就是「bink 自己摸索熟悉 UI」的回报：探索越多，越能按名字寻路。
        """
        g = self.observer.graph
        for _ in range(max_hops):
            self._refresh()
            cur = self.observer.current
            if cur is None:
                return False
            if cur.name == name or cur.id == name:
                return True
            target = name if name.startswith("s_") else g.find(name)
            if not target:
                return False
            keys = g.path(cur.id, target)
            if not keys:
                return False
            key = keys[0]
            if key.startswith("tap:"):
                text = key.split(":", 1)[1]
                if text and self._tap([text]):
                    time.sleep(1.6)
                    continue
            if key == "back":
                self.observer.back(source="task")
                time.sleep(1.2)
                continue
            return False
        return False

    def copy_deck(self) -> dict:
        """从皇室频道复制一套卡组：去卡组/频道 -> 找「复制/套用卡组」并点它。"""
        if self.deck_labeler is not None:
            try:
                self.deck_labeler._ensure_deck()
            except Exception:
                pass
        # 1) 先在当前界面找「复制/套用」
        for kw in ["复制卡组", "使用此卡组", "使用卡组", "套用", "复制", "应用", "替换"]:
            self._refresh()
            if self._tap([kw]):
                time.sleep(1.5)
                logger.info(f"[任务] 复制卡组：点「{kw}」")
                return {"ok": True, "tapped": kw, "task": "copy_deck"}
        # 2) 找频道/分享入口（翻菜单）
        self.seek(["皇室频道", "卡组分享", "推荐卡组", "皇室TV", "TV", "分享"])
        for kw in ["复制卡组", "复制", "套用", "使用此卡组", "使用卡组"]:
            self._refresh()
            if self._tap([kw]):
                time.sleep(1.5)
                return {"ok": True, "tapped": kw, "task": "copy_deck"}
        return {"ok": False, "detail": "未找到复制入口（需先探索学习）", "task": "copy_deck"}

    def _task(self, name: str) -> Task | None:
        """目标定义来自世界模型（数据）；没有 model 时用默认数据兜底。"""
        if self.model is not None:
            spec = self.model.get_goal(name)
            if spec:
                return _task_from_spec(name, spec)
        return DEFAULT_TASKS.get(name)

    # ------------------------------------------------------------------ 执行
    def run(self, name: str, max_step_wait: float = 1.5) -> dict:
        task = self._task(name)
        if task is None:
            return {"ok": False, "detail": f"未知目标 {name}"}
        logger.info(f"[任务] 开始：{task.note or name}")
        done = []

        # 0) 先清掉弹窗
        self._dismiss(2)

        # 0.5) 世界模型若已学到「该目标的操作在哪个界面」，先导航过去再点。
        if self.model is not None:
            loc = self.model.know(f"ui.goal.{name}")
            if isinstance(loc, dict) and loc.get("screen"):
                sid, text = loc["screen"], loc.get("text", "")
                self._refresh()
                cur = self.observer.current
                reached = (cur is not None and cur.id == sid)
                if not reached:
                    try:
                        reached = self.goto_screen(sid)
                    except Exception:
                        reached = False
                if reached and text:
                    logger.info(f"[任务] 世界模型指路：在 {sid} 点「{text}」")
                    self._tap([text])
                    time.sleep(max_step_wait)
                    return {"ok": True, "via": "world-model", "tapped": text, "task": name}

        # 特殊任务：自主认卡组（OCR 卡名）
        if task.kind == "learn_deck":
            if self.deck_labeler is None:
                return {"ok": False, "detail": "无 DeckLabeler", "task": name}
            labels = self.deck_labeler.learn()
            got = [v for v in labels.values() if v]
            if got and self.model is not None:
                try:
                    self.model.set_deck(got)   # 世界模型同步真实卡组
                except Exception:
                    pass
            return {"ok": bool(got), "learned": got, "task": name}

        # 特殊任务：从皇室频道复制卡组
        if task.kind == "copy_deck":
            return self.copy_deck()

        # 1) 入口：优先用学到的界面图按名字寻路；否则回大厅 + 关键词 + 菜单。
        if task.goal:
            self._refresh()
            if self.goto_screen(task.goal):
                logger.info(f"[任务] 已按界面图到达「{task.goal}」")
        if task.entry:
            self._refresh()
            if not self._has(task.entry):
                self.goto_lobby()
            self.seek(task.entry)

        # 2) 步骤
        for step in task.steps:
            self._refresh()
            if self._tap(step):
                done.append(step[0])
                time.sleep(max_step_wait)
            else:
                logger.info(f"[任务] 本步没找到按钮：{step}（可能不在该界面）")
        ok = bool(done)
        logger.info(f"[任务] 结束：{task.note or name} 完成步骤 {done}")
        return {"ok": ok, "done": done, "task": name}
