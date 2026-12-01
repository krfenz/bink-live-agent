"""界面导航 / 恢复策略：遇到认不出的界面时，自己想办法回得去。

优先级：

1. **按图寻路**：若界面图里有到目标（默认大厅）的路径，走第一步；
2. **安全探索**：没路径就试一组「安全动作」——返回、上下滚动、点安全区的元素
   （底部导航 / 顶栏 / 两侧图标），每个界面每种动作只试一次；
3. **卡住求助**：同一界面反复推不动，就用 :class:`~mind.inquiry.InquiryManager`
   开口问主播（“这个界面点哪里能回去”），并按回答执行。

只接管 ``unknown`` 界面；lobby / result / 对局 仍交给原有 OpsFSM。
"""

from __future__ import annotations

import time

from loguru import logger

from ui.actions import Action


def action_from_key(key: str) -> Action | None:
    """把界面图里的动作 key 还原成 :class:`Action`。"""
    if not key:
        return None
    if ":" not in key:
        return Action(type=key) if key in ("back", "wait") else None
    atype, rest = key.split(":", 1)
    if atype in ("scroll", "fling", "swipe"):
        return Action(type=atype, direction=rest or "down")
    if atype in ("tap", "long_press"):
        if "," in rest:
            try:
                x, y = (float(v) for v in rest.split(",", 1))
                return Action(type=atype, x=x, y=y)
            except ValueError:
                pass
        return Action(type=atype, target=rest)
    return None


class Navigator:
    def __init__(self, observer, ask=None, goal_name: str = "lobby",
                 cooldown: float = 1.2, max_stuck: int = 4, on_event=None,
                 home_actions: list | None = None):
        self.obs = observer
        self.graph = observer.graph
        self.ask = ask
        self.goal_name = goal_name
        self.cooldown = max(0.3, float(cooldown))
        self.max_stuck = max(1, int(max_stuck))
        self.on_event = on_event
        #: 已知「回主界面」的动作（(key, Action)），由游戏层按知识库提供，优先尝试。
        self.home_actions = list(home_actions or [])
        self.status = "空闲"
        self._last = 0.0
        self._last_screen = ""
        self._tried: dict[str, set[str]] = {}
        self._stuck = 0
        self._asking = False

    # ------------------------------------------------------------------ 判定
    def should_take_over(self, coarse_screen: str) -> bool:
        return coarse_screen == "unknown"

    # ------------------------------------------------------------------ 主步
    def step(self, coarse_screen: str = "unknown", frame=None) -> bool:
        node = self.obs.current
        if node is None:
            return False
        if node.id != self._last_screen:
            self._last_screen = node.id
            self._stuck = 0
            self._asking = False
        now = time.time()
        if now - self._last < self.cooldown:
            return True

        # 1) 按图寻路回目标
        goal = self.graph.find(self.goal_name)
        if goal and goal != node.id:
            keys = self.graph.path(node.id, goal)
            if keys:
                action = action_from_key(keys[0])
                if action is not None:
                    self._last = now
                    self.status = f"按图回{self.goal_name}"
                    self.obs.act(action, source="nav")
                    return True

        # 2) 安全探索
        cand = self._next_candidate(node)
        if cand is not None:
            key, action = cand
            self._last = now
            self.status = f"探索 {key}"
            self.obs.act(action, source="nav")
            return True

        # 3) 一轮候选都试过仍无进展：先允许重试，累计 max_stuck 轮才求助。
        #    （_stuck 只在界面变化时清零，重试期间不清，否则永远到不了阈值。）
        self._stuck += 1
        if self._stuck < self.max_stuck:
            self._tried.pop(node.id, None)
            self.status = f"重试 {self._stuck}/{self.max_stuck}"
            return True
        if self.ask is not None and not self._asking:
            self._asking = True
            self.status = "卡住，求助中"
            q = "这个界面我有点认不出来，点哪里能回去呀？（可以说：点右下角 / 往下滑 / 返回）"
            logger.info(f"[导航] 卡在 {node.id}，向主播求助")
            try:
                self.ask(q, handler=self._on_answer, kind="ui", ttl=90.0)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[导航] 求助失败：{e}")
        return True

    # ------------------------------------------------------------------ 候选
    def _next_candidate(self, node):
        tried = self._tried.setdefault(node.id, set())
        # 1) 已知「回主界面」动作优先（底部导航/标签/弹窗X），再退回/滚动，最后才点检测到的元素。
        candidates: list[tuple[str, Action]] = list(self.home_actions) + [
            ("back", Action(type="back")),
            ("scroll:down", Action(type="scroll", direction="down")),
            ("scroll:up", Action(type="scroll", direction="up")),
        ]
        # 安全区元素：底部导航 / 顶栏 / 两侧图标（避免点到中间的消费类内容）
        for e in sorted(self.obs.current_elements, key=lambda x: -x.score):
            cx, cy = e.center
            safe = cy > 0.90 or cy < 0.13 or cx > 0.85 or cx < 0.12
            if not safe:
                continue
            label = e.name or e.eid
            key = f"tap:{label}"
            candidates.append((key, Action(type="tap", target=label)))
        for key, action in candidates:
            if key in tried:
                continue
            tried.add(key)
            return key, action
        return None

    # ------------------------------------------------------------------ 回答
    def _on_answer(self, text: str) -> bool:
        """把主播的语音/文字回答变成一次动作。返回 True 表示已执行。"""
        self._asking = False
        self._stuck = 0
        node = self.obs.current
        if node is not None:
            self._tried.pop(node.id, None)   # 允许按新线索重新探索
        t = (text or "").strip()
        if not t:
            return False
        action = self._parse_answer(t)
        if action is None:
            logger.info(f"[导航] 收到回答但没听懂：{t}")
            return False
        logger.info(f"[导航] 按回答执行：{action.describe()}（原话：{t}）")
        self.obs.act(action, source="ask")
        return True

    def _parse_answer(self, t: str) -> Action | None:
        # 先看有没有直接点名当前界面的元素
        for e in self.obs.current_elements:
            if e.name and e.name in t:
                return Action(type="tap", target=e.name)
        if any(k in t for k in ("返回", "退出", "back", "后退")):
            return Action(type="back")
        down = any(k in t for k in ("往下", "下滑", "下划", "下拉", "向下"))
        up = any(k in t for k in ("往上", "上滑", "上划", "上拉", "向上"))
        if any(k in t for k in ("滑", "滚", "翻")) or down or up:
            return Action(type="scroll", direction="down" if down else "up")
        # 角落点击
        corners = {
            "右下": (0.85, 0.93), "左下": (0.15, 0.93),
            "右上": (0.88, 0.14), "左上": (0.12, 0.14),
            "中间": (0.5, 0.5),
        }
        for kw, (x, y) in corners.items():
            if kw in t:
                return Action(type="tap", x=x, y=y)
        return None

    def summary(self) -> dict:
        return {"status": self.status, "stuck": self._stuck, "asking": self._asking}
