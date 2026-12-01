"""规划 Agent（决策通道）。

职责：拿结构化状态 -> 让 LLM 从受限动作集里选一个 -> 解析成 :class:`Command`。

性能与稳定约束（写死，防止雪崩）：

* 冷却：两次决策间隔不低于 ``min_interval``（硬下限 2 秒，默认 3 秒）；
* 输出：``max_tokens`` 由通道决定（默认 256，决策不需要长文）；
* 历史：只保留最近 ``max_history`` 轮（默认 4），强制截断；
* 兜底：输出非法 JSON 一律变 ``wait``；
* 退避：连续失败达阈值后暂停一段时间，避免死磕挂掉的服务；
* 记忆/目标：把代码维护的长期记忆与目标池拼进提示词，降低 token、减少幻觉。
"""

from __future__ import annotations

import time
from collections import deque

from loguru import logger

from game.action_set import Command, build_action_prompt, parse_command
from game.llm_channel import LLMChannel
from game.state import GameState

SYSTEM_PROMPT = """你是游戏操作规划器。你只能根据给定的结构化状态，从允许的动作列表里选一个动作。
严格规则：
1. 只输出一个 JSON 对象，不要任何解释文字、不要 markdown、不要 ``` 标记。
2. 只能使用允许的动作，禁止输出鼠标坐标或键盘按键名。
3. 目标是活下去、探索、靠近并击败敌人；没有合适动作时输出 {"action":"wait"}。
4. 输出必须是一行合法 JSON，例如 {"action":"move_left","duration":1.0}。

允许的动作：
__ACTIONS__
"""


class Planner:
    def __init__(self, channel: LLMChannel, min_interval: float = 3.0,
                 max_history: int = 4, state_max_chars: int = 1200,
                 memory=None, goals=None, max_failures: int = 3, backoff: float = 15.0,
                 metrics=None):
        self.channel = channel
        self.min_interval = max(2.0, float(min_interval))  # 硬下限 2 秒
        self.max_history = max(1, int(max_history))
        self.state_max_chars = state_max_chars
        self.memory = memory
        self.goals = goals
        self.max_failures = max(1, int(max_failures))
        self.backoff = max(1.0, float(backoff))
        self.metrics = metrics

        self._history: deque[tuple[str, str]] = deque(maxlen=self.max_history)
        self._last_call = 0.0
        self._fail_streak = 0
        self._paused_until = 0.0
        self.last_command = Command(action="wait")

    @property
    def paused(self) -> bool:
        return time.time() < self._paused_until

    def plan(self, state: GameState, force: bool = False,
             force_tactic: str = "", is_held=None) -> Command | None:
        # 通用规划器不使用 force_tactic/is_held（皇室战争那套），但必须接受，
        # 否则 GameController 传参时 TypeError 会杀死决策线程。
        now = time.time()
        if not force and now < self._paused_until:
            return None
        if not force and (now - self._last_call) < self.min_interval:
            return None
        self._last_call = now

        system = SYSTEM_PROMPT.replace("__ACTIONS__", build_action_prompt())
        user = self._build_user(state)
        text = self.channel.complete(system, user)
        command = parse_command(text)

        if self._is_failure(text, command):
            self._fail_streak += 1
            if self.metrics is not None:
                try:
                    self.metrics.log_parse_failure(text)
                except Exception:
                    pass
            if self._fail_streak >= self.max_failures:
                self._paused_until = time.time() + self.backoff
                logger.warning(
                    f"[规划] 连续 {self._fail_streak} 次失败，暂停 {self.backoff:.0f}s 决策。"
                )
                self._fail_streak = 0
        else:
            self._fail_streak = 0

        self._history.append((state.to_json(300), command.describe()))
        self.last_command = command
        logger.info(f"[规划] 指令：{command.describe()}")
        return command

    @staticmethod
    def _is_failure(text: str, command: Command) -> bool:
        if not text.strip():
            return True
        # 解析成 wait，但原文里根本没有 wait，说明是非法输出。
        return command.action == "wait" and "wait" not in text

    def _build_user(self, state: GameState) -> str:
        lines = []
        if self.memory is not None:
            ctx = self.memory.context()
            if ctx:
                lines.append(ctx)
        if self.goals is not None:
            lines.append(self.goals.context())
        lines.append("当前状态（JSON）：")
        lines.append(state.to_json(self.state_max_chars))
        if self._history:
            lines.append("最近决策：")
            for s, a in self._history:
                lines.append(f"- 状态 {s} -> {a}")
        lines.append("请输出下一步动作的 JSON：")
        return "\n".join(lines)
