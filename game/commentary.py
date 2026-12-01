"""吐槽/台词通道（与决策完全分离，且不阻塞决策）。

只有**事件触发**时才调用一次 LLM（受伤、拾取、击败、死亡…），并有独立冷却。
请求在**独立 worker 线程**里执行，绝不阻塞游戏决策循环。
产出直接交给现有的 TTS-RVC 链路播放。
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Callable

from loguru import logger

from game.events import GameEvent
from game.llm_channel import LLMChannel
from game.state import GameState

SYSTEM_PROMPT = """你是正在直播的虚拟主播「{bot_name}」，一边玩游戏一边和观众说话。
请根据刚发生的游戏事件，用一到两句口语化的中文吐槽或解说，活泼自然，不要复述数字，不要提“系统/状态/JSON”。
只输出台词本身，不要任何前缀、引号或解释。
"""


class CommentaryEngine:
    def __init__(self, channel: LLMChannel, persona: str = "", bot_name: str = "bink",
                 cooldown: float = 6.0, on_comment: Callable[[str], None] | None = None,
                 metrics=None):
        self.channel = channel
        self.persona = persona
        self.bot_name = bot_name
        self.cooldown = max(5.0, float(cooldown))  # 硬下限 5 秒
        self._on_comment = on_comment or (lambda text: None)
        self.metrics = metrics
        self._last_call = 0.0

        self._queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._stop.set()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ 生命周期
    def start(self) -> None:
        if not self._stop.is_set():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, daemon=True, name="CommentaryThread")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self._queue.put(None)
        except Exception:
            pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    # ------------------------------------------------------------------ 提交
    def say(self, text: str) -> None:
        """直接让角色说一句（走吐槽/语音通道，不经过 LLM 生成）。"""
        try:
            self._on_comment(text)
        except Exception:  # noqa: BLE001
            pass

    def submit(self, events: list[GameEvent], state: GameState, action: str = "") -> bool:
        """事件触发入口：非阻塞。冷却内直接丢弃，不排队堆积。"""
        if not events:
            return False
        now = time.time()
        if (now - self._last_call) < self.cooldown:
            return False
        self._last_call = now
        self._queue.put((events, state, action))
        return True

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if item is None:
                return
            events, state, action = item
            try:
                self._generate(events, state, action)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[吐槽] 生成失败：{e}")

    # ------------------------------------------------------------------ 生成
    def maybe_comment(self, events: list[GameEvent], state: GameState, action: str = "") -> str | None:
        """同步版本（测试/直接调用）。"""
        if not events:
            return None
        now = time.time()
        if (now - self._last_call) < self.cooldown:
            return None
        self._last_call = now
        return self._generate(events, state, action)

    def _generate(self, events: list[GameEvent], state: GameState, action: str = "") -> str | None:
        system = SYSTEM_PROMPT.format(bot_name=self.bot_name)
        if self.persona:
            system += f"\n人设：{self.persona}"
        event_text = "；".join(f"{e.kind}（{e.detail}）" for e in events)
        user = f"刚发生的事件：{event_text}\n"
        if action:
            user += f"你刚才的操作：{action}（说的时候要和你实际做的动作一致）\n"
        user += f"当前状态：{state.to_json(400)}\n请说一句："

        text = self.channel.complete(system, user)
        if text:
            logger.info(f"[吐槽] {text}")
            if self.metrics is not None:
                try:
                    self.metrics.log_comment(events, text)
                except Exception:
                    pass
            try:
                self._on_comment(text)
            except Exception:
                pass
            return text
        return None
