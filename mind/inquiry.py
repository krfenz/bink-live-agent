"""通用提问通道：任何子系统都能让 bink 开口问一个问题，并等到回答。

与具体领域无关——卡牌教学、界面探索求助、配置确认……都走这里。语音/打字
只是「回答」的两种来源，所以语音天然是通用通道，而不是对局教学的专属。

约定：

* ``ask(question, handler, ...)``：让 bink 把问题说出来，登记为「正在等回答」；
* ``resolve(text)``：把一句话交给提问方处理；提问方返回 ``False`` 表示「这不是
  对我这个问题的回答」，于是这句话继续走后面的环节（指挥 / 教学 / 闲聊）。
* 只保留一个待回答问题（新问题顶替旧问题）；超时自动作废。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from loguru import logger


@dataclass
class PendingQuestion:
    question: str
    handler: Callable[[str], object]
    kind: str = "general"
    ttl: float = 120.0
    created: float = field(default_factory=time.time)
    on_timeout: Callable[[], None] | None = None

    def expired(self, now: float | None = None) -> bool:
        return ((now or time.time()) - self.created) > self.ttl


class InquiryManager:
    """全局提问/回答中转站。BotEngine 写入，各子系统读取。"""

    def __init__(self, on_ask: Callable[[str], None] | None = None):
        self._lock = threading.Lock()
        self._pending: PendingQuestion | None = None
        self._on_ask = on_ask
        self.last_answer: str = ""

    # ------------------------------------------------------------------ 查询
    @property
    def pending(self) -> PendingQuestion | None:
        cb = None
        with self._lock:
            p = self._pending
            if p is None:
                return None
            if not p.expired():
                return p
            self._pending = None
            cb = p.on_timeout
        # 回调在锁外执行，避免回调里再调用 inquiry 造成死锁。
        if cb is not None:
            try:
                cb()
            except Exception:  # noqa: BLE001
                pass
        return None

    def waiting_for(self) -> str:
        p = self.pending
        return p.question if p is not None else ""

    # ------------------------------------------------------------------ 写入
    def ask(self, question: str, handler: Callable[[str], object], *,
            kind: str = "general", ttl: float = 120.0, speak: bool = True,
            on_timeout: Callable[[], None] | None = None) -> PendingQuestion:
        """让 bink 问一个问题；``handler(text)`` 收到回答，返回 False 表示拒收。"""
        q = PendingQuestion(question=question, handler=handler, kind=kind,
                            ttl=max(5.0, float(ttl)), on_timeout=on_timeout)
        with self._lock:
            self._pending = q
        logger.info(f"[提问] {question}")
        if speak and self._on_ask is not None:
            try:
                self._on_ask(question)
            except Exception:  # noqa: BLE001
                pass
        return q

    def resolve(self, text: str) -> bool:
        """把一句话交给当前提问方。返回 True 表示已被当成回答（要吞掉）。"""
        with self._lock:
            p = self._pending
            if p is None or p.expired():
                self._pending = None
                return False
            self._pending = None
        self.last_answer = text or ""
        try:
            result = p.handler(text)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[提问] 处理回答失败：{e}")
            return True
        # 提问方显式返回 False = 这句话不是回答，放它继续走后面的环节。
        return result is not False

    def cancel(self) -> None:
        with self._lock:
            self._pending = None


#: 全局单例：BotEngine 写入，各子系统读取。
inquiry = InquiryManager()
