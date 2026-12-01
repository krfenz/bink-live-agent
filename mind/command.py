"""实时指挥通道：把用户的即时指令交给游戏执行器，**优先级高于自主决策**。

* :class:`Directive` —— 一条指令（放牌 / 留着 / 放开 / 强制战术 / 停手）。
* :class:`CommandChannel` —— 线程安全的中转站：
    - ``deploy`` 进一次性队列，由 GameController 每 tick 取一条执行；
    - ``hold`` / ``release`` / ``tactic`` / ``stop`` 是带 TTL 的覆盖状态，直接生效。

BotEngine 写入，GameController 读取；用全局单例 ``commands``。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Directive:
    kind: str                     # deploy / hold / release / tactic / stop
    card: str = ""
    x: float | None = None
    y: float | None = None
    lane: str = ""                # left / right / center
    tactic: str = ""              # defend / counter_push / spell_value / cycle
    ttl: float = 0.0              # 0=一次性；>0=覆盖时长（秒）
    source: str = "user"
    note: str = ""
    created: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "card": self.card, "x": self.x, "y": self.y,
                "lane": self.lane, "tactic": self.tactic, "ttl": self.ttl,
                "note": self.note}


class CommandChannel:
    """一个一次性指令队列 + 若干带 TTL 的覆盖状态。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._deploys: deque[Directive] = deque(maxlen=8)
        self._emotes: deque[Directive] = deque(maxlen=4)
        self._tasks: deque[Directive] = deque(maxlen=4)
        self._tactic: tuple[str, float] = ("", 0.0)   # (tactic, expire_at)
        self._holds: dict[str, float] = {}            # card -> expire_at
        self._stop_until = 0.0
        self.last: Directive | None = None

    # ------------------------------------------------------------------ 写入
    def push(self, d: Directive) -> None:
        now = time.time()
        with self._lock:
            self.last = d
            if d.kind == "deploy":
                self._deploys.append(d)
            elif d.kind == "emote":
                self._emotes.append(d)
            elif d.kind == "task":
                self._tasks.append(d)
            elif d.kind == "stop":
                self._stop_until = now + (d.ttl or 3.0)
                self._deploys.clear()
            elif d.kind == "tactic":
                self._tactic = (d.tactic, now + (d.ttl or 8.0))
            elif d.kind == "hold":
                self._holds[d.card] = now + (d.ttl or 20.0)
            elif d.kind == "release":
                self._holds.pop(d.card, None)
            self._holds = {c: e for c, e in self._holds.items() if e > now}

    def clear(self) -> None:
        with self._lock:
            self._deploys.clear()
            self._tactic = ("", 0.0)
            self._holds.clear()
            self._stop_until = 0.0

    # ------------------------------------------------------------------ 读取
    def next_deploy(self) -> Directive | None:
        with self._lock:
            return self._deploys.popleft() if self._deploys else None

    def next_emote(self) -> Directive | None:
        with self._lock:
            return self._emotes.popleft() if self._emotes else None

    def next_task(self) -> Directive | None:
        with self._lock:
            return self._tasks.popleft() if self._tasks else None

    def is_stopped(self) -> bool:
        with self._lock:
            return time.time() < self._stop_until

    def forced_tactic(self) -> str:
        with self._lock:
            tactic, expire = self._tactic
            return tactic if time.time() < expire else ""

    def is_held(self, card: str) -> bool:
        with self._lock:
            expire = self._holds.get(card)
            return bool(expire and time.time() < expire)

    def snapshot(self) -> dict:
        with self._lock:
            now = time.time()
            return {
                "pending": len(self._deploys),
                "stop": now < self._stop_until,
                "tactic": self._tactic[0] if now < self._tactic[1] else "",
                "holds": [c for c, e in self._holds.items() if e > now],
                "last": self.last.to_dict() if self.last else None,
            }


#: 全局单例：BotEngine 写入，GameController 读取。
commands = CommandChannel()
