"""轻量事件总线：模块之间通过主题解耦（可选使用）。

话题约定：``user_said`` / ``game_state`` / ``game_event`` / ``command`` / ``spoken``。
订阅方在 :meth:`publish` 时同步调用（回调里别做重活）。
"""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Callable

from loguru import logger


class EventBus:
    def __init__(self):
        self._subs: dict[str, list[Callable]] = defaultdict(list)
        self._lock = threading.Lock()

    def subscribe(self, topic: str, fn: Callable) -> None:
        with self._lock:
            self._subs[topic].append(fn)

    def publish(self, topic: str, **data) -> None:
        with self._lock:
            subs = list(self._subs.get(topic, ())) + list(self._subs.get("*", ()))
        for fn in subs:
            try:
                fn(topic, data)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[事件总线] 订阅者处理 {topic} 失败：{e}")


#: 全局单例
bus = EventBus()
