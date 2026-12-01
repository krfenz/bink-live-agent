"""后台感知线程 + 状态 mailbox。

借鉴 KataCR ``SARDaemon`` 的隔离思路：感知在独立线程跑，主循环只读**最新**状态，
慢帧自动被覆盖丢弃，不再串行阻塞决策。

线程（而非进程）即可：本项目只有 onnxruntime 推理，会释放 GIL，且线程不复制模型内存。
"""

from __future__ import annotations

import threading
import time

from loguru import logger


class StateMailbox:
    """线程安全的「最新状态」单槽。"""

    def __init__(self):
        self._state = None
        self._ts = 0.0
        self._lock = threading.Lock()
        self.seq = 0

    def put(self, state) -> None:
        with self._lock:
            self._state = state
            self._ts = time.time()
            self.seq += 1

    def get(self):
        with self._lock:
            return self._state

    @property
    def age(self) -> float:
        with self._lock:
            return time.time() - self._ts if self._ts else 1e9

    def clear(self) -> None:
        with self._lock:
            self._state = None
            self._ts = 0.0


class PerceptionWorker(threading.Thread):
    """不断调用 ``extractor.read()``，把最新非空状态放进 :class:`StateMailbox`。"""

    def __init__(self, extractor, interval: float = 0.05):
        super().__init__(daemon=True, name="PerceptionWorker")
        self.extractor = extractor
        self.interval = max(0.0, float(interval))
        self.mailbox = StateMailbox()
        self._stop_evt = threading.Event()
        self._stop_evt.set()
        self.errors = 0

    def start(self) -> None:
        if not self._stop_evt.is_set():
            return
        self._stop_evt.clear()
        # 先启动采集（stream 需要），再开线程。
        if hasattr(self.extractor, "open"):
            try:
                self.extractor.open()
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[感知] 启动采集失败：{e}")
        super().start()
        logger.info("[感知] 后台线程已启动。")

    def run(self) -> None:
        while not self._stop_evt.is_set():
            try:
                state = self.extractor.read()
            except Exception as e:  # noqa: BLE001
                self.errors += 1
                logger.debug(f"[感知] 读取失败（{self.errors}）：{e}")
                state = None
            # 无论是否有状态都写入（含 None）：让主循环能及时看到「不在对局」。
            self.mailbox.put(state)
            time.sleep(self.interval)

    def state(self):
        """取最新状态（可能为 None）。"""
        return self.mailbox.get()

    def stop(self) -> None:
        was = not self._stop_evt.is_set()
        self._stop_evt.set()
        if was and self.is_alive():
            self.join(timeout=2.0)
        self.mailbox.clear()


__all__ = ["StateMailbox", "PerceptionWorker"]
