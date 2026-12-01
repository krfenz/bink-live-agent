"""屏幕采集实现。"""

from __future__ import annotations

import numpy as np
from loguru import logger

from game.base import ScreenSource


class NullScreenSource(ScreenSource):
    """空屏幕源：返回纯黑画面（用于框架/测试）。"""

    def __init__(self, width: int = 640, height: int = 360):
        self.width = width
        self.height = height

    def capture(self) -> np.ndarray:
        return np.zeros((self.height, self.width, 3), dtype=np.uint8)


class MssScreenSource(ScreenSource):
    """基于 mss 的屏幕采集（懒加载，未安装时抛错）。"""

    def __init__(self, monitor: int = 1):
        self.monitor = monitor
        self._sct = None

    def open(self) -> None:
        try:
            import mss  # type: ignore
        except Exception as e:  # noqa: BLE001
            raise RuntimeError("未安装 mss，无法采集屏幕。请先 `pip install mss`。") from e
        self._sct = mss.mss()

    def capture(self) -> np.ndarray:
        if self._sct is None:
            self.open()
        shot = self._sct.grab(self._sct.monitors[self.monitor])
        frame = np.asarray(shot, dtype=np.uint8)  # BGRA
        return frame[:, :, :3]

    def close(self) -> None:
        try:
            if self._sct is not None:
                self._sct.close()
        except Exception:
            pass
        self._sct = None
