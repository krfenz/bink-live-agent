"""游戏框架的抽象接口（只保留屏幕源，供 YOLO 兜底状态提取用）。"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ScreenSource(ABC):
    """屏幕采集源，返回 BGR 的 numpy 图像。"""

    def open(self) -> None:
        return None

    @abstractmethod
    def capture(self) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        return None
