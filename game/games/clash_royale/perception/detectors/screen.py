"""界面粗判：lobby / result / in_game / unknown。

（原 ``vision/reading.py::detect_screen`` 迁移至此；``vision.reading`` 仍 re-export 兼容。）
"""

from __future__ import annotations

from ..types import Observation
from .base import BaseDetector
from .elixir import read_elixir


def detect_screen(frame) -> str:
    """粗判界面：lobby / result / in_game / unknown（只看底部中键颜色 + 圣水条）。"""
    if frame is None:
        return "unknown"
    import numpy as np

    h, w = frame.shape[:2]
    x0, y0, x1, y1 = int(0.40 * w), int(0.79 * h), int(0.60 * w), int(0.85 * h)
    patch = frame[y0:y1, x0:x1].astype(int)
    if patch.size == 0:
        return "unknown"
    r = patch[:, :, 0].mean()
    g = patch[:, :, 1].mean()
    b = patch[:, :, 2].mean()
    # 圣水条只在对局里存在——**最强信号，先判**（否则底部中间的蓝色国王塔/水面会被误判 result）。
    if read_elixir(frame) is not None:
        return "in_game"
    if r > 170 and g > 130 and b < 120:
        return "lobby"
    if b > 160 and b > r + 30 and g > 100:
        return "result"
    return "unknown"


class ScreenDetector(BaseDetector):
    name = "screen"

    def detect(self, frame) -> list[Observation]:
        return [Observation(kind="screen", value=detect_screen(frame), source=self.name)]


__all__ = ["detect_screen", "ScreenDetector"]
