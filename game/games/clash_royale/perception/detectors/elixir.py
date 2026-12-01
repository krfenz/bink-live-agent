"""圣水条检测：底部紫色填充比例 -> 0~10（纯颜色，零依赖）。

（原 ``vision/reading.py::read_elixir`` 迁移至此；``vision.reading`` 仍 re-export 兼容。）
"""

from __future__ import annotations

from ..types import Observation
from .base import BaseDetector


def read_elixir(frame):
    """圣水条：底部紫色填充比例 → 0~10；不是圣水条返回 None（大厅/结算等）。

    1. 整条是否带洋红/紫色调（不管亮暗）——空条也是暗紫，只有大厅/结算才不是紫；
    2. 已填部分是**亮**紫、未填是暗紫，据此数填充比例（取最右填充边界，容忍分段线）。
    """
    import numpy as np

    from ...geometry import ELIXIR_BAR

    if frame is None:
        return None
    h, w = frame.shape[:2]
    x1, x2 = int(ELIXIR_BAR[0] * w), int(ELIXIR_BAR[2] * w)
    y1, y2 = int(ELIXIR_BAR[1] * h), int(ELIXIR_BAR[3] * h)
    band = frame[y1:y2, x1:x2].astype(int)
    if band.size == 0:
        return None
    r, g, b = band[:, :, 0], band[:, :, 1], band[:, :, 2]
    magenta = (b > g + 15) & (r > g + 5)
    if magenta.mean() < 0.5:
        return None
    bright = (r > 170) & (b > 170) & (g < 205)
    cols = bright.mean(axis=0) > 0.5
    if not cols.any():
        return 0.0
    n = cols.shape[0]
    closed = cols.copy()
    for i in range(n):
        if not closed[i]:
            lo, hi = max(0, i - 4), min(n, i + 5)
            if cols[lo:hi].any():
                closed[i] = True
    idx = np.where(closed)[0]
    frac = (idx.max() + 1) / n
    return round(min(frac, 1.0) * 10, 1)


class ElixirDetector(BaseDetector):
    name = "elixir"

    def detect(self, frame) -> list[Observation]:
        v = read_elixir(frame)
        return [] if v is None else [Observation(kind="elixir", value=float(v),
                                                 source=self.name)]


__all__ = ["read_elixir", "ElixirDetector"]
