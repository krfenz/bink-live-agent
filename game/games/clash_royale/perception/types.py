"""感知层数据契约：:class:`Observation`（检测器统一输出）。

所有检测器（无论用 ONNX / 模板 / 颜色）都只产出 :class:`Observation`，上层（融合、决策）
只认它，不关心底层算法。坐标约定：

* ``bbox`` 为**归一化** ``(x0,y0,x1,y1)``，``y`` 向下；
* ``grid`` 为竞技场网格 ``(gx,gy)``（可选，crbot 单位会直接给）；
* ``meta`` 放算法特有信息（如 crbot 的归一化 ``x,y``）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Observation:
    kind: str                       # unit / hand_card / next_card / elixir / tower / screen / ready
    value: Any = None
    conf: float = 1.0
    ts: float = field(default_factory=time.time)
    bbox: tuple[float, float, float, float] | None = None   # 归一化 x0,y0,x1,y1
    track_id: int | None = None
    team: str = ""                  # ally / enemy / ""
    source: str = ""                # 哪个检测器给的
    slot: int = -1                  # 手牌槽下标（hand_card 用）
    grid: tuple[int, int] | None = None                     # 竞技场网格
    meta: dict = field(default_factory=dict)


__all__ = ["Observation"]
