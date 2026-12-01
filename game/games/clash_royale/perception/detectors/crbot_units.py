"""场上单位检测（crbot ONNX 95 类 + 阵营分类器）。

前置：把帧缩放到 crbot 标定的 :data:`geometry.CRBOT_SCREENSHOT`（368×652）。
坐标经 :func:`geometry.crbot_tile_to_norm` **修正 y 轴方向**（crbot tile_y=0 在我方）。
模型懒加载、可 ``release()`` 释放（省内存）。
"""

from __future__ import annotations

import os

from ... import katacr_data
from ...geometry import CRBOT_SCREENSHOT, crbot_tile_to_norm, norm_to_cell
from ..types import Observation
from .base import BaseDetector


class CrbotUnitDetector(BaseDetector):
    name = "crbot_units"

    def __init__(self, model_path: str | None = None, min_conf: float = 0.3):
        self._model_path = model_path
        self.min_conf = min_conf
        self._det = None
        self._failed = False

    def load(self) -> None:
        if self._det is not None or self._failed:
            return
        from ...vision.crbot.constants import MODELS_DIR
        from ...vision.crbot.detectors.unit_detector import UnitDetector

        path = self._model_path or os.path.join(MODELS_DIR, "units_M_480x352.onnx")
        self._det = UnitDetector(path, [])
        self._det.MIN_CONF = self.min_conf

    def detect(self, frame) -> list[Observation]:
        if self._failed:
            return []
        if self._det is None:
            try:
                self.load()
            except Exception:
                self._failed = True
                return []
        from PIL import Image

        img = Image.fromarray(frame).resize(CRBOT_SCREENSHOT, Image.BILINEAR)
        try:
            allies, enemies = self._det.run(img)
        except Exception:
            return []
        sw, sh = CRBOT_SCREENSHOT
        out: list[Observation] = []
        for units, team in ((allies, "ally"), (enemies, "enemy")):
            for u in units:
                l, t, r, b = u.position.bbox
                nx, ny = crbot_tile_to_norm(u.position.tile_x, u.position.tile_y)
                out.append(Observation(
                    kind="unit", value=katacr_data.norm_unit(u.unit.name),
                    conf=round(float(u.position.conf), 2),
                    bbox=(round(l / sw, 3), round(t / sh, 3),
                          round(r / sw, 3), round(b / sh, 3)),
                    team=team, source=self.name,
                    grid=norm_to_cell(nx, ny),
                    meta={"x": round(nx, 4), "y": round(ny, 4)},
                ))
        return out

    def release(self) -> None:
        self._det = None


__all__ = ["CrbotUnitDetector"]
