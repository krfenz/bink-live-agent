"""塔血检测。

* :class:`PhoneTowerDetector` —— **本机标定**：血条是亮色带、背景暗，用亮度找条 + 填充比例。
  坐标为本机（1080×2400）归一化实测值，见 :data:`TOWER_BARS`；抗画幅比差异（不做缩放）。
* :class:`CrbotTowerDetector` —— crbot 颜色边界法（保留给 16:9 设备/参考用）。
"""

from __future__ import annotations

import re
import time

import numpy as np

from ...geometry import CRBOT_SCREENSHOT
from ..types import Observation
from .base import BaseDetector

#: 塔血**数字**的 OCR 区域（相对画面归一化）——比亮度条准，且是真实血量。
TOWER_HP_REGIONS: dict[str, tuple[float, float, float, float]] = {
    "en_left": (0.06, 0.10, 0.32, 0.19),
    "en_right": (0.68, 0.10, 0.94, 0.19),
    "my_left": (0.06, 0.58, 0.32, 0.68),
    "my_right": (0.68, 0.58, 0.94, 0.68),
}

_NUM_RE = re.compile(r"^\d{3,4}$")

_KEYS = {
    "left_ally_princess_hp": "my_left",
    "right_ally_princess_hp": "my_right",
    "left_enemy_princess_hp": "en_left",
    "right_enemy_princess_hp": "en_right",
}

#: 本机（1080×2400）4 座公主塔血条的实测位置：key -> (行 y, 左 x, 右 x)，均为归一化。
TOWER_BARS: dict[str, tuple[float, float, float]] = {
    "my_left": (0.6175, 0.100, 0.379),
    "my_right": (0.6175, 0.619, 0.899),
    "en_left": (0.1540, 0.100, 0.379),
    "en_right": (0.1520, 0.619, 0.899),
}

_BRIGHT = 110.0   # 亮像素阈值（血条亮、背景暗）
_Y_SLACK = 0.020  # 行方向搜索余量


class PhoneTowerDetector(BaseDetector):
    """按本机标定测血条填充比例（0~1）；读不到就不产出（**绝不报 0=塔爆**）。"""

    name = "crbot_towers"   # 复用重量检测器名字（省内存/按需启动逻辑一致）

    def __init__(self, bars: dict | None = None, use_ocr: bool = True,
                 ocr_interval: float = 1.0):
        self.bars = bars or TOWER_BARS
        self.use_ocr = use_ocr
        self.ocr_interval = max(0.2, float(ocr_interval))
        self._ocr = None
        self._last_ocr = 0.0
        self._hp: dict[str, int] = {}       # 最近一次 OCR 到的血量
        self._full: dict[str, int] = {}     # 满血基线（本局见过的最大值）

    def _reader(self):
        if self._ocr is None:
            from ui.ocr import shared_reader

            self._ocr = shared_reader()
        return self._ocr

    def _read_hp(self, frame) -> None:
        """OCR 四座塔的血量数字（节流），更新 ``_hp`` / ``_full``。"""
        try:
            reader = self._reader()
        except Exception:
            return
        H, W = frame.shape[:2]
        for key, (x0, y0, x1, y1) in TOWER_HP_REGIONS.items():
            try:
                crop = frame[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)]
                if crop.size == 0:
                    continue
                vals = []
                for t in reader.read(crop):
                    s = (t.text or "").replace(" ", "")
                    if _NUM_RE.match(s):
                        vals.append(int(s))
                if not vals:
                    continue
                v = max(vals)                 # 取 4 位血量，避开等级「11」
                self._hp[key] = v
                self._full[key] = max(self._full.get(key, 0), v)
            except Exception:
                continue

    def detect(self, frame) -> list[Observation]:
        if self.use_ocr and frame is not None:
            now = time.time()
            if (now - self._last_ocr) >= self.ocr_interval:
                self._last_ocr = now
                self._read_hp(frame)
        # 亮度兜底保证四座塔都有值；OCR 有结果的就用**真实血量比**覆盖。
        out = {o.meta.get("key", "?"): o for o in self._detect_brightness(frame)}
        for key, v in self._hp.items():
            full = self._full.get(key) or v or 1
            out[key] = Observation(kind="tower", value=round(min(1.0, v / full), 3),
                                   source=self.name, meta={"key": key})
        return list(out.values())

    def _detect_brightness(self, frame) -> list[Observation]:
        """OCR 拿不到时的兜底：亮度条填充比例。"""
        a = np.asarray(frame)
        if a.ndim == 3:
            a = a.mean(axis=2)
        a = a.astype(np.float32)
        H, W = a.shape[:2]
        out: list[Observation] = []
        for key, (ny, nx0, nx1) in self.bars.items():
            y0, y1 = max(0, int((ny - _Y_SLACK) * H)), min(H, int((ny + _Y_SLACK) * H))
            x0, x1 = max(0, int(nx0 * W)), min(W, int(nx1 * W))
            if y1 <= y0 or x1 <= x0:
                continue
            sub = a[y0:y1, x0:x1]
            rows = (sub > _BRIGHT).mean(axis=1)
            by = y0 + int(np.argmax(rows))
            band = a[max(0, by - 1):by + 2, x0:x1].mean(axis=0)
            bright = band > _BRIGHT
            if int(bright.sum()) < 5:      # 血条没读到 -> 未知，不产出
                continue
            # 填充比例：以「整条宽」为满，实测满血约 0.93，归一化并截断到 1.0
            fill = min(1.0, float(bright.mean()) / 0.93)
            out.append(Observation(kind="tower", value=round(fill, 3),
                                   source=self.name, meta={"key": key}))
        return out


class CrbotTowerDetector(BaseDetector):
    name = "crbot_towers"

    def __init__(self):
        self._num = None
        self._failed = False

    def load(self) -> None:
        if self._num is not None or self._failed:
            return
        from ...vision.crbot.detectors.number_detector import NumberDetector

        self._num = NumberDetector()

    def detect(self, frame) -> list[Observation]:
        if self._failed:
            return []
        if self._num is None:
            try:
                self.load()
            except Exception:
                self._failed = True
                return []
        from PIL import Image

        img = Image.fromarray(frame).resize(CRBOT_SCREENSHOT, Image.BILINEAR)
        try:
            numbers = self._num.run(img)
        except Exception:
            return []
        out: list[Observation] = []
        for attr, key in _KEYS.items():
            det = getattr(numbers, attr, None)
            if det is None:
                continue
            val = float(det.number)
            if val < 0:   # -1 = 血条没读到（未知），别当成 0（塔爆）
                continue
            out.append(Observation(kind="tower", value=round(val, 3),
                                   source=self.name, meta={"key": key}))
        return out

    def release(self) -> None:
        self._num = None


__all__ = ["PhoneTowerDetector", "CrbotTowerDetector", "TOWER_BARS"]
