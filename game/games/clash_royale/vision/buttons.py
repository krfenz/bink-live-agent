"""按钮定位（**只在学习阶段用**）：模板 NCC 匹配找按钮中心。

学完就把坐标写进 ``calibration.json``；之后 :class:`OpsFSM` 直接点固定坐标，
不再调用这里——这就是「肌肉记忆」：先识图学，学完靠默认位置。

模板放 ``assets/buttons/<kind>.png``（从游戏里截）。搜索时按 :data:`SCALE` 缩小，
在 :data:`REGIONS` 区域内滑动做归一化互相关，抗颜色/光照变化，也能区分弹窗。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

BUTTONS_DIR = Path(__file__).resolve().parent / "assets" / "buttons"

#: 每种按钮的搜索区域 (x0, y0, x1, y1)，屏幕归一化
REGIONS = {
    "battle": (0.25, 0.74, 0.75, 0.88),
    "dismiss": (0.28, 0.77, 0.72, 0.87),
    "popup_x": (0.82, 0.12, 0.98, 0.28),
}

THRESHOLD = 0.60
#: 每种按钮各自的匹配阈值（弹窗 X 容易和红色横幅撞，要求更高）
THRESHOLDS = {"battle": 0.70, "dismiss": 0.70, "popup_x": 0.82}
SCALE = 0.25
STEP = 2


def _gray(img) -> np.ndarray:
    from PIL import Image

    g = img.convert("L")
    w = max(1, int(g.width * SCALE))
    h = max(1, int(g.height * SCALE))
    return np.asarray(g.resize((w, h), Image.BILINEAR), dtype=np.float32)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6
    return float((a * b).sum() / denom)


@lru_cache(maxsize=None)
def _tmpl(kind: str) -> np.ndarray:
    from PIL import Image

    return _gray(Image.open(BUTTONS_DIR / f"{kind}.png"))


def locate(frame: np.ndarray, kind: str):
    """返回 (归一化中心 [x, y], 匹配分)；低于阈值返回 (None, 分)。"""
    from PIL import Image

    h, w = frame.shape[:2]
    x0f, y0f, x1f, y1f = REGIONS[kind]
    x0, y0 = int(x0f * w), int(y0f * h)
    region = frame[y0:int(y1f * h), x0:int(x1f * w)]
    R = _gray(Image.fromarray(region))
    T = _tmpl(kind)
    th, tw = T.shape
    if R.shape[0] < th or R.shape[1] < tw:
        return None, 0.0
    best = (-2.0, 0, 0)
    for yy in range(0, R.shape[0] - th + 1, STEP):
        for xx in range(0, R.shape[1] - tw + 1, STEP):
            s = _ncc(R[yy:yy + th, xx:xx + tw], T)
            if s > best[0]:
                best = (s, xx, yy)
    s, xx, yy = best
    if s < THRESHOLDS.get(kind, THRESHOLD):
        return None, round(s, 3)
    cx = (x0 + (xx + tw / 2) / SCALE) / w
    cy = (y0 + (yy + th / 2) / SCALE) / h
    return [round(float(cx), 4), round(float(cy), 4)], round(s, 3)
