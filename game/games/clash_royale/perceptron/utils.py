"""感知/特征工具（对齐 KataCR ``policy/perceptron/utils.py``）。

* 几何：``xyxy2center`` / ``xyxy2sub`` / ``extract_img``（沿用 bink 的 ``geometry`` 网格）；
* :class:`PositionFinder` —— **同一格唯一化**（参考同款）：多个单位落到同一格时，
  后者就近挪到最近的空格，避免特征互相覆盖。
"""

from __future__ import annotations

import numpy as np

GRID_H, GRID_W = 32, 18


def xyxy2center(xyxy) -> np.ndarray:
    x0, y0, x1, y1 = [float(v) for v in xyxy]
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2], np.float32)


def xyxy2sub(xyxy, sub) -> np.ndarray:
    """``sub`` 为相对 ``xyxy`` 的 (x0,y0,x1,y1) 比例；返回绝对像素框。"""
    x0, y0, x1, y1 = [float(v) for v in xyxy]
    w, h = x1 - x0, y1 - y0
    s = np.asarray(sub, np.float32)
    delta = s * np.array([w, h, w, h], np.float32)
    return np.array([x0, y0, x0, y0], np.float32) + delta


def extract_img(img: np.ndarray, xyxy, target_size: tuple[int, int] | None = None) -> np.ndarray:
    """按像素框裁剪（可选缩放到 ``target_size``）。"""
    x0, y0, x1, y1 = [int(v) for v in xyxy]
    H, W = img.shape[:2]
    x0, x1 = max(0, min(W, x0)), max(0, min(W, x1))
    y0, y1 = max(0, min(H, y0)), max(0, min(H, y1))
    crop = img[y0:y1, x0:x1]
    if target_size is not None and crop.size:
        from PIL import Image

        crop = np.asarray(Image.fromarray(crop).resize(target_size))
    return crop


def edit_distance(s1: str, s2: str) -> int:
    """Levenshtein 距离（卡名容错匹配用）。"""
    m, n = len(s1) + 1, len(s2) + 1
    tbl = [[0] * n for _ in range(m)]
    for i in range(m):
        tbl[i][0] = i
    for j in range(n):
        tbl[0][j] = j
    for i in range(1, m):
        for j in range(1, n):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            tbl[i][j] = min(tbl[i][j - 1] + 1, tbl[i - 1][j] + 1, tbl[i - 1][j - 1] + cost)
    return tbl[m - 1][n - 1]


class PositionFinder:
    """把一个（可能重复的）网格坐标映射到**唯一**格点（参考 ``PositionFinder``）。"""

    def __init__(self, rows: int = GRID_H, cols: int = GRID_W):
        self.used = np.zeros((rows, cols), np.bool_)
        self.rows, self.cols = rows, cols
        yy, xx = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
        self.center = np.stack([yy, xx], -1).astype(np.float32) + 0.5   # (r, c, 2)

    def find_near_pos(self, gy: float, gx: float) -> tuple[int, int]:
        y = int(np.clip(round(gy), 0, self.rows - 1))
        x = int(np.clip(round(gx), 0, self.cols - 1))
        if self.used[y, x]:
            avail = ~self.used
            if not avail.any():
                return y, x
            pts = self.center[avail]
            d = ((pts[:, 0] - gy) ** 2 + (pts[:, 1] - gx) ** 2)
            idx = np.argwhere(avail)[int(np.argmin(d))]
            y, x = int(idx[0]), int(idx[1])
        self.used[y, x] = True
        return y, x


__all__ = ["xyxy2center", "xyxy2sub", "extract_img", "edit_distance", "PositionFinder"]
