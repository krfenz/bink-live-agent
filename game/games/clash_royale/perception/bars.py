"""单位血条读数（对标 KataCR 的 bar 特征，bink 用**颜色比例**替代 bar 图像）。

对每个单位，取其 bbox **上方**一条横带，检测彩色血条（友方蓝 / 敌方红）的填充比例，
得到 0~1 的血量比，挂到 :class:`~.types.Observation.meta`（``hp``）。读不到就返回 None
（上层按未知处理），**绝不瞎报**。

> 参考用 ``bar1/bar2`` 图像通道（192 维）表达血量；bink 用单个标量血量比，
> 语义等价、体积更小。护盾（第二血条）暂未实现，返回 None。
"""

from __future__ import annotations

import numpy as np

#: 血条搜索带（相对 bbox 高度）：上方 0.40 到内部 0.10。
_BAND_UP = 0.40
_BAND_DOWN = 0.10
#: 彩色阈值（RGB）：饱和度 / 亮度下限。
_SAT_MIN = 45
_VAL_MIN = 60
#: 一行至少这么多比例是彩色，才认为找到血条。
_ROW_COV_MIN = 0.12


def _row_fill(row: np.ndarray) -> float:
    """一行彩色像素从左起的填充比例（血条从左往右填充）。"""
    idx = np.where(row)[0]
    if len(idx) < 2:
        return 0.0
    return float((int(idx.max()) + 1) / row.shape[0])


def read_unit_hp(frame, bbox, team: str = "") -> float | None:
    """读单位血量比（0~1）；读不到返回 None。

    ``frame`` 为 RGB ndarray，``bbox`` 为归一化 ``(x0,y0,x1,y1)``。
    """
    if frame is None or bbox is None:
        return None
    a = np.asarray(frame)
    if a.ndim != 3 or a.shape[2] < 3:
        return None
    H, W = a.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in bbox]
    if x1 <= x0 or y1 <= y0:
        return None
    bh = y1 - y0
    px0 = max(0, int(x0 * W))
    px1 = min(W, int(x1 * W))
    py0 = max(0, int((y0 - _BAND_UP * bh) * H))
    py1 = min(H, int((y0 + _BAND_DOWN * bh) * H))
    if px1 - px0 < 4 or py1 - py0 < 2:
        return None
    strip = a[py0:py1, px0:px1].astype(np.int16)
    r, g, b = strip[..., 0], strip[..., 1], strip[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    colored = ((mx - mn) > _SAT_MIN) & (mx > _VAL_MIN)
    row_cov = colored.mean(axis=1)
    if float(row_cov.max()) < _ROW_COV_MIN:
        return None
    row = colored[int(np.argmax(row_cov))]
    fill = _row_fill(row)
    if fill <= 0.0:
        return None
    return round(min(1.0, fill), 3)


def read_unit_bars(frame, bbox, team: str = "") -> tuple[float | None, float | None]:
    """返回 ``(hp, shield)``；护盾暂不支持（None）。"""
    return read_unit_hp(frame, bbox, team), None


def read_unit_bar_images(frame, bbox, team: str = ""):
    """裁单位血条为 **24×8 灰度图**（对齐参考的 bar 通道，值 0~255）；读不到返回 (None, None)。

    参考用 bar1/bar2 图像（各 192 维）表达血量/护盾；这里取 bbox 上方血条带，
    定位到血条行后裁一条 ~8 行高的带，缩放到 24×8 灰度。
    """
    if frame is None or bbox is None:
        return None, None
    a = np.asarray(frame)
    if a.ndim != 3 or a.shape[2] < 3:
        return None, None
    H, W = a.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in bbox]
    if x1 <= x0 or y1 <= y0:
        return None, None
    bh = y1 - y0
    px0 = max(0, int(x0 * W))
    px1 = min(W, int(x1 * W))
    py0 = max(0, int((y0 - _BAND_UP * bh) * H))
    py1 = min(H, int((y0 + _BAND_DOWN * bh) * H))
    if px1 - px0 < 4 or py1 - py0 < 2:
        return None, None
    strip = a[py0:py1, px0:px1].astype(np.int16)
    r, g, b = strip[..., 0], strip[..., 1], strip[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    colored = ((mx - mn) > _SAT_MIN) & (mx > _VAL_MIN)
    row_cov = colored.mean(axis=1)
    if float(row_cov.max()) < _ROW_COV_MIN:
        return None, None
    ry = int(np.argmax(row_cov))
    band = a[max(0, py0 + ry - 3): py0 + ry + 5, px0:px1]
    if band.size == 0:
        return None, None
    try:
        from PIL import Image

        img = Image.fromarray(np.ascontiguousarray(band)).convert("L").resize((24, 8), Image.BILINEAR)
        return np.asarray(img, np.uint8), None
    except Exception:
        return None, None


def bar_from_box(frame, bbox) -> np.ndarray | None:
    """按**检测到的血条框**裁 24×8 灰度（对齐参考 `dataset.cvt_bar`）。

    参考用检测器的 bar 框 ``extract_img`` 后 ``cv2.resize((24,8))`` + ``RGB2GRAY``；
    这里同样处理，保证 bar1 通道与训练一致（而不是在单位框上方猜一条带）。
    """
    if frame is None or bbox is None:
        return None
    a = np.asarray(frame)
    if a.ndim != 3 or a.shape[2] < 3:
        return None
    H, W = a.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in bbox]
    X0, Y0 = max(0, int(x0 * W)), max(0, int(y0 * H))
    X1, Y1 = min(W, int(x1 * W)), min(H, int(y1 * H))
    if X1 - X0 < 3 or Y1 - Y0 < 2:
        return None
    crop = a[Y0:Y1, X0:X1]
    try:
        import cv2

        return cv2.cvtColor(cv2.resize(crop, (24, 8)), cv2.COLOR_RGB2GRAY)
    except Exception:  # noqa: BLE001
        from PIL import Image

        return np.asarray(Image.fromarray(crop).convert("L").resize((24, 8)))


#: 塔单位名（用 tower_bar / king_tower_bar 取血条）
_TOWER_NAMES = {"king_tower", "queen_tower", "cannoneer_tower", "dagger_duchess_tower"}
#: bar2（第二血条）单位
_BAR2_UNITS = {"skeleton_king", "dagger_duchess_tower"}


def pick_bar(bars, unit_bbox, unit_name: str = ""):
    """给单位挑一个血条框：**在单位上方、水平重叠、距离最近**（参考 `BarItem` 的匹配思想）。

    ``bars`` 为带 ``value``/``bbox`` 的对象序列。塔用 ``tower_bar/king_tower_bar``，
    其它单位用 ``bar``；``bar2`` 用 ``dagger_duchess_tower_bar/skeleton_king_bar``。
    """
    if not bars or unit_bbox is None:
        return None
    ux0, uy0, ux1, uy1 = [float(v) for v in unit_bbox]
    ucx = (ux0 + ux1) / 2
    if unit_name in _TOWER_NAMES:
        want = ("king_tower_bar", "tower_bar", "bar")
    else:
        want = ("bar",)
    best, best_d = None, 1e9
    for b in bars:
        if getattr(b, "value", "") not in want:
            continue
        bx0, by0, bx1, by1 = [float(v) for v in b.bbox]
        bcx, bcy = (bx0 + bx1) / 2, (by0 + by1) / 2
        if bcy > uy1:                       # 血条应在单位上方
            continue
        if bcx < ux0 - 0.03 or bcx > ux1 + 0.03:   # 水平需重叠
            continue
        d = abs(bcy - uy0) + abs(bcx - ucx)
        if d < best_d:
            best, best_d = b, d
    return best


def pick_bar2(bars, unit_bbox):
    """第二血条（骷髅王/公爵夫人）。"""
    if not bars or unit_bbox is None:
        return None
    ux0, uy0, ux1, uy1 = [float(v) for v in unit_bbox]
    for b in bars:
        if getattr(b, "value", "") not in ("dagger_duchess_tower_bar", "skeleton_king_bar"):
            continue
        bx0, by0, bx1, by1 = [float(v) for v in b.bbox]
        bcx, bcy = (bx0 + bx1) / 2, (by0 + by1) / 2
        if by0 > uy1 or bcx < ux0 - 0.05 or bcx > ux1 + 0.05:
            continue
        return b
    return None


__all__ = ["read_unit_hp", "read_unit_bars", "read_unit_bar_images",
           "bar_from_box", "pick_bar", "pick_bar2"]
