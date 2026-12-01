"""皇室战争几何 / 坐标（**唯一真相源**）。

借鉴 KataCR 的 ``build_dataset/constant.py`` + ``perceptron/utils.py``：把「屏幕比例、竞技场
矩形、手牌槽、圣水条、18×32 网格、crbot 标定」全部收拢到一处，任何坐标换算都从这里走，
不再散落硬编码。

坐标约定（务必统一）：

* **归一化坐标** ``x,y ∈ [0,1]``，``y`` **向下**增大；``y<0.5`` 敌方半场，``y>0.5`` 我方半场；
* **网格坐标** ``gx ∈ [0,18)`` 左→右，``gy ∈ [0,32)`` 上(敌)→下(我)；
* crbot 的 ``tile_y`` 从**我方底线**起算（0=我），换算时用 :func:`crbot_tile_to_norm` 翻转。

本模块**不 import 任何项目模块**，零副作用，可单独测试（``python -m ...geometry``）。
"""

from __future__ import annotations

# ---------------------------------------------------------------------- 设备 / 屏幕
#: 标定设备分辨率（1080×2400，项目实测）
DEVICE_SIZE = (1080, 2400)

#: 像素常量标定参考（cards_ncc / 手牌 ROI 用）
REF_WIDTH, REF_HEIGHT = 1080, 2400

#: 竞技场矩形（归一化 左, 上, 右, 下）
ARENA = (0.0, 0.11, 1.0, 0.74)

# ---------------------------------------------------------------------- part 比例几何
# 借鉴 KataCR `build_dataset/constant.py`：把屏幕切成 time/arena/card 三个 part，
# 每个 part 再按比例切子区域。**采集与识别必须用同一套几何**，否则卡面永远对不齐。
#: part 框（归一化 x,y,w,h），键为比例桶名。
PART_BOXES: dict[str, dict[str, tuple[float, float, float, float]]] = {
    "2.22": {  # 1080×2400
        "part1": (0.835, 0.058, 0.165, 0.038),   # 左上角时间
        "part2": (0.020, 0.070, 0.960, 0.690),   # 竞技场
        "part3": (0.000, 0.850, 1.000, 0.150),   # 底部卡牌条
    },
    "2.16": {
        "part1": (0.835, 0.063, 0.165, 0.038),
        "part2": (0.021, 0.073, 0.960, 0.700),
        "part3": (0.000, 0.808, 1.000, 0.155),
    },
    "2.13": {
        "part1": (0.845, 0.037, 0.165, 0.038),
        "part2": (0.026, 0.048, 0.960, 0.710),
        "part3": (0.000, 0.845, 1.000, 0.160),
    },
}

#: part3（卡牌条）内 5 个卡格比例 x,y,w,h：next + card1..4（KataCR 标定）
PART3_CARD_BOXES: list[tuple[float, float, float, float]] = [
    (0.047, 0.590, 0.100, 0.365),  # next card
    (0.222, 0.000, 0.185, 0.745),  # card1
    (0.410, 0.000, 0.185, 0.745),  # card2
    (0.600, 0.000, 0.185, 0.745),  # card3
    (0.785, 0.000, 0.185, 0.745),  # card4
]

#: part3 内圣水数字位置（比例 x,y,w,h）
PART3_ELIXIR = (0.262, 0.700, 0.067, 0.160)

#: 四个手牌槽中心（由 PART3_CARD_BOXES 换算，归一化）——**KataCR 标定，勿手改**
HAND_SLOTS = [
    (0.3145, 0.9059), (0.5025, 0.9059), (0.6925, 0.9059), (0.8775, 0.9059),
]

#: 「下一张」小卡中心（归一化）
NEXT_CARD = (0.097, 0.9659)

#: 手牌 / 下一张 ROI 半宽半高（1080 宽标定像素）
HAND_HALF_PX = (100, 134)
NEXT_HALF_PX = (54, 66)

#: 圣水条矩形（归一化 左, 上, 右, 下）
ELIXIR_BAR = (0.22, 0.973, 0.815, 0.989)

#: 采集后立即降采样到的尺寸（w,h）——控制单帧内存（1080×2400 一帧约 7.8MB）
PERCEPTION_SIZE = (540, 1200)

# ---------------------------------------------------------------------- 竞技场网格
GRID_W, GRID_H = 18, 32
GRID = (GRID_W, GRID_H)

# ---------------------------------------------------------------------- crbot 标定
#: crbot 检测栈的显示/截图分辨率（模型按这个口径训练，勿随意改）
CRBOT_DISPLAY = (720, 1280)
CRBOT_SCREENSHOT = (368, 652)
#: crbot 竞技场 tile 标定（tile_y=0 在我方底线）
CRBOT_TILE = {"init_x": 52, "init_y": 296, "w": 34.0, "h": 27.6, "n_w": 18, "n_h": 15}

# ---------------------------------------------------------------------- 比例桶
#: 屏幕高宽比 -> 参数名（对标 KataCR ratio2name）
RATIOS = {2.22: "2.22", 2.16: "2.16", 2.13: "2.13"}
RATIO_TOL = 0.03


def ratio_name(height: float, width: float) -> str:
    """按高宽比返回比例桶名；不在已知桶内返回 ``"%.2f"`` 实测值。"""
    if width <= 0:
        return "unknown"
    r = height / width
    for k, name in sorted(RATIOS.items()):
        if abs(r - k) <= RATIO_TOL:
            return name
    return f"{r:.2f}"


# ---------------------------------------------------------------------- 网格换算
def cell_to_norm(cx: float, cy: float) -> tuple[float, float]:
    """网格坐标 -> 归一化坐标（取格中心）。"""
    return ((cx + 0.5) / GRID_W, (cy + 0.5) / GRID_H)


def norm_to_cell(x: float, y: float) -> tuple[int, int]:
    """归一化坐标 -> 网格坐标（夹在有效范围内）。"""
    gx = min(GRID_W - 1, max(0, int(x * GRID_W)))
    gy = min(GRID_H - 1, max(0, int(y * GRID_H)))
    return gx, gy


def crbot_tile_to_norm(tile_x: float, tile_y: float) -> tuple[float, float]:
    """crbot tile（y=0 在我方）-> 归一化（y 向下，0=敌方底线）。

    这是对旧 crbot 单位检测里 ``tile_y/32`` 的**方向修正**：旧写法与
    :mod:`state_schema` 的 y 向下约定相反。
    """
    return ((tile_x + 0.5) / GRID_W, 1.0 - (tile_y + 0.5) / GRID_H)


def norm_to_crbot_tile(x: float, y: float) -> tuple[int, int]:
    """归一化坐标 -> crbot tile（y=0 在我方）。"""
    gx = min(GRID_W - 1, max(0, int(x * GRID_W)))
    gy = min(GRID_H - 1, max(0, int((1.0 - y) * GRID_H)))
    return gx, gy


# ---------------------------------------------------------------------- 像素换算
def arena_norm_to_px(x: float, y: float, device: tuple[int, int] = DEVICE_SIZE) -> tuple[int, int]:
    """竞技场归一化坐标 -> 设备像素（用于 adb tap/swipe）。"""
    l, t, r, b = ARENA
    w, h = device
    px = (l + min(max(x, 0.0), 1.0) * (r - l)) * w
    py = (t + min(max(y, 0.0), 1.0) * (b - t)) * h
    return int(px), int(py)


def px_to_arena_norm(px: float, py: float, device: tuple[int, int] = DEVICE_SIZE) -> tuple[float, float]:
    """设备像素 -> 竞技场归一化坐标。"""
    l, t, r, b = ARENA
    w, h = device
    x = (px / w - l) / (r - l)
    y = (py / h - t) / (b - t)
    return round(x, 4), round(y, 4)


def hand_slot_px(slot: int, device: tuple[int, int] = DEVICE_SIZE) -> tuple[int, int]:
    """手牌槽下标 -> 设备像素。"""
    fx, fy = HAND_SLOTS[max(0, min(slot, len(HAND_SLOTS) - 1))]
    w, h = device
    return int(fx * w), int(fy * h)


def part_box(part: str, ratio: str = "2.22") -> tuple[float, float, float, float]:
    """取 part 框（归一化 x,y,w,h）。未知比例回退 2.22。"""
    boxes = PART_BOXES.get(ratio) or PART_BOXES["2.22"]
    return boxes.get(part, (0.0, 0.0, 1.0, 1.0))


def part_crop(frame, part: str, ratio: str = "2.22"):
    """按 KataCR 的 part 定义裁剪画面（part1=时间 / part2=竞技场 / part3=卡牌条）。

    采集与识别共用同一 part 几何，保证取景一致。
    """
    if frame is None:
        return None
    x, y, w, h = part_box(part, ratio)
    H, W = frame.shape[:2]
    x0, y0 = int(x * W), int(y * H)
    x1, y1 = int((x + w) * W), int((y + h) * H)
    return frame[y0:y1, x0:x1]


def hand_card_boxes(frame=None, device: tuple[int, int] = DEVICE_SIZE,
                    ratio: str = "2.22") -> list[tuple[int, int, int, int]]:
    """返回 ``[next, card1..card4]`` 的像素框 ``(x0,y0,x1,y1)``。

    框由 part3（底部卡牌条）比例推导，**采集与识别共用**，保证卡面居中。
    """
    W, H = device if frame is None else (frame.shape[1], frame.shape[0])
    px, py, pw, ph = part_box("part3", ratio)
    out = []
    for bx, by, bw, bh in PART3_CARD_BOXES:
        x0 = (px + bx * pw) * W
        y0 = (py + by * ph) * H
        x1 = (px + (bx + bw) * pw) * W
        y1 = (py + (by + bh) * ph) * H
        out.append((int(x0), int(y0), int(x1), int(y1)))
    return out


def downscale_size(device: tuple[int, int] = DEVICE_SIZE,
                   target: tuple[int, int] = PERCEPTION_SIZE) -> tuple[int, int]:
    """返回把 ``device`` 缩到不超过 ``target`` 的尺寸（保持比例、偶数像素）。"""
    w, h = device
    tw, th = target
    scale = min(tw / max(w, 1), th / max(h, 1), 1.0)
    return max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2)


def _self_test() -> None:
    # 网格 <-> 归一化 往返
    x, y = cell_to_norm(12, 9)
    assert norm_to_cell(x, y) == (12, 9), (x, y)
    # crbot tile 翻转：tile_y=0（我方）应落在 y 较大处（屏幕下方）
    _, y_ally = crbot_tile_to_norm(9, 0)
    _, y_enemy = crbot_tile_to_norm(9, 31)
    assert y_ally > 0.9 > y_enemy, (y_ally, y_enemy)
    # 像素往返
    px, py = arena_norm_to_px(0.25, 0.75)
    rx, ry = px_to_arena_norm(px, py)
    assert abs(rx - 0.25) < 0.01 and abs(ry - 0.75) < 0.01, (rx, ry)
    # 比例桶
    assert ratio_name(2400, 1080) == "2.22", ratio_name(2400, 1080)
    # 降采样保持比例
    assert downscale_size() == (540, 1200), downscale_size()
    print("[geometry] self-test OK")


if __name__ == "__main__":  # pragma: no cover
    _self_test()
