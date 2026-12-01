"""皇室战争界面标定（静态绑定，存 game 文件夹）。

把「界面布局 + 基础放牌操作 + 按钮」提前绑定好，运行时直接读，不用每次识别。
存为 ``game/games/clash_royale/calibration.json``（坐标都是屏幕归一化 0~1）。

需要重新标定时，改这个 JSON 即可；也可以用 ``save()`` 回写。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

CALIBRATION_PATH = Path(__file__).resolve().parent / "calibration.json"


@dataclass
class Calibration:
    device: dict = field(default_factory=lambda: {"width": 1080, "height": 2400})
    # 竞技场矩形 [左,上,右,下]
    arena: list = field(default_factory=lambda: [0.0, 0.11, 1.0, 0.74])
    # 4 个手牌槽中心
    card_slots: list = field(default_factory=lambda: [
        [0.278, 0.895], [0.455, 0.895], [0.632, 0.895], [0.815, 0.895]])
    # 圣水条矩形
    elixir_bar: list = field(default_factory=lambda: [0.14, 0.977, 0.90, 0.993])
    # 4 座塔的血条框 [左,上,右,下]
    tower_hp: dict = field(default_factory=lambda: {
        "my_left": [0.10, 0.49, 0.28, 0.53],
        "my_right": [0.72, 0.49, 0.90, 0.53],
        "en_left": [0.10, 0.135, 0.28, 0.175],
        "en_right": [0.72, 0.135, 0.90, 0.175],
    })
    # 按钮（屏幕归一化坐标）
    buttons: dict = field(default_factory=lambda: {
        "battle": [0.5, 0.804],       # 大厅大「对战」按钮
        "battle_nav": [0.5, 0.971],   # 底部导航「对战」（回大厅）
        "confirm": [0.5, 0.79],       # 对战确认/开始按钮（若有）
        "dismiss": [0.5, 0.819],      # 结算界面「确定」
        "popup_x": [0.898, 0.198],    # 弹窗右上角 X
        "popup_close": [0.5, 0.644],  # 弹窗底部「关闭」
    })
    # 大厅判定：大「对战」按钮所在区域（矩形）
    lobby_button_rect: list = field(default_factory=lambda: [0.40, 0.75, 0.60, 0.86])
    # 已学会的基本操作（skill -> 采样数）。运行时会自动累积，学够即固化。
    learned: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Calibration":
        p = Path(path or CALIBRATION_PATH)
        if p.exists():
            try:
                return cls(**json.loads(p.read_text(encoding="utf-8")))
            except Exception as e:  # noqa: BLE001
                # 解析失败：**先备份坏文件**再回退默认，别让下次 save 把真标定冲掉。
                import time

                bak = p.with_name(f"{p.name}.bad-{int(time.time())}")
                try:
                    p.replace(bak)
                except Exception:
                    pass
                from loguru import logger

                logger.warning(f"[标定] {p.name} 解析失败（{e}），已备份为 {bak.name}，暂用默认值。")
        return cls()

    def save(self, path: str | Path | None = None) -> Path:
        p = Path(path or CALIBRATION_PATH)
        p.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    # 归一化 -> 设备像素
    def px(self, xy: list) -> tuple[int, int]:
        w, h = self.device["width"], self.device["height"]
        return int(xy[0] * w), int(xy[1] * h)

    def rect_px(self, ltrb: list) -> tuple[int, int, int, int]:
        w, h = self.device["width"], self.device["height"]
        return int(ltrb[0] * w), int(ltrb[1] * h), int(ltrb[2] * w), int(ltrb[3] * h)

    def card_point(self, slot: int) -> tuple[int, int]:
        slots = self.card_slots
        return self.px(slots[max(0, min(slot, len(slots) - 1))])

    def arena_point(self, x: float, y: float) -> tuple[int, int]:
        l, t, r, b = self.arena
        return self.px([l + x * (r - l), t + y * (b - t)])
