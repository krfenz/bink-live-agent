"""通用动作原语：把「意图」翻译成 adb 输入，坐标由元素解析，不写死。

动作类型：

* ``tap``        点击目标（元素名 / 归一化坐标）
* ``long_press`` 长按目标
* ``swipe``      按方向滑动（手指移动方向）
* ``scroll``     滚动（慢滑）
* ``fling``      快速甩动（惯性滚动）
* ``back``       系统返回
* ``wait``       等待

目标解析优先级：显式 ``x,y`` > ``target`` 在元素表里的名字 > 无（滑动类用屏幕中心）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from loguru import logger

from ui.elements import Element

ACTION_TYPES = ("tap", "long_press", "swipe", "scroll", "fling", "back", "wait")


def action_key(action: "Action", name: str = "") -> str:
    """动作的稳定签名（用于界面图的边）。``name`` 是元素的语义名，优先用它。"""
    if action.type in ("tap", "long_press"):
        label = name or action.target
        if label:
            return f"{action.type}:{label}"
        if action.x is not None and action.y is not None:
            return f"{action.type}:{round(float(action.x), 2)},{round(float(action.y), 2)}"
        return action.type
    if action.type in ("scroll", "fling", "swipe"):
        return f"{action.type}:{action.direction}"
    return action.type


@dataclass
class Action:
    type: str
    target: str = ""
    x: float | None = None
    y: float | None = None
    direction: str = "down"
    distance: float = 0.4
    duration_ms: int = 300
    region: list[float] | None = None
    meta: dict = field(default_factory=dict)

    def describe(self) -> str:
        if self.type in ("tap", "long_press"):
            return f"{self.type}({self.target or f'{self.x},{self.y}'})"
        if self.type in ("swipe", "scroll", "fling"):
            return f"{self.type}({self.direction},{self.distance})"
        return self.type


class ActionSpace:
    def __init__(self, adb=None, calibration=None, device: tuple[int, int] = (1080, 2400),
                 dry_run: bool = True):
        self.adb = adb
        self.cal = calibration
        self.device = device
        self.dry_run = dry_run

    # ------------------------------------------------------------------ 坐标
    def _px(self, x: float, y: float) -> tuple[int, int]:
        if self.cal is not None:
            return self.cal.px([x, y])
        w, h = self.device
        return int(x * w), int(y * h)

    def _resolve_point(self, action: Action,
                       elements: list[Element] | None) -> tuple[int, int] | None:
        if action.x is not None and action.y is not None:
            return self._px(float(action.x), float(action.y))
        if action.target and elements:
            for e in elements:
                if e.name == action.target or e.eid == action.target:
                    cx, cy = e.center
                    return self._px(cx, cy)
        return None

    def _region_center(self, action: Action) -> tuple[float, float]:
        if action.region and len(action.region) == 4:
            x0, y0, x1, y1 = action.region
            return (x0 + x1) / 2, (y0 + y1) / 2
        return 0.5, 0.5

    # ------------------------------------------------------------------ 执行
    def execute(self, action: Action,
                elements: list[Element] | None = None) -> dict:
        if action.type not in ACTION_TYPES:
            return {"ok": False, "detail": f"未知动作 {action.type}", "point": None}
        try:
            if action.type == "wait":
                if not self.dry_run:
                    time.sleep(max(0.05, action.duration_ms / 1000.0))
                return {"ok": True, "detail": "wait", "point": None}

            if action.type == "back":
                if not self.dry_run and self.adb is not None:
                    self.adb.back()
                logger.info("[动作] back")
                return {"ok": True, "detail": "back", "point": None}

            if action.type in ("swipe", "scroll", "fling"):
                cx, cy = self._region_center(action)
                if not self.dry_run and self.adb is not None:
                    if action.type == "fling":
                        self.adb.fling(action.direction, action.distance, (cx, cy))
                    else:
                        self.adb.scroll(action.direction, action.distance, (cx, cy))
                logger.info(f"[动作] {action.type} {action.direction} @ {cx:.2f},{cy:.2f}")
                return {"ok": True, "detail": action.type, "point": None}

            # tap / long_press 需要点
            point = self._resolve_point(action, elements)
            if point is None:
                return {"ok": False, "detail": f"找不到目标 {action.target!r}", "point": None}
            if not self.dry_run and self.adb is not None:
                if action.type == "long_press":
                    self.adb.long_press(point[0], point[1], action.duration_ms)
                else:
                    self.adb.tap(point[0], point[1])
            logger.info(f"[动作] {action.type} -> {point}")
            return {"ok": True, "detail": action.type, "point": point}
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[动作] 执行失败：{e}")
            return {"ok": False, "detail": str(e), "point": None}
