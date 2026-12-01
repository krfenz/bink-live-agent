"""皇室战争指令执行器：把 ``deploy card at (x,y)`` 映射成屏幕拖拽。

坐标换算：

* 手牌槽 ``slot`` -> 窗口内归一化坐标 ``card_slots[slot]``
* 竞技场 ``x,y`` -> 窗口内 ``arena`` 矩形内的归一化坐标

只做「放牌」这一个动作（皇室战争唯一的操作），不使用原始键鼠坐标作为决策输出。
未装 pynput 或 dry_run 时只记录不执行。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from loguru import logger

from game.action_set import Command
from game.executor import ActionResult, CommandExecutor


@dataclass
class CRWindowConfig:
    # 游戏窗口在屏幕上的矩形（像素）。可用工具量一次填进来。
    left: int = 0
    top: int = 0
    width: int = 1920
    height: int = 1080
    # 竞技场在窗口内的比例（左, 上, 右, 下）
    arena: tuple[float, float, float, float] = (0.06, 0.16, 0.94, 0.78)
    # 四个手牌槽在窗口内的归一化位置
    card_slots: list[tuple[float, float]] = field(default_factory=lambda: [
        (0.17, 0.93), (0.39, 0.93), (0.61, 0.93), (0.83, 0.93),
    ])
    drag_hold_ms: int = 120
    dry_run: bool = True


class ClashRoyaleExecutor(CommandExecutor):
    def __init__(self, window: CRWindowConfig | None = None):
        self.win = window or CRWindowConfig()
        self._mouse = None

    def _load(self):
        if self._mouse is None:
            try:
                from pynput.mouse import Controller  # type: ignore

                self._mouse = Controller()
            except Exception as e:  # noqa: BLE001
                raise RuntimeError("未安装 pynput，无法执行放牌操作。") from e
        return self._mouse

    def _card_point(self, slot: int) -> tuple[float, float]:
        slots = self.win.card_slots
        slot = max(0, min(slot, len(slots) - 1))
        fx, fy = slots[slot]
        return self.win.left + fx * self.win.width, self.win.top + fy * self.win.height

    def _arena_point(self, x: float, y: float) -> tuple[float, float]:
        l, t, r, b = self.win.arena
        fx = l + max(0.0, min(x, 1.0)) * (r - l)
        fy = t + max(0.0, min(y, 1.0)) * (b - t)
        return self.win.left + fx * self.win.width, self.win.top + fy * self.win.height

    def execute(self, command: Command) -> ActionResult:
        if command.action != "deploy":
            return ActionResult(cmd_id=command.cmd_id, ok=True, detail="noop")
        card = command.params.get("card", "")
        slot = int(command.params.get("slot", 0))
        x = float(command.params.get("x", 0.5))
        y = float(command.params.get("y", 0.5))

        if self.win.dry_run:
            logger.info(f"[CR干跑] 放 {card} 到 slot={slot} 竞技场({x},{y})")
            return ActionResult(cmd_id=command.cmd_id, ok=True, detail="dry-run")

        try:
            mouse = self._load()
            cx, cy = self._card_point(slot)
            tx, ty = self._arena_point(x, y)
            mouse.position = (cx, cy)
            time.sleep(0.03)
            mouse.press(_BUTTON)
            time.sleep(self.win.drag_hold_ms / 1000.0)
            mouse.position = (tx, ty)
            time.sleep(0.05)
            mouse.release(_BUTTON)
            logger.info(f"[CR] 放 {card} -> 屏幕({tx:.0f},{ty:.0f})")
            return ActionResult(cmd_id=command.cmd_id, ok=True, detail="deployed")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[CR] 放牌失败：{e}")
            return ActionResult(cmd_id=command.cmd_id, ok=False, detail=str(e))

    def stop(self) -> None:
        try:
            if self._mouse is not None:
                self._mouse.release(_BUTTON)
        except Exception:
            pass


try:
    from pynput.mouse import Button as _Button

    _BUTTON = _Button.left
except Exception:  # pragma: no cover
    _BUTTON = None


# ====================================================================== 手机端
@dataclass
class CRDeviceConfig:
    """手机屏幕（设备像素）坐标配置（PC/兼容用）。"""
    width: int = 1080
    height: int = 2400
    arena: tuple[float, float, float, float] = (0.0, 0.11, 1.0, 0.74)
    card_slots: list[tuple[float, float]] = field(default_factory=lambda: [
        (0.278, 0.895), (0.455, 0.895), (0.632, 0.895), (0.815, 0.895),
    ])
    drag_hold_ms: int = 250
    dry_run: bool = True


class AdbClashRoyaleExecutor(CommandExecutor):
    """手机端执行器：**对齐参考 ``InteractEnv._act``** —— 先点手牌槽（选卡）再点竞技场格（放牌）。

    参考实现是两次 ``adb shell input tap``（part3 槽中心 → part2 格），不是拖拽；
    界面坐标来自静态标定 ``calibration.json``。
    """

    def __init__(self, adb, calibration=None, drag_hold_ms: int = 250, dry_run: bool = True,
                 play_memory=None):
        from .calibration import Calibration

        self.adb = adb
        self.cal = calibration or Calibration.load()
        self.drag_hold_ms = drag_hold_ms
        self.dry_run = dry_run
        self.play_memory = play_memory

    def start_match(self) -> None:
        """点「对战」按钮开始匹配（配卡界面预热好后调用）。"""
        x, y = self.cal.px(self.cal.buttons["battle"])
        if self.dry_run:
            logger.info(f"[CR-adb干跑] 点对战 ({x},{y})")
            return
        self.adb.tap(x, y)
        logger.info(f"[CR-adb] 点对战 ({x},{y})")

    def execute(self, command: Command) -> ActionResult:
        if command.action != "deploy":
            return ActionResult(cmd_id=command.cmd_id, ok=True, detail="noop")
        card = command.params.get("card", "")
        slot = int(command.params.get("slot", 0))
        x = float(command.params.get("x", 0.5))
        y = float(command.params.get("y", 0.5))

        cx, cy = self.cal.card_point(slot)
        tx, ty = self.cal.arena_point(x, y)
        if self.dry_run:
            logger.info(f"[CR-adb干跑] 放 {card}：({cx},{cy}) -> ({tx},{ty})")
            return ActionResult(cmd_id=command.cmd_id, ok=True, detail="dry-run")

        try:
            # 参考 `InteractEnv._act`：tap(槽中心, delay=0.05) → tap(竞技场格)。**两次点按，不拖拽**。
            self.adb.tap(cx, cy)
            time.sleep(0.05)
            self.adb.tap(tx, ty)
            logger.info(f"[CR-adb] 放 {card}：点槽({cx},{cy}) → 点场({tx},{ty})")
            if self.play_memory is not None:
                self.play_memory.remember_play(card, slot, (x, y), command.params.get("tactic", ""))
            return ActionResult(cmd_id=command.cmd_id, ok=True, detail="tap-tap")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[CR-adb] 放牌失败：{e}")
            return ActionResult(cmd_id=command.cmd_id, ok=False, detail=str(e))

