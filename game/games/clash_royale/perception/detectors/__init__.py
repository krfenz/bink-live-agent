"""检测器集合（每个检测器只产出 :class:`Observation`）。"""

from __future__ import annotations

from .base import BaseDetector, Detector
from .crbot_units import CrbotUnitDetector
from .elixir import ElixirDetector, read_elixir
from .hand import CrbotHandDetector, HandDetector
from .screen import ScreenDetector, detect_screen
from .towers import CrbotTowerDetector, PhoneTowerDetector
from .yolo_units import YoloUnitDetector

__all__ = [
    "Detector", "BaseDetector",
    "ScreenDetector", "detect_screen",
    "ElixirDetector", "read_elixir",
    "CrbotUnitDetector", "YoloUnitDetector",
    "PhoneTowerDetector", "CrbotTowerDetector",
    "HandDetector", "CrbotHandDetector",
]


def default_detectors(hand_backend: str = "ncc", crbot: bool = True,
                      include_screen: bool = True, deck: list[str] | None = None,
                      unit_backend: str = "crbot") -> list:
    """组装默认检测器：界面 / 圣水 / 单位 / 塔血 / 手牌。

    :param hand_backend: ``"ncc"``（本地模板）或 ``"crbot"``（139 卡图）。
    :param unit_backend: ``"crbot"``（旧 ONNX）/ ``"yolo"``（自训 YOLOv8，含塔）。
    :param crbot: 是否启用 crbot ONNX 单位 + **本机标定**塔血。
    :param deck: 卡组池（世界模型：手牌一定是卡组的子集），限制手牌匹配候选。
    """
    dets: list = []
    if include_screen:
        dets.append(ScreenDetector())
    dets.append(ElixirDetector())
    if unit_backend == "yolo":
        dets.append(YoloUnitDetector())
        dets.append(PhoneTowerDetector())     # 塔血与单位后端无关，必须保留（奖励/离线RL要用）
    elif crbot:
        dets.append(CrbotUnitDetector())
        dets.append(PhoneTowerDetector())
    dets.append(CrbotHandDetector() if hand_backend == "crbot" else HandDetector(pool=deck))
    return dets
