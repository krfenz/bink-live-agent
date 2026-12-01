"""感知层（P1 起）。

分层目标（借鉴 KataCR）：

    FrameSource(最新帧) -> detectors -> fuse(时序融合) -> StateV2 -> 决策层

当前已落地：帧采集（:mod:`frame_source`）。后续将加入 ``detectors/``（检测器）、
``fuse.py``（IoU+track_id 时序证据融合）、``worker.py``（后台感知线程 + mailbox）、
``extractor.py``（StateExtractor 门面）。
"""

from __future__ import annotations

from .detectors import (
    BaseDetector,
    CrbotHandDetector,
    CrbotTowerDetector,
    CrbotUnitDetector,
    Detector,
    ElixirDetector,
    HandDetector,
    ScreenDetector,
    default_detectors,
    detect_screen,
    read_elixir,
)
from .extractor import ManualStateExtractor, VisionExtractor
from .frame_source import (
    AdbSource,
    FrameSource,
    GdiCapture,
    LatestFrameSlot,
    StreamSource,
    WindowSource,
    build_source,
    find_window,
    resize_rgb,
    to_rgb,
)
from .fuse import Fusion, Tracker
from .types import Observation
from .worker import PerceptionWorker, StateMailbox

__all__ = [
    # 采集
    "FrameSource", "LatestFrameSlot", "WindowSource", "AdbSource", "StreamSource",
    "GdiCapture", "find_window", "build_source", "to_rgb", "resize_rgb",
    # 检测
    "Detector", "BaseDetector", "ScreenDetector", "ElixirDetector",
    "CrbotUnitDetector", "CrbotTowerDetector", "HandDetector", "CrbotHandDetector",
    "default_detectors", "detect_screen", "read_elixir",
    # 融合 / 状态
    "Observation", "Tracker", "Fusion",
    # 提取 / 线程
    "VisionExtractor", "ManualStateExtractor",
    "StateMailbox", "PerceptionWorker",
]
