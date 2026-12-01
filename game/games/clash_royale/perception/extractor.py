"""状态提取门面：把 :class:`FrameSource` + :class:`Fusion` 组装成 ``StateExtractor``。

* :class:`VisionExtractor` —— 新感知管线（截图 -> 检测 -> 融合 -> StateV2 -> GameState）；
* :class:`ManualStateExtractor` —— 从 JSON 文件读状态（人工/脚本更新，跑通用）。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from loguru import logger

from game.state import GameState, StateExtractor

from .frame_source import FrameSource
from .fuse import Fusion


class VisionExtractor(StateExtractor):
    """新感知管线。核心：帧留在本地，只把结构化 StateV2 交给决策。"""

    def __init__(self, source: FrameSource, fusion: Fusion,
                 state_timeout: float = 3.0, detect_interval: float = 0.0):
        self.source = source
        self.fusion = fusion
        self.state_timeout = float(state_timeout)
        self.status = "未初始化"
        self.screen = "unknown"
        self.last_frame = None
        self._last_ok = 0.0
        self.detect_interval = max(0.0, float(detect_interval))
        self._last_detect = 0.0
        self._last_state = None
        self._opened = False
        #: 空闲释放：连续不在对局超过这么多秒，就释放重量模型（省内存）。
        self.idle_release = 30.0
        self._last_match = 0.0
        self._released = False

    @property
    def healthy(self) -> bool:
        return (time.time() - self._last_ok) <= self.state_timeout

    def open(self) -> None:
        """启动采集（``stream`` 需要；``window``/``adb`` 为空操作）。幂等。"""
        if self._opened:
            return
        self._opened = True
        try:
            self.source.open()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[感知] 启动采集失败：{e}")

    def warmup(self) -> None:
        """提前加载检测模型，避免开局第一帧慢。"""
        self.fusion.warmup()

    def read(self) -> GameState | None:
        if not self._opened:
            self.open()
        if self.detect_interval > 0:
            now = time.time()
            if (now - self._last_detect) < self.detect_interval:
                return self._last_state
            self._last_detect = now
        state = self._read_once()
        self._last_state = state
        return state

    def _read_once(self) -> GameState | None:
        frame = self.source.latest()
        if frame is None:
            return None
        self.last_frame = frame
        self._last_ok = time.time()   # 采集成功即算健康（是否在对局另判）
        if int(frame.max()) - int(frame.min()) < 8:
            logger.warning("[感知] 画面为纯色/黑屏，采集可能失败（窗口遮挡/最小化？）")
            return None

        raw = self.fusion.run(frame)
        screen = raw.get("screen", "unknown")
        elixir = raw.get("elixir")
        if elixir is None:
            # 不在对局：只更新界面判定，不产出状态（避免误决策）。
            self.screen = screen
            # 空闲释放重量模型（ONNX/模板）：连续不在对局超时后释放一次，省内存。
            now = time.time()
            if (self._last_match and (now - self._last_match) > self.idle_release
                    and not self._released):
                self.fusion.release_heavy()
                self._released = True
            return None
        # 对局中：**即使手牌没认全也产出状态**，让对局自学能拿到样本
        # （否则「手牌全 unknown -> 返回 None -> 学不到 -> 永远认不出」死循环）。
        self._last_match = time.time()
        self._released = False
        self.screen = "in_game"
        self._last_ok = time.time()
        self.status = "已连接"
        return GameState(raw=raw)

    def close(self) -> None:
        for obj in (self.source, self.fusion):
            try:
                if obj is not None:
                    obj.close()
            except Exception:
                pass


class ManualStateExtractor(StateExtractor):
    """从 JSON 文件读状态（人工/脚本更新）。没有视觉识别时用它跑通闭环。"""

    def __init__(self, path: str | Path, state_timeout: float = 5.0):
        self.path = Path(path)
        self.state_timeout = state_timeout
        self.status = "未连接"
        self.last_frame = None
        self.screen = "unknown"
        self._last_ok = 0.0

    @property
    def healthy(self) -> bool:
        return (time.time() - self._last_ok) <= self.state_timeout

    def read(self) -> GameState | None:
        try:
            if not self.path.exists():
                return None
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return None
            self._last_ok = time.time()
            self.status = "已连接"
            return GameState(raw=data)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CR状态] 读取失败：{e}")
            return None


__all__ = ["VisionExtractor", "ManualStateExtractor"]
