"""测试用：脚本化状态提取器 + 示例剧本。

脱离真实游戏也能跑通「状态→决策→执行」闭环，用于回归测试。
"""

from __future__ import annotations

import time

from game.state import GameState, StateExtractor


class ScriptedStateExtractor(StateExtractor):
    def __init__(self, script: list[dict], loop: bool = False, delay: float = 0.0):
        self.script = script or [{}]
        self.loop = loop
        self.delay = delay
        self._i = 0

    def read(self) -> GameState | None:
        if self.delay:
            time.sleep(self.delay)
        if self._i >= len(self.script):
            if not self.loop:
                return None
            self._i = 0
        state = self.script[self._i]
        self._i += 1
        return GameState(raw=dict(state))


def demo_script() -> list[dict]:
    """一段包含受伤/拾取/击败事件的示例状态序列。"""
    return [
        {"player": {"hp": 100, "pos": [0, 0, 0], "grounded": True}, "enemies": [], "items": []},
        {"player": {"hp": 100, "pos": [5, 0, 2], "grounded": True},
         "enemies": [{"id": 0, "name": "slime", "pos": [10, 0, 4], "hp": 30}], "items": []},
        {"player": {"hp": 72, "pos": [8, 0, 3], "grounded": True},
         "enemies": [{"id": 0, "name": "slime", "pos": [9, 0, 4], "hp": 10}], "items": []},
        {"player": {"hp": 72, "pos": [9, 0, 4], "grounded": True},
         "enemies": [], "items": [{"id": 7, "name": "bread", "pos": [9, 0, 4]}]},
        {"player": {"hp": 72, "pos": [9, 0, 4], "grounded": True}, "enemies": [], "items": []},
    ]
