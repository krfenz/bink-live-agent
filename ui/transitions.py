"""UI 转移日志：每步「界面 + 动作 + 结果」落盘，作为学习闭环的燃料。

只做记录，不做决策；文件按大小滚动，避免无限增长。

用法::

    from ui.transitions import TransitionLog, Transition

    log = TransitionLog("memory/ui_transitions.jsonl")
    log.append(Transition(screen="s_lobby", action="tap", target="battle",
                          result_screen="s_match", success=True, reward=0.2))
    for row in log.tail(20):
        print(row)
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from loguru import logger

DEFAULT_PATH = "memory/ui_transitions.jsonl"
#: 单个日志文件的大小上限，超过就滚动到 ``<name>.1``。
DEFAULT_MAX_BYTES = 8 * 1024 * 1024


@dataclass
class Transition:
    ts: float = field(default_factory=time.time)
    screen: str = ""            # 动作发生时的界面 id
    action: str = ""            # tap / swipe / scroll / fling / long_press / back / wait
    target: str = ""            # 元素名 / 坐标 / 方向，取决于动作
    result_screen: str = ""     # 动作后到达的界面 id
    success: bool = True
    reward: float = 0.0
    source: str = ""            # 谁发起的：agent / ops / explore / user / ask
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class TransitionLog:
    def __init__(self, path: str | Path = DEFAULT_PATH,
                 max_bytes: int = DEFAULT_MAX_BYTES):
        self.path = Path(path)
        self.max_bytes = max(64 * 1024, int(max_bytes))
        self._lock = threading.Lock()

    def append(self, t: Transition) -> None:
        line = json.dumps(t.to_dict(), ensure_ascii=False)
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._rotate_if_needed(len(line))
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[UI日志] 写入失败：{e}")

    def _rotate_if_needed(self, incoming: int) -> None:
        try:
            if not self.path.exists():
                return
            if self.path.stat().st_size + incoming <= self.max_bytes:
                return
            backup = self.path.with_suffix(self.path.suffix + ".1")
            try:
                backup.unlink()
            except FileNotFoundError:
                pass
            self.path.rename(backup)
        except Exception:
            pass

    def tail(self, n: int = 200) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except Exception:
            return []
        out = []
        for line in lines[-max(1, n):]:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out
