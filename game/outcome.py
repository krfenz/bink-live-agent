"""对局结果记录（用于评估与后续自动迭代）。

每局结束记录胜负与塔数，落盘 ``memory/game_outcomes.jsonl``，并提供胜率统计。
这是「自动迭代 FSM+决策树」的反馈信号入口。
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class MatchResult:
    result: str                 # win / loss / draw
    my_towers: int = 0          # 我方剩余塔数
    en_towers: int = 0          # 敌方剩余塔数
    ts: float = field(default_factory=time.time)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "t": self.ts, "result": self.result,
            "my_towers": self.my_towers, "en_towers": self.en_towers,
            "extra": self.extra,
        }


class OutcomeTracker:
    def __init__(self, path: str | Path = "memory/game_outcomes.jsonl"):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._stats = {"matches": 0, "wins": 0, "losses": 0, "draws": 0}

    def record(self, result: MatchResult) -> None:
        with self._lock:
            self._stats["matches"] += 1
            key = {"win": "wins", "loss": "losses"}.get(result.result, "draws")
            self._stats[key] += 1
            self._append(result.to_dict())

    def _append(self, record: dict) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def stats(self) -> dict:
        with self._lock:
            s = dict(self._stats)
        s["winrate"] = round(s["wins"] / s["matches"], 3) if s["matches"] else 0.0
        return s
