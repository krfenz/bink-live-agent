"""游戏运行指标与数据落盘（供调参 / 后期训练采集）。

* 计数：决策次数、吐槽次数、解析失败、ack 成功/失败。
* 落盘：`memory/game_metrics.jsonl`，每行一条 `(state, command, result)`，
  后期可用于分析决策质量或做人设 LoRA 的素材（不含图片）。
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path


class GameMetrics:
    def __init__(self, path: str | Path = "memory/game_metrics.jsonl",
                 max_bytes: int = 5_000_000):
        self.path = Path(path)
        #: 超过该大小就轮转（保留一份 .1），防止 jsonl 无限增长。
        self.max_bytes = int(max_bytes)
        self._lock = threading.Lock()
        self._counts = {
            "decisions": 0,
            "comments": 0,
            "parse_failures": 0,
            "ack_ok": 0,
            "ack_fail": 0,
        }

    def _rotate_if_needed(self) -> None:
        try:
            if self.path.exists() and self.path.stat().st_size > self.max_bytes:
                backup = self.path.with_suffix(self.path.suffix + ".1")
                try:
                    if backup.exists():
                        backup.unlink()
                except Exception:
                    pass
                self.path.replace(backup)
        except Exception:
            pass

    def _append(self, record: dict) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._rotate_if_needed()
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def log_decision(self, state, command, result=None) -> None:
        with self._lock:
            self._counts["decisions"] += 1
        self._append({
            "t": time.time(), "type": "decision",
            "state": state.to_json(600) if state is not None else "",
            "command": command.to_dict() if command is not None else None,
            "result": {"ok": result.ok, "detail": result.detail} if result is not None else None,
        })

    def log_comment(self, events, text: str) -> None:
        with self._lock:
            self._counts["comments"] += 1
        self._append({
            "t": time.time(), "type": "comment",
            "events": [{"kind": e.kind, "detail": e.detail} for e in events],
            "text": text,
        })

    def log_ack(self, ack: dict) -> None:
        with self._lock:
            if ack.get("ok"):
                self._counts["ack_ok"] += 1
            else:
                self._counts["ack_fail"] += 1
        self._append({"t": time.time(), "type": "ack", "ack": ack})

    def log_parse_failure(self, text: str) -> None:
        with self._lock:
            self._counts["parse_failures"] += 1
        self._append({"t": time.time(), "type": "parse_failure", "text": text[:200]})

    def stats(self) -> dict:
        with self._lock:
            return dict(self._counts)
