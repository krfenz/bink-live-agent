"""游戏记忆 + 目标管理（纯代码，不是 LLM 记忆）。

用一个小 JSON 存档保存长期信息：已探索区域、已知危险点、目标。
目的：减少每次喂给 LLM 的状态信息、降低 token，并给 Agent 一个稳定的目标，
减少「原地打转/幻觉」。

* :class:`GameMemory`：探索/危险/笔记。
* :class:`GoalManager`：预设目标池，Agent 从池里选，而不是凭空想。
"""

from __future__ import annotations

import json
import threading
from pathlib import Path


class GameMemory:
    def __init__(self, path: str | Path = "memory/game_memory.json", grid: float = 20.0):
        self.path = Path(path)
        self.grid = grid
        self._lock = threading.Lock()
        self._data = {"explored": [], "dangers": [], "notes": []}
        self._load()

    def _load(self) -> None:
        try:
            if self.path.exists():
                self._data.update(json.loads(self.path.read_text(encoding="utf-8")))
        except Exception:
            pass

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    # ------------------------------------------------------------------ 写入
    def note_position(self, pos) -> None:
        """把玩家位置按网格归档为「已探索区域」。"""
        if not isinstance(pos, (list, tuple)) or len(pos) < 3:
            return
        cell = f"{int(pos[0] // self.grid)},{int(pos[2] // self.grid)}"
        with self._lock:
            if cell not in self._data["explored"]:
                self._data["explored"].append(cell)
                if len(self._data["explored"]) > 500:
                    self._data["explored"] = self._data["explored"][-500:]
                self.save()

    def remember_danger(self, label: str, pos=None) -> None:
        entry = {"label": label}
        if isinstance(pos, (list, tuple)) and len(pos) >= 3:
            entry["pos"] = [round(float(x), 1) for x in pos[:3]]
        with self._lock:
            if entry not in self._data["dangers"]:
                self._data["dangers"].append(entry)
                self._data["dangers"] = self._data["dangers"][-50:]
                self.save()

    def add_note(self, text: str) -> None:
        with self._lock:
            self._data["notes"].append(text)
            self._data["notes"] = self._data["notes"][-50:]
            self.save()

    def clear(self) -> None:
        with self._lock:
            self._data = {"explored": [], "dangers": [], "notes": []}
            self.save()

    # ------------------------------------------------------------------ 读取
    def context(self, max_chars: int = 400) -> str:
        with self._lock:
            explored = len(self._data["explored"])
            dangers = self._data["dangers"][-5:]
            notes = self._data["notes"][-3:]
        lines = [f"已探索区域：{explored} 格"]
        if dangers:
            lines.append("已知危险：" + "；".join(str(d.get("label", d)) for d in dangers))
        if notes:
            lines.append("笔记：" + "；".join(notes))
        return ("\n".join(lines))[:max_chars]

    def stats(self) -> dict:
        with self._lock:
            return {k: len(v) for k, v in self._data.items()}


class GoalManager:
    """预设目标池：Agent 从池里挑，而不是自己编目标。"""

    DEFAULT_POOL = [
        "探索没去过的区域",
        "收集附近的资源/物品",
        "清理附近的敌人",
        "保持生命值，找安全处恢复",
    ]

    def __init__(self, path: str | Path = "memory/game_goals.json",
                 pool: list[str] | None = None):
        self.path = Path(path)
        self.pool = pool or list(self.DEFAULT_POOL)
        self._lock = threading.Lock()
        self._current = self.pool[0] if self.pool else ""
        self._completed: list[str] = []
        self._load()

    def _load(self) -> None:
        try:
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self._current = data.get("current") or self._current
                self._completed = data.get("completed", [])
        except Exception:
            pass

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps({"current": self._current, "completed": self._completed},
                           ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def current(self) -> str:
        with self._lock:
            return self._current

    def complete(self, goal: str | None = None) -> str:
        """完成当前目标，挑下一个。"""
        with self._lock:
            done = goal or self._current
            if done:
                self._completed.append(done)
            remaining = [g for g in self.pool if g not in self._completed]
            self._current = remaining[0] if remaining else (self.pool[0] if self.pool else "")
            self.save()
            return self._current

    def context(self) -> str:
        with self._lock:
            return f"当前目标：{self._current}（可选目标池：{'、'.join(self.pool)}）"
