"""界面图（世界模型）：节点=界面，边=「动作 → 到达界面」。

替代原来扁平、无方向、无法寻路的探索记录。支持：

* ``observe_transition(src, key, dst)``：记录/加强一条边（同一动作可能到不同界面，按计数取众数）；
* ``path(src, dst)``：按成功率加权最短路，返回要依次执行的动作 key 列表；
* ``mark(sid, name)`` / ``find(name)``：给界面起名（lobby / result / cards），用于定目标。

落盘 ``memory/ui_graph.json``。
"""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

DEFAULT_PATH = "memory/ui_graph.json"


@dataclass
class Edge:
    src: str
    key: str                       # 动作签名，如 tap:battle / scroll:down / back
    dsts: dict = field(default_factory=dict)   # dst -> 成功次数
    fail: int = 0
    last_used: float = field(default_factory=time.time)

    @property
    def dst(self) -> str:
        if not self.dsts:
            return ""
        return max(self.dsts.items(), key=lambda kv: kv[1])[0]

    @property
    def ok(self) -> int:
        return int(sum(self.dsts.values()))

    def cost(self) -> float:
        # 成功越多越便宜，失败越多越贵（用于寻路）。
        return (1.0 / (1.0 + self.ok)) + 0.4 * self.fail


class ScreenGraph:
    def __init__(self, path: str | Path = DEFAULT_PATH, save_interval: float = 5.0,
                 max_edges: int = 3000):
        self._file = Path(path)
        self.save_interval = float(save_interval)
        #: 边数上限（超过淘汰最久未用的），防界面图无界增长。
        self.max_edges = max(200, int(max_edges))
        self._lock = threading.Lock()
        self._names: dict[str, str] = {}          # sid -> 语义名
        self._edges: dict[str, Edge] = {}         # f"{src}|{key}" -> Edge
        self._last_save = 0.0
        self._dirty = False
        self._load()

    # ------------------------------------------------------------------ 存储
    def _load(self) -> None:
        if not self._file.exists():
            return
        try:
            raw = json.loads(self._file.read_text(encoding="utf-8"))
        except Exception:
            return
        self._names = raw.get("names", {})
        for e in raw.get("edges", []):
            try:
                edge = Edge(src=e["src"], key=e["key"], dsts=dict(e.get("dsts", {})),
                            fail=int(e.get("fail", 0)), last_used=float(e.get("last", 0)))
                self._edges[f"{edge.src}|{edge.key}"] = edge
            except Exception:
                continue

    def _save(self) -> None:
        try:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "names": self._names,
                "edges": [
                    {"src": e.src, "key": e.key, "dsts": e.dsts,
                     "fail": e.fail, "last": e.last_used}
                    for e in self._edges.values()
                ],
            }
            self._file.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
        except Exception as ex:  # noqa: BLE001
            logger.debug(f"[界面图] 保存失败：{ex}")

    def _maybe_save(self, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last_save) < self.save_interval:
            self._dirty = True
            return
        self._last_save = now
        self._dirty = False
        self._save()

    def flush(self) -> None:
        with self._lock:
            if self._dirty:
                self._last_save = time.time()
                self._dirty = False
                self._save()

    # ------------------------------------------------------------------ 写
    def observe_transition(self, src: str, key: str, dst: str) -> None:
        if not src or not key or not dst or src == dst:
            return
        with self._lock:
            edge = self._edges.get(f"{src}|{key}")
            if edge is None:
                edge = Edge(src=src, key=key)
                self._edges[f"{src}|{key}"] = edge
            if dst not in edge.dsts:
                logger.info(f"[界面图] 学到新边：{src} --{key}--> {dst}"
                            f"（共 {len(self._edges)} 边 / {len(self._names)} 命名屏）")
            edge.dsts[dst] = int(edge.dsts.get(dst, 0)) + 1
            edge.last_used = time.time()
            if len(self._edges) > self.max_edges:
                order = sorted(self._edges.items(), key=lambda kv: kv[1].last_used)
                for k, _ in order[:len(self._edges) - self.max_edges]:
                    self._edges.pop(k, None)
            self._maybe_save()

    def observe_failure(self, src: str, key: str) -> None:
        if not src or not key:
            return
        with self._lock:
            edge = self._edges.get(f"{src}|{key}")
            if edge is not None:
                edge.fail += 1
                self._maybe_save()

    def mark(self, sid: str, name: str) -> None:
        if not sid or not name:
            return
        with self._lock:
            if self._names.get(sid) != name:
                self._names[sid] = name
                self._maybe_save()

    def find(self, name: str) -> str:
        for sid, n in self._names.items():
            if n == name:
                return sid
        return ""

    # ------------------------------------------------------------------ 读
    def edges_from(self, src: str) -> list[Edge]:
        return [e for e in self._edges.values() if e.src == src and e.dst]

    def edge(self, src: str, key: str) -> Edge | None:
        return self._edges.get(f"{src}|{key}")

    def path(self, src: str, dst: str, max_depth: int = 8) -> list[str]:
        """返回从 src 到 dst 的动作 key 序列（Dijkstra，成功率高者优先）。"""
        if not src or not dst or src == dst:
            return []
        import heapq

        dist = {src: 0.0}
        prev: dict[str, tuple[str, str]] = {}
        pq = [(0.0, src)]
        seen = set()
        while pq:
            d, node = heapq.heappop(pq)
            if node in seen:
                continue
            seen.add(node)
            if node == dst:
                break
            for e in self.edges_from(node):
                nd = d + e.cost()
                nxt = e.dst
                if nd < dist.get(nxt, 1e9):
                    dist[nxt] = nd
                    prev[nxt] = (node, e.key)
                    heapq.heappush(pq, (nd, nxt))
        if dst not in prev:
            return []
        keys = []
        cur = dst
        while cur != src and cur in prev:
            p, key = prev[cur]
            keys.append(key)
            cur = p
            if len(keys) > max_depth:
                return []
        keys.reverse()
        return keys

    def stats(self) -> dict:
        return {"nodes_named": len(self._names), "edges": len(self._edges)}
