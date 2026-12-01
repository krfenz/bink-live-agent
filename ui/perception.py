"""屏幕感知：用感知哈希把画面聚成稳定界面 id，替代脆弱的 12x12 md5。

做法（零重依赖，PIL + numpy + scipy）：

* 对画面算 **pHash**（DCT 低频，抗光照/压缩）+ **dHash**（水平梯度，抗亮度）；
* 用两段汉明距离在已知界面里找最近邻，够近就归为同一界面，否则登记为新界面；
* 界面表落盘 ``memory/ui_screens.json``，跨进程复用，不再「同一界面每次新 id」。

用法::

    from ui.perception import ScreenMemory

    sm = ScreenMemory("memory/ui_screens.json")
    sid = sm.identify(frame)        # -> "s_lobby" / "s_0003" ...
    sm.rename(sid, "lobby")
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from loguru import logger

DEFAULT_PATH = "memory/ui_screens.json"
#: 两段哈希（共 128 bit）的汉明距离上限，越小越严格。
DEFAULT_MAX_DISTANCE = 22


def _gray(frame, size: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    if isinstance(frame, np.ndarray):
        img = Image.fromarray(frame)
    else:
        img = frame
    g = img.convert("L").resize(size, Image.BILINEAR)
    return np.asarray(g, dtype=np.float32)


def _bits_to_int(bits: np.ndarray) -> int:
    out = 0
    for b in bits.ravel():
        out = (out << 1) | int(b)
    return out


def dhash(frame, size: int = 8) -> int:
    """水平梯度哈希：相邻像素比较，共 ``size*size`` bit。"""
    g = _gray(frame, (size + 1, size))
    return _bits_to_int(g[:, 1:] > g[:, :-1])


def phash(frame, size: int = 8, highfreq_factor: int = 4) -> int:
    """DCT 低频哈希：取左上低频块与中位数比较，共 ``size*size`` bit。"""
    from scipy.fftpack import dct

    n = size * highfreq_factor
    g = _gray(frame, (n, n))
    d = dct(dct(g, axis=0, norm="ortho"), axis=1, norm="ortho")
    low = d[:size, :size]
    med = float(np.median(low))
    return _bits_to_int(low > med)


def _hamming(a: int, b: int) -> int:
    return int(bin(a ^ b).count("1"))


def hashes(frame) -> tuple[int, int]:
    return phash(frame), dhash(frame)


@dataclass
class ScreenNode:
    id: str
    name: str = ""
    phash: int = 0
    dhash: int = 0
    visits: int = 0
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    samples: list[tuple[int, int]] = field(default_factory=list)

    def display(self) -> str:
        return self.name or self.id

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["samples"] = [list(s) for s in self.samples[-8:]]
        return d


class ScreenMemory:
    def __init__(self, path: str | Path = DEFAULT_PATH,
                 max_distance: int = DEFAULT_MAX_DISTANCE,
                 save_interval: float = 5.0, max_nodes: int = 300):
        self.path = Path(path)
        self.max_distance = int(max_distance)
        self.save_interval = float(save_interval)
        #: 界面总数上限（超过就淘汰最久没见的，防无界增长）。
        self.max_nodes = max(20, int(max_nodes))
        self._lock = threading.Lock()
        self._nodes: dict[str, ScreenNode] = {}
        self._seq = 0
        self._last_save = 0.0
        self._dirty = False
        self._load()

    # ------------------------------------------------------------------ 存储
    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        for item in raw.get("nodes", []):
            try:
                node = ScreenNode(
                    id=item["id"], name=item.get("name", ""),
                    phash=int(item["phash"]), dhash=int(item["dhash"]),
                    visits=int(item.get("visits", 0)),
                    first_seen=float(item.get("first_seen", time.time())),
                    last_seen=float(item.get("last_seen", time.time())),
                    samples=[tuple(s) for s in item.get("samples", [])],
                )
                self._nodes[node.id] = node
            except Exception:
                continue
        self._seq = int(raw.get("seq", len(self._nodes)))

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = {"seq": self._seq,
                    "nodes": [n.to_dict() for n in self._nodes.values()]}
            self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[屏幕] 保存失败：{e}")

    # ------------------------------------------------------------------ 识别
    def _match(self, p: int, d: int) -> ScreenNode | None:
        best: ScreenNode | None = None
        best_dist = self.max_distance + 1
        for node in self._nodes.values():
            dist = _hamming(p, node.phash) + _hamming(d, node.dhash)
            if dist < best_dist:
                best, best_dist = node, dist
        return best if best_dist <= self.max_distance else None

    def identify(self, frame) -> ScreenNode:
        """返回画面所属界面节点（自动新建/累加访问）。"""
        p, d = hashes(frame)
        with self._lock:
            node = self._match(p, d)
            is_new = node is None
            if is_new:
                self._seq += 1
                node = ScreenNode(id=f"s_{self._seq:04d}", phash=p, dhash=d)
                self._nodes[node.id] = node
                logger.info(f"[屏幕] 发现新界面 {node.id}（共 {len(self._nodes)} 个）")
            node.visits += 1
            node.last_seen = time.time()
            if node.visits % 5 == 1:
                node.samples.append((p, d))
                node.samples = node.samples[-8:]
            # 容量控制：超过上限就淘汰最久没见的界面。
            if len(self._nodes) > self.max_nodes:
                order = sorted(self._nodes.values(), key=lambda n: n.last_seen)
                for n in order[:len(self._nodes) - self.max_nodes]:
                    self._nodes.pop(n.id, None)
            self._maybe_save(force=is_new)
            return node

    def _maybe_save(self, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last_save) < self.save_interval:
            self._dirty = True
            return
        self._last_save = now
        self._dirty = False
        self._save()

    def rename(self, sid: str, name: str) -> None:
        with self._lock:
            node = self._nodes.get(sid)
            if node is not None:
                node.name = name
                self._save()

    def get(self, sid: str) -> ScreenNode | None:
        return self._nodes.get(sid)

    def flush(self) -> None:
        with self._lock:
            if self._dirty:
                self._last_save = time.time()
                self._dirty = False
                self._save()

    def count(self) -> int:
        return len(self._nodes)

    def known(self) -> list[ScreenNode]:
        return sorted(self._nodes.values(), key=lambda n: -n.visits)
