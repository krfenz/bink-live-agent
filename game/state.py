"""游戏状态：结构化输入层（核心重构）。

铁律：**只把精简 JSON 文本喂给决策 LLM，永远不把图片/像素喂进去。**

两条状态来源：

* :class:`PluginStateExtractor`（首选）：Unity 游戏用 BepInEx/MelonLoader 插件
  从内存读状态，写成 JSON（文件或 TCP 行）。纯数据，无图像识别。
* :class:`YoloStateExtractor`（兜底）：没有内存读取时，用 YOLO 检测预定义对象，
  只输出坐标/类别 JSON。图片留在本地，不进 LLM。
* :class:`NullStateExtractor`：占位/测试用。

统一产出 :class:`GameState`：``raw`` 是结构化 dict，``fingerprint`` 用于变化过滤。
"""

from __future__ import annotations

import hashlib
import json
import socket
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger


def fingerprint(state: dict) -> str:
    try:
        blob = json.dumps(state, sort_keys=True, ensure_ascii=False, default=str)
    except Exception:
        blob = str(state)
    return hashlib.sha1(blob.encode("utf-8", errors="ignore")).hexdigest()


#: 只保留这些顶层字段（其余丢弃，降低 token）。
STATE_KEYS = ("ts", "seq", "player", "enemies", "items", "biome", "paused", "ack")


def _round(obj, precision: int):
    if isinstance(obj, float):
        return round(obj, precision)
    if isinstance(obj, list):
        return [_round(x, precision) for x in obj]
    if isinstance(obj, dict):
        return {k: _round(v, precision) for k, v in obj.items()}
    return obj


def _dist(a, b) -> float | None:
    try:
        return round(sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5, 2)
    except Exception:
        return None


def clean_state(raw: dict, max_enemies: int = 5, max_items: int = 5, precision: int = 2) -> dict:
    """清洗/压缩状态：白名单字段、数值取整、列表截断、补距离。纯代码，无 AI。"""
    if not isinstance(raw, dict):
        return {}
    out: dict = {}
    for key in STATE_KEYS:
        if key in raw:
            out[key] = raw[key]

    player = out.get("player")
    ppos = player.get("pos") if isinstance(player, dict) else None

    for key, limit in (("enemies", max_enemies), ("items", max_items)):
        seq = out.get(key)
        if not isinstance(seq, list):
            continue
        trimmed = []
        for entry in seq[:limit]:
            if not isinstance(entry, dict):
                continue
            e = dict(entry)
            if "dist" not in e and ppos and isinstance(e.get("pos"), list):
                d = _dist(ppos, e["pos"])
                if d is not None:
                    e["dist"] = d
            trimmed.append(e)
        out[key] = trimmed

    return _round(out, precision)


@dataclass
class GameState:
    raw: dict = field(default_factory=dict)
    ts: float = field(default_factory=time.time)
    fingerprint: str = ""

    def __post_init__(self):
        if not self.fingerprint:
            self.fingerprint = fingerprint(self.raw)

    @property
    def ack(self) -> dict | None:
        a = self.raw.get("ack")
        return a if isinstance(a, dict) else None

    def to_json(self, max_chars: int = 0, clean: bool = True) -> str:
        """紧凑 JSON 文本（给 LLM 用，默认清洗压缩）。"""
        data = clean_state(self.raw) if clean else self.raw
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str)
        return text[:max_chars] if max_chars else text


# ====================================================================== 提取器
class StateExtractor(ABC):
    @abstractmethod
    def read(self) -> GameState | None:
        """读取一次状态；没有新状态返回 None。"""
        raise NotImplementedError

    def close(self) -> None:
        return None


class NullStateExtractor(StateExtractor):
    """占位提取器：返回固定样例状态（测试/框架用）。"""

    def __init__(self, sample: dict | None = None, repeat: bool = True):
        self.sample = sample or {
            "player": {"x": 0.0, "y": 0.0, "health": 100, "is_grounded": True},
            "nearby_enemies": [],
            "nearby_items": [],
            "current_biome": "unknown",
        }
        self.repeat = repeat
        self._sent = False

    def read(self) -> GameState | None:
        if self._sent and not self.repeat:
            return None
        self._sent = True
        return GameState(raw=dict(self.sample))


class PluginStateExtractor(StateExtractor):
    """读取 Unity 插件（BepInEx/MelonLoader）输出的 JSON 状态。

    两种模式：

    * ``mode="file"``：插件不断覆盖写 ``path``，本类读取文件内容。
    * ``mode="socket"``：插件作为客户端连接 ``host:port``，按行发 JSON。

    只信任结构化字段，读不到就返回 None，绝不阻塞主循环。
    """

    def __init__(self, mode: str = "file", path: str = "", host: str = "127.0.0.1",
                 port: int = 0, timeout: float = 0.5, state_timeout: float = 3.0):
        self.mode = mode
        self.path = Path(path) if path else None
        self.host = host
        self.port = port
        self.timeout = timeout
        self.state_timeout = state_timeout
        self.status = "未连接"
        self._last_ok = 0.0
        self._sock: socket.socket | None = None
        self._server: socket.socket | None = None
        self._conn: socket.socket | None = None
        self._buf = b""
        self._lock = threading.Lock()

    @property
    def healthy(self) -> bool:
        """最近是否收到过有效状态（用于断连暂停）。"""
        return (time.time() - self._last_ok) <= self.state_timeout

    def _mark_ok(self, state: GameState) -> GameState:
        self._last_ok = time.time()
        if self.status != "已连接":
            self.status = "已连接"
            logger.info("[状态] 插件已连接。")
        return state

    def _mark_fail(self, why: str = "") -> None:
        if self._last_ok and (time.time() - self._last_ok) > self.state_timeout:
            if self.status != "断连":
                self.status = "断连"
                logger.warning(f"[状态] 插件断连（>{self.state_timeout}s 无状态）。{why}")

    def read(self) -> GameState | None:
        try:
            if self.mode == "file":
                state = self._read_file()
            elif self.mode == "socket":
                state = self._read_socket()
            else:
                state = None
            if state is not None:
                return self._mark_ok(state)
            self._mark_fail()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[状态] 读取失败：{e}")
            self._mark_fail(str(e))
        return None

    def _read_file(self) -> GameState | None:
        if self.path is None or not self.path.exists():
            return None
        text = self.path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            return None
        data = json.loads(text)
        return GameState(raw=data) if isinstance(data, dict) else None

    def _read_socket(self) -> GameState | None:
        with self._lock:
            if self._server is None:
                self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                self._server.bind((self.host, self.port))
                self._server.listen(1)
                self._server.settimeout(self.timeout)
            if self._conn is None:
                try:
                    self._conn, _ = self._server.accept()
                    self._conn.settimeout(self.timeout)
                    logger.info(f"[状态] 插件已连接：{self.host}:{self.port}")
                except socket.timeout:
                    return None
            try:
                chunk = self._conn.recv(4096)
            except socket.timeout:
                return None
            if not chunk:
                self._conn.close()
                self._conn = None
                return None
            self._buf += chunk
            if b"\n" not in self._buf:
                return None
            line, _, self._buf = self._buf.partition(b"\n")
            text = line.decode("utf-8", errors="ignore").strip()
            if not text:
                return None
            data = json.loads(text)
            return GameState(raw=data) if isinstance(data, dict) else None

    def close(self) -> None:
        for s in (self._conn, self._server, self._sock):
            try:
                if s is not None:
                    s.close()
            except Exception:
                pass
        self._conn = self._server = self._sock = None


class YoloStateExtractor(StateExtractor):
    """兜底：屏幕 -> YOLO 检测 -> 结构化 JSON（坐标/类别），图片不进 LLM。

    需要 ``ultralytics`` 与 ``mss``；未安装时返回 None。
    """

    def __init__(self, source=None, model_path: str = "yolov8n.pt",
                 class_names: list[str] | None = None, conf: float = 0.35):
        self.source = source
        self.model_path = model_path
        self.class_names = class_names or []
        self.conf = conf
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from ultralytics import YOLO  # type: ignore

                self._model = YOLO(self.model_path)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[状态] YOLO 不可用（未安装 ultralytics）：{e}")
                self._model = False
        return self._model or None

    def read(self) -> GameState | None:
        model = self._load()
        if model is None or self.source is None:
            return None
        try:
            frame = self.source.capture()
            results = model.predict(frame, conf=self.conf, verbose=False)
            objects = []
            for r in results:
                for box in getattr(r, "boxes", []):
                    cls_id = int(box.cls[0])
                    name = model.names.get(cls_id, str(cls_id))
                    if self.class_names and name not in self.class_names:
                        continue
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                    objects.append({
                        "name": name,
                        "x": (x1 + x2) / 2,
                        "y": (y1 + y2) / 2,
                        "w": x2 - x1,
                        "h": y2 - y1,
                        "conf": float(box.conf[0]),
                    })
            return GameState(raw={"detected_objects": objects})
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[状态] YOLO 推理失败：{e}")
            return None

    def close(self) -> None:
        if self.source is not None:
            try:
                self.source.close()
            except Exception:
                pass


# ====================================================================== 变化过滤
class StateChangeFilter:
    """只有状态「真正变化」超过阈值，才需要触发决策，过滤微小抖动。"""

    def __init__(self, threshold: float = 0.0, ignore_keys: tuple[str, ...] = ("ts",)):
        self.threshold = threshold
        self.ignore_keys = set(ignore_keys)
        self._last: GameState | None = None

    def _significant(self, old: dict, new: dict) -> bool:
        if self.threshold <= 0:
            return old != new
        # 结构化比较：数值型按归一化差值，其余按相等。
        for key in set(old) | set(new):
            if key in self.ignore_keys:
                continue
            a, b = old.get(key), new.get(key)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                denom = max(abs(a), abs(b), 1.0)
                if abs(a - b) / denom > self.threshold:
                    return True
            elif a != b:
                return True
        return False

    def changed(self, state: GameState) -> bool:
        last = self._last
        self._last = state
        if last is None:
            return True
        if last.fingerprint == state.fingerprint:
            return False
        return self._significant(last.raw, state.raw)
