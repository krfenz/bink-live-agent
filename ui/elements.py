"""界面元素：通用元素检测 + 元素记忆。

不依赖 cv2。两条互补的路子：

* :func:`detect_salient`：**无训练**——用梯度/连通域找「像按钮/图标」的高对比矩形块，
  生界面也能给出候选（这是「遇到其他界面不会」的直接解药）；
* :func:`locate_template`：**有模板**时——归一化互相关（NCC）精确定位已知元素。

:class:`ElementMemory` 按界面 id 存元素（位置/角色/名字/命中次数），落盘
``memory/ui_elements.json``；用 IoU 去重，位置做滑动平均，越用越准。
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from loguru import logger

DEFAULT_PATH = "memory/ui_elements.json"
#: 无训练检测时，缩小到多宽再算梯度（省 CPU）。
DETECT_WIDTH = 270


@dataclass
class Element:
    bbox: list[float]          # 归一化 [x0, y0, x1, y1]
    score: float = 0.0
    role: str = "unknown"      # button / nav / card / popup / text / unknown
    name: str = ""
    text: str = ""
    eid: str = ""
    hits: int = 0
    last_seen: float = field(default_factory=time.time)

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bbox
        return round((x0 + x1) / 2, 4), round((y0 + y1) / 2, 4)

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["bbox"] = [round(float(v), 4) for v in self.bbox]
        return d


def _iou(a: list[float], b: list[float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / ua if ua > 0 else 0.0


# ------------------------------------------------------------------ 无训练检测
def detect_salient(frame, max_elements: int = 12,
                   min_area: float = 0.004, max_area: float = 0.25) -> list[Element]:
    """用梯度 + 连通域找「像控件」的矩形块，返回归一化 bbox。"""
    from PIL import Image
    from scipy import ndimage

    if frame is None:
        return []
    h, w = frame.shape[:2]
    if h == 0 or w == 0:
        return []
    scale = DETECT_WIDTH / w
    small = Image.fromarray(frame).convert("L").resize(
        (DETECT_WIDTH, max(2, int(h * scale))), Image.BILINEAR)
    g = np.asarray(small, dtype=np.float32)
    # 梯度幅值
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, :-1] = np.abs(np.diff(g, axis=1))
    gy[:-1, :] = np.abs(np.diff(g, axis=0))
    mag = np.sqrt(gx * gx + gy * gy)
    if float(mag.max()) < 1e-3:
        return []
    thr = float(np.percentile(mag, 88))
    mask = mag >= max(thr, 8.0)
    # 闭运算把图标/文字连成块（幅度小一点，避免把整块 UI 并成一个大框）。
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3)), iterations=1)
    mask = ndimage.binary_dilation(mask, structure=np.ones((3, 3)))
    labeled, n = ndimage.label(mask)
    if n == 0:
        return []
    sh, sw = g.shape
    out: list[Element] = []
    for sl in ndimage.find_objects(labeled):
        if sl is None:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        bw, bh = x1 - x0, y1 - y0
        if bh < 4 or bw < 8:
            continue
        # 太宽/太高多半是把整块 UI 并在一起了，不是单个控件。
        if bw / sw > 0.62 or bh / sh > 0.42:
            continue
        area = (bw / sw) * (bh / sh)
        if not (min_area <= area <= max_area):
            continue
        aspect = bw / max(bh, 1)
        if not (0.15 <= aspect <= 8.0):
            continue
        score = float(mag[y0:y1, x0:x1].mean())
        out.append(Element(
            bbox=[round(x0 / sw, 4), round(y0 / sh, 4),
                  round(x1 / sw, 4), round(y1 / sh, 4)],
            score=round(score, 2),
        ))
    # 面积大的排前面（更像主按钮），再去重合并
    out.sort(key=lambda e: (e.bbox[2] - e.bbox[0]) * (e.bbox[3] - e.bbox[1]), reverse=True)
    merged: list[Element] = []
    for e in out:
        if all(_iou(e.bbox, m.bbox) < 0.4 for m in merged):
            merged.append(e)
        if len(merged) >= max_elements:
            break
    return merged


# ------------------------------------------------------------------ 模板定位
def _gray_scaled(img, scale: float) -> np.ndarray:
    from PIL import Image

    g = img.convert("L")
    w = max(1, int(g.width * scale)); h = max(1, int(g.height * scale))
    return np.asarray(g.resize((w, h), Image.BILINEAR), dtype=np.float32)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean(); b = b - b.mean()
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6
    return float((a * b).sum() / denom)


def locate_template(frame, template_img, region: list[float] | None = None,
                    threshold: float = 0.6, scale: float = 0.25,
                    step: int = 2) -> tuple[Element | None, float]:
    """在 ``region``（归一化 x0,y0,x1,y1）里 NCC 找模板，返回 (Element, 分)。"""
    from PIL import Image

    if frame is None or template_img is None:
        return None, 0.0
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = (region if region else [0.0, 0.0, 1.0, 1.0])
    rx0, ry0 = int(x0 * w), int(y0 * h)
    crop = Image.fromarray(frame[ry0:int(y1 * h), rx0:int(x1 * w)])
    R = _gray_scaled(crop, scale)
    T = _gray_scaled(template_img, scale)
    th, tw = T.shape
    if R.shape[0] < th or R.shape[1] < tw:
        return None, 0.0
    best = (-2.0, 0, 0)
    for yy in range(0, R.shape[0] - th + 1, step):
        for xx in range(0, R.shape[1] - tw + 1, step):
            s = _ncc(R[yy:yy + th, xx:xx + tw], T)
            if s > best[0]:
                best = (s, xx, yy)
    s, xx, yy = best
    if s < threshold:
        return None, round(s, 3)
    bx0 = (rx0 + (xx) / scale) / w
    by0 = (ry0 + (yy) / scale) / h
    bx1 = (rx0 + (xx + tw) / scale) / w
    by1 = (ry0 + (yy + th) / scale) / h
    el = Element(bbox=[round(bx0, 4), round(by0, 4), round(bx1, 4), round(by1, 4)],
                 score=round(s, 3))
    return el, round(s, 3)


# ------------------------------------------------------------------ 元素记忆
class ElementMemory:
    def __init__(self, path: str | Path = DEFAULT_PATH, save_interval: float = 5.0,
                 max_per_screen: int = 30, max_screens: int = 200):
        self.path = Path(path)
        self.save_interval = float(save_interval)
        #: 容量上限：每个界面最多留多少个元素、最多记多少个界面（防无界增长吃内存）。
        self.max_per_screen = max(4, int(max_per_screen))
        self.max_screens = max(20, int(max_screens))
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {}
        self._seq = 0
        self._last_save = 0.0
        self._dirty = False
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        self._data = raw.get("screens", {})
        self._seq = int(raw.get("seq", 0))

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps({"seq": self._seq, "screens": self._data},
                           ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[元素] 保存失败：{e}")

    def _maybe_save(self, force: bool = False) -> None:
        """节流落盘：避免每次检测都重写整个 JSON。"""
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

    def observe(self, screen_id: str, detections: list[Element]) -> list[Element]:
        """把本次检测并入某界面的元素表（IoU 去重、位置滑动平均）。返回更新后的元素。"""
        with self._lock:
            entry = self._data.setdefault(screen_id, {"elements": []})
            known: list[dict] = entry["elements"]
            for det in detections:
                hit = None
                for k in known:
                    if _iou(det.bbox, k["bbox"]) >= 0.5:
                        hit = k
                        break
                if hit is None:
                    self._seq += 1
                    det.eid = f"e_{self._seq:04d}"
                    det.hits = 1
                    known.append(det.to_dict())
                else:
                    a = 0.6
                    hit["bbox"] = [round(a * old + (1 - a) * new, 4)
                                   for old, new in zip(hit["bbox"], det.bbox)]
                    hit["hits"] = int(hit.get("hits", 0)) + 1
                    hit["score"] = det.score
                    hit["last_seen"] = time.time()
                    det.eid = hit.get("eid", "")
                    det.hits = hit["hits"]
                    det.bbox = list(hit["bbox"])
            # 容量控制：每界面元素上限 + 界面总数上限（防无界增长）。
            if len(known) > self.max_per_screen:
                known.sort(key=lambda k: (k.get("hits", 0), k.get("last_seen", 0.0)),
                           reverse=True)
                del known[self.max_per_screen:]
            if len(self._data) > self.max_screens:
                def _last(kv):
                    els = kv[1].get("elements", [])
                    return max((e.get("last_seen", 0.0) for e in els), default=0.0)

                order = sorted(self._data.items(), key=_last)
                for sid, _ in order[:len(self._data) - self.max_screens]:
                    self._data.pop(sid, None)
            self._maybe_save()
            return detections

    def elements(self, screen_id: str) -> list[Element]:
        entry = self._data.get(screen_id, {})
        out = []
        for k in entry.get("elements", []):
            out.append(Element(bbox=list(k["bbox"]), score=k.get("score", 0.0),
                               role=k.get("role", "unknown"), name=k.get("name", ""),
                               text=k.get("text", ""), eid=k.get("eid", ""),
                               hits=int(k.get("hits", 0)),
                               last_seen=k.get("last_seen", 0.0)))
        return out

    def label(self, screen_id: str, eid: str, name: str = "", role: str = "",
              text: str = "") -> None:
        with self._lock:
            for k in self._data.get(screen_id, {}).get("elements", []):
                if k.get("eid") == eid:
                    if name:
                        k["name"] = name
                    if role:
                        k["role"] = role
                    if text:
                        k["text"] = text
            self._maybe_save(force=True)

    def find(self, screen_id: str, name: str) -> Element | None:
        for e in self.elements(screen_id):
            if e.name == name:
                return e
        return None

    def count(self) -> int:
        return sum(len(v.get("elements", [])) for v in self._data.values())
