"""OCR 文字理解（RapidOCR，纯 onnxruntime）。

给通用 UI 智能体补上「语义」：识别界面上的文字 + 位置，用于

* **认界面**：读「商店/部落/活动/卡组/回放…」-> 给界面起有意义的名字（替代无意义的哈希 id）；
* **找按钮**：按文字（如「领取/确定/表情/升级」）定位并点击；
* **判断新 UI**：读到没见过的文字组合 -> 交给探索器/提问。

零副作用、可单独用：``OcrReader().read(frame) -> [TextBox]``。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from loguru import logger


@dataclass
class TextBox:
    text: str
    conf: float = 1.0
    cx: float = 0.0            # 归一化中心
    cy: float = 0.0
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)   # 归一化 x0,y0,x1,y1

    def to_dict(self) -> dict:
        return {"text": self.text, "conf": round(self.conf, 3),
                "cx": round(self.cx, 4), "cy": round(self.cy, 4)}


class OcrReader:
    """RapidOCR 封装（懒加载；线程安全）。"""

    def __init__(self, engine=None):
        self._engine = engine
        self._lock = threading.Lock()
        self._failed = False

    def _get(self):
        if self._engine is None and not self._failed:
            with self._lock:
                if self._engine is None and not self._failed:
                    try:
                        from rapidocr_onnxruntime import RapidOCR

                        self._engine = RapidOCR()
                    except Exception as e:  # noqa: BLE001
                        self._failed = True
                        logger.warning(f"[OCR] 初始化失败：{e}")
        return self._engine

    def read(self, frame) -> list[TextBox]:
        """返回画面上的文字框（归一化坐标）。失败返回空列表。"""
        if frame is None:
            return []
        eng = self._get()
        if eng is None:
            return []
        try:
            h, w = frame.shape[:2]
        except Exception:
            return []
        try:
            res, _ = eng(frame)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[OCR] 识别失败：{e}")
            return []
        out: list[TextBox] = []
        for item in (res or []):
            try:
                box, text, conf = item[0], item[1], (item[2] if len(item) > 2 else 1.0)
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                x0, x1 = min(xs) / w, max(xs) / w
                y0, y1 = min(ys) / h, max(ys) / h
                out.append(TextBox(
                    text=str(text).strip(), conf=float(conf),
                    cx=(x0 + x1) / 2, cy=(y0 + y1) / 2,
                    bbox=(x0, y0, x1, y1),
                ))
            except Exception:
                continue
        return out

    @staticmethod
    def find(texts: list[TextBox], keywords: list[str],
             exclude: list[str] | None = None) -> TextBox | None:
        """按关键词子串找文字框；返回命中「最长关键词」的框。"""
        exclude = exclude or []
        best: TextBox | None = None
        best_len = 0
        for t in texts:
            if any(x in t.text for x in exclude):
                continue
            for kw in keywords:
                if kw and kw in t.text and len(kw) > best_len:
                    best, best_len = t, len(kw)
        return best


__all__ = ["TextBox", "OcrReader", "shared_reader"]

#: 全局共享的 OCR 引擎（RapidOCR 模型较重，**只加载一份**，避免多份内存）。
_shared: "OcrReader | None" = None


def shared_reader() -> "OcrReader":
    """返回进程内共享的 OcrReader（懒加载单例）。"""
    global _shared
    if _shared is None:
        _shared = OcrReader()
    return _shared
