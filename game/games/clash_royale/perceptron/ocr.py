"""OCR 工具（对齐 KataCR 的 OCR 用法）。

* :func:`read_texts` —— 整帧文字框（复用 ``ui.ocr`` 的 RapidOCR 单例）；
* :func:`read_number` —— **裁剪区域内读数字**（塔血用，参考 ``RewardBuilder._ocr_hp``）；
* :func:`match_name` —— 卡名容错匹配（编辑距离，参考 ``ActionBuilder._ocr_text``）。

RapidOCR 为英文/数字模型，读「卡名」英文文本与「塔血数字」都适用。
"""

from __future__ import annotations

from .utils import edit_distance


def read_texts(frame):
    """整帧文字框（归一化坐标）；失败返回 []。"""
    try:
        from ui.ocr import shared_reader

        return shared_reader().read(frame)
    except Exception:
        return []


def _digits(s: str) -> str:
    return "".join(c for c in str(s) if c.isdigit())


def read_number(frame, xyxy_norm, min_conf: float = 0.5) -> int | None:
    """在归一化框 ``(x0,y0,x1,y1)`` 内读整数；读不到返回 ``None``（绝不瞎报）。"""
    if frame is None:
        return None
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = [int(round(v * s)) for v, s in zip(xyxy_norm, (W, H, W, H))]
    x0, x1 = max(0, min(W, x0)), max(0, min(W, x1))
    y0, y1 = max(0, min(H, y0)), max(0, min(H, y1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    crop = frame[y0:y1, x0:x1]
    for f in (crop, crop[..., ::-1] if crop.ndim == 3 else crop):   # 原图 + 反色各试一次
        for t in read_texts(f):
            d = _digits(t.text)
            if d and t.conf >= min_conf:
                try:
                    return int(d)
                except Exception:
                    continue
    return None


def match_name(rec: str, candidates, max_dist: int = 2) -> str | None:
    """OCR 文本 -> 候选卡名（编辑距离 <= ``max_dist``，参考的 ``edit_distance`` 容错）。"""
    r = "".join(c for c in (rec or "").lower() if c.isalpha())
    if not r:
        return None
    best, best_d = None, max_dist + 1
    for name in candidates or []:
        t = str(name).lower().replace("-", "").replace("_", "")
        d = edit_distance(r, t)
        if d < best_d:
            best, best_d = name, d
    return best if best_d <= max_dist else None


__all__ = ["read_texts", "read_number", "match_name"]
