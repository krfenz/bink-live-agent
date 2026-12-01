"""卡牌**视觉检测**：在画面里自己找出卡牌的位置（不写死坐标）。

思路（对标参考的 YOLO 检测，这里是轻量经典 CV）：
卡牌是**圆角矩形 + 明显边框**，尺寸/宽高比相近。用边缘 + 轮廓找出所有
「卡牌大小、卡牌比例」的矩形 -> 按行/列排序 -> 得到卡框，再逐框分类。

于是**滚动、换界面都不怕**——框是"看出来"的，不是写死的。
"""

from __future__ import annotations

import numpy as np


def locate_cards(frame, reader=None):
    """**数据驱动定位**：用 OCR 找每张卡上的「N级/满级」文字 -> 推出卡框（不写死网格）。

    每张卡底部都有等级文字；按行/列聚类得到卡中心，卡尺寸由行列间距推出。
    滚动后文字跟着卡走，所以**滚动也不怕**。
    返回归一化卡框 ``[(x0,y0,x1,y1)]``（行→列排序）。
    """
    if frame is None:
        return []
    if reader is None:
        from ui.ocr import shared_reader

        reader = shared_reader()
    try:
        texts = reader.read(frame)
    except Exception:
        return []
    lv = [t for t in texts if (t.text.endswith("级") or t.text == "满级") and len(t.text) <= 4]
    if len(lv) < 2:
        return []
    # 行聚类（cy 接近的归一行）
    lv.sort(key=lambda t: t.cy)
    rows: list[list] = []
    for t in lv:
        if rows and abs(t.cy - rows[-1][-1].cy) < 0.05:
            rows[-1].append(t)
        else:
            rows.append([t])
    row_ys = [sum(t.cy for t in r) / len(r) for r in rows]
    # 列聚类（取所有行的 x）
    xs = sorted(t.cx for t in lv)
    cols: list[float] = []
    for x in xs:
        if cols and abs(x - cols[-1]) < 0.08:
            cols[-1] = (cols[-1] + x) / 2
        else:
            cols.append(x)
    if len(cols) >= 2:
        cg = sorted(cols[i + 1] - cols[i] for i in range(len(cols) - 1))
        card_w = cg[len(cg) // 2] * 0.88
    else:
        card_w = 0.20
    # 卡高用**卡牌宽高比**推算（≈0.775），不要用行距——行距会被下方「收藏预览行」
    # 拉大，导致卡框整体上移、点不中卡（旧版 DeckLabeler 认不到卡名就是这个原因）。
    card_h = card_w * 0.775
    # 等级文字在卡底附近：卡中心 = 等级文字上移约 0.24 个卡高。
    boxes = []
    for ry in row_ys:
        for cx in cols:
            cy = ry - card_h * 0.24
            boxes.append((round(cx - card_w / 2, 4), round(cy - card_h / 2, 4),
                          round(cx + card_w / 2, 4), round(cy + card_h / 2, 4)))
    return boxes

