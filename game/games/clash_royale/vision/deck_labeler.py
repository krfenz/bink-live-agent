"""自主认卡组（对标 KataCR 用 OCR 读卡名）。

流程（全自动，无需人工喂标签）：

1. 进「卡组」界面；
2. 逐格点开一张卡 —— 游戏会把**卡名**显示在卡面上；
3. OCR 读中文卡名 -> :data:`card_names_zh.ZH2EN` 反查英文 ID；
4. 用「干净帧」裁下该格卡面，按卡名存成模板（手牌匹配器 + 卡组模板都写）。

学到的模板让手牌识别立刻可用，且可随对局继续精修。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from loguru import logger

from .card_names_zh import ZH2EN

#: 卡框**由 OCR 等级文字定位**（`card_grid_detect.locate_cards`），不写死网格坐标。

#: 手牌模板目录（cards_ncc 用）与卡组模板目录
HAND_DIR = Path(__file__).resolve().parent / "assets" / "cards"
DECK_DIR = Path(__file__).resolve().parent / "assets" / "cards_deck"

#: 认到的卡组落盘位置（供决策层读取真实卡组）
DECK_PATH = Path("memory/cr_deck.json")


def match_card_name(text: str) -> str:
    """OCR 文本 -> 英文卡 ID。容忍截断（如「哥布林巨」-> 哥布林巨人）。"""
    t = (text or "").strip().replace(" ", "")
    if not t:
        return ""
    if t in ZH2EN:
        return ZH2EN[t]
    best = ""
    for zh in ZH2EN:
        if len(zh) < 3:
            continue
        if zh.startswith(t) or t.startswith(zh) or (len(t) >= 3 and t in zh):
            if len(zh) > len(best):
                best = zh
    return ZH2EN.get(best, "")


class DeckLabeler:
    def __init__(self, adb, ocr=None):
        self.adb = adb
        self._ocr = ocr
        self.last = {}

    def _ocr_engine(self):
        if self._ocr is None:
            from ui.ocr import shared_reader

            self._ocr = shared_reader()
        return self._ocr

    def _read_name(self, frame, cx: int = -1, cy: int = -1,
                   max_dist: float = 0.12) -> str:
        """OCR 卡名；给定 (cx,cy) 时只认「点击卡附近」的文本，避免认到别处的字。"""
        try:
            texts = self._ocr_engine().read(frame)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[认卡组] OCR 失败：{e}")
            return ""
        if cx < 0:
            for t in texts:
                name = match_card_name(t.text)
                if name:
                    return name
            return ""
        try:
            h, w = frame.shape[:2]
        except Exception:
            h, w = 2400, 1080
        cands = []
        for t in texts:
            name = match_card_name(t.text)
            if not name:
                continue
            d = ((t.cx - cx / w) ** 2 + (t.cy - cy / h) ** 2) ** 0.5
            cands.append((d, name))
        if not cands:
            return ""
        cands.sort()
        # 距离门控：只接受足够靠近点击卡的卡名，否则宁缺毋滥。
        return cands[0][1] if cands[0][0] <= max_dist else ""

    def _ensure_deck(self) -> bool:
        """确保处于「卡组」界面（8 张卡那页）。

        处理三种状态：① 点开卡后的**面板**（我的牌库/移除/信息）-> 点「确定」收起；
        ② 收藏页 -> 切「卡组」标签；③ 其它 -> 从大厅点底部「卡牌」。
        """
        for _ in range(6):
            f = self.adb.screencap()
            if f is None:
                return False
            try:
                texts = self._ocr_engine().read(f)
            except Exception:
                texts = []
            blob = " ".join(t.text for t in texts)
            # ① 面板开着（点开卡后，「卡组」标签被盖住）
            if ("我的牌库" in blob or "移除" in blob or "信息" in blob) and "卡组" not in blob:
                if self._tap_text(texts, "确定"):
                    time.sleep(1.5)
                    continue
            # ② 已在卡组页
            if "卡组" in blob and "我的牌库" not in blob:
                return True
            # ③ 收藏页 -> 切「卡组」
            if "我的牌库" in blob or "已收集" in blob:
                self._tap_text(texts, "卡组")
                time.sleep(1.5)
                continue
            # ④ 从大厅点底部「卡牌」
            try:
                self.adb.tap(int(0.28 * 1080), int(0.971 * 2400))
            except Exception:
                return False
            time.sleep(2.5)
        return False

    def _tap_text(self, texts, target: str) -> bool:
        for t in texts:
            if t.text.strip() == target:
                try:
                    self.adb.tap(int(t.cx * 1080), int(t.cy * 2400))
                    return True
                except Exception:
                    return False
        return False

    def _read_card_at(self, x: int, y: int, retries: int = 5):
        """点开某张卡并读卡名（**多点几次、换位置试**，直到弹出卡名/面板）。

        点不中时用中心附近偏移重试；识别到「信息/使用/移除」面板即认为选中，
        再 OCR 卡名。返回 ``(name, post, texts)``。
        """
        offsets = [(0, 0), (0, -30), (0, 30), (-30, 0), (30, 0), (0, -60), (0, 60)]
        post = None
        texts = []
        for i in range(max(1, retries)):
            ox, oy = offsets[i % len(offsets)]
            try:
                self.adb.tap(x + ox, y + oy)
            except Exception:
                pass
            time.sleep(1.3)
            post = self.adb.screencap()
            try:
                texts = self._ocr_engine().read(post)
            except Exception:
                texts = []
            name = self._match_any(texts)
            if name:
                return name, post, texts
            blob = " ".join(t.text for t in texts)
            # 面板已开（选中了）但名字漏读 -> 再试一次
            if any(k in blob for k in ("信息", "使用", "移除", "我的牌库")):
                time.sleep(0.4)
        return "", post, texts

    def _match_any(self, texts) -> str:
        for t in texts:
            name = match_card_name(t.text)
            if name:
                return name
        return ""

    def _read_name_crop(self, frame, box) -> str:
        """只 OCR「被点击那张卡」的区域（卡名就叠加在卡面上），噪声最小。"""
        x0, y0, x1, y1 = box
        crop = frame[max(0, y0):y1, max(0, x0):x1]
        if crop.size == 0:
            return ""
        try:
            texts = self._ocr_engine().read(crop)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[认卡组] OCR 失败：{e}")
            return ""
        for t in texts:
            name = match_card_name(t.text)
            if name:
                return name
        return ""

    def learn(self, frame=None, close: bool = True) -> dict:
        """在卡组界面自主认卡（逐张：确保卡组页 -> 点卡 -> 读卡名 -> 收面板）。

        **卡框由 OCR 等级文字定位**（`locate_cards`），不写死网格。
        """
        from PIL import Image

        from .card_grid_detect import locate_cards

        labels: dict[int, str] = {}
        crops: list = []
        n = 8
        for i in range(n):
            if not self._ensure_deck():
                logger.warning("[认卡组] 进不了卡组界面，停止")
                break
            frame = self.adb.screencap()
            if frame is None:
                break
            h, w = frame.shape[:2]
            boxes = locate_cards(frame)
            if not boxes:
                logger.warning("[认卡组] 未定位到卡（OCR 等级文字失败）")
                break
            if i == 0:
                # 卡组固定 8 张：locate_cards 会按「行×列」生成笛卡尔积框，
                # 右下角「预览卡」会多出一行（空白格+预览），取行序前 8 个即卡组。
                n = min(len(boxes), 8)
            if i >= len(boxes):
                break
            x0, y0, x1, y1 = boxes[i]
            X0, Y0, X1, Y1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
            crops.append(frame[max(0, Y0):Y1, max(0, X0):X1])
            cx, cy = (X0 + X1) // 2, (Y0 + Y1) // 2
            try:
                self.adb.tap(cx, cy)
            except Exception:
                continue
            time.sleep(1.4)
            post = self.adb.screencap()
            name = self._read_name(post)
            if not name:
                time.sleep(0.7)
                name = self._read_name(self.adb.screencap())
            labels[i] = name
            logger.info(f"[认卡组] 槽{i + 1} -> {name or '未知'}")
            # 收起面板（点「确定」；会回大厅，下轮 _ensure_deck 再进）。
            try:
                texts = self._ocr_engine().read(post)
                if not self._tap_text(texts, "确定"):
                    self.adb.tap(cx, cy)
            except Exception:
                pass
            time.sleep(1.0)
        if close:
            try:
                self.adb.tap(540, int(0.965 * 2400))
            except Exception:
                pass

        saved = []
        HAND_DIR.mkdir(parents=True, exist_ok=True)
        DECK_DIR.mkdir(parents=True, exist_ok=True)
        for i, crop in enumerate(crops):
            name = labels.get(i)
            if not name or crop.size == 0:
                continue
            Image.fromarray(crop).save(HAND_DIR / f"{name}.png")
            Image.fromarray(crop).save(DECK_DIR / f"{name}.png")
            saved.append(name)
        self.last = labels
        # 把认到的卡组落盘，供决策层用真实卡组（替代写死的默认卡组）。
        # **不覆盖更好的结果**：只认到一部分（比已记住的少）时保留旧的，避免把好卡组冲掉。
        names = [labels[i] for i in sorted(labels) if labels[i]]
        if names:
            try:
                DECK_PATH.parent.mkdir(parents=True, exist_ok=True)
                old: list[str] = []
                try:
                    if DECK_PATH.exists():
                        old = [str(c) for c in (json.loads(
                            DECK_PATH.read_text(encoding="utf-8")).get("deck") or []) if c]
                except Exception:
                    old = []
                if len(names) >= len(old):
                    DECK_PATH.write_text(json.dumps({"deck": names}, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
                    logger.info(f"[认卡组] 卡组已落盘 {DECK_PATH}：{names}")
                else:
                    logger.info(f"[认卡组] 本次只认到 {len(names)} 张 < 已记住 {len(old)} 张，保留旧卡组。")
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[认卡组] 写卡组失败：{e}")
        logger.info(f"[认卡组] 自主认到 {len(saved)} 张：{saved}")
        return labels

    # ------------------------------------------------------------------ 扫收藏（认全卡）
    def _ensure_collection(self) -> bool:
        """切到「收藏」页（全卡网格）：从大厅点底部「卡牌」，再切「收藏」标签。"""
        for _ in range(5):
            f = self.adb.screencap()
            if f is None:
                return False
            texts = self._ocr_engine().read(f)
            blob = " ".join(t.text for t in texts)
            if "已收集" in blob or "按竞技场排列" in blob or "按名称" in blob:
                return True
            if "卡组" in blob or "收藏" in blob:      # 已在「卡牌」界面 -> 切「收藏」
                if self._tap_text(texts, "收藏"):
                    time.sleep(1.5)
                    continue
            try:                                      # 从大厅点底部「卡牌」
                self.adb.tap(int(0.28 * 1080), int(0.971 * 2400))
            except Exception:
                return False
            time.sleep(2.5)
        return False

    def scan_collection(self, pages: int = 1, per_card_wait: float = 1.1,
                        save_dir=None) -> dict:
        """扫「收藏」页：点开每张卡 -> OCR 卡名 -> 存**真实卡面**（认全卡训练集）。

        这是「认全卡」的采集循环：用真实屏幕卡面训练，才没有域差。
        """
        from .hand_classifier import SAMPLES_DIR

        from PIL import Image

        out = Path(save_dir or SAMPLES_DIR)
        out.mkdir(parents=True, exist_ok=True)
        saved: dict[str, int] = {}
        # 已认识的卡（样本够）不再重复采（"认识的就不需要再次学习"）。
        known: set[str] = set()
        for d in out.iterdir():
            if d.is_dir() and not d.name.startswith("_") and len(list(d.glob("*.png"))) >= 3:
                known.add(d.name)
        for _ in range(max(1, pages)):
            if not self._ensure_collection():
                break
            f = self.adb.screencap()
            if f is None:
                break
            h, w = f.shape[:2]
            from .card_grid_detect import locate_cards

            boxes = locate_cards(f)
            for idx, (bx0, by0, bx1, by1) in enumerate(boxes):
                X0, Y0, X1, Y1 = int(bx0 * w), int(by0 * h), int(bx1 * w), int(by1 * h)
                x, y = (X0 + X1) // 2, (Y0 + Y1) // 2
                name, post, texts = self._read_card_at(x, y)
                blob = " ".join(t.text for t in texts)
                # **只认真正的卡**：点开后必须出现「信息/使用/移除」面板（表情/装饰不会）。
                is_card = any(k in blob for k in ("信息", "使用", "移除"))
                if name and is_card and name not in known and post is not None:
                    crop = post[max(0, Y0):Y1, max(0, X0):X1]
                    if crop.size:
                        d = out / name
                        d.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(crop).save(
                            d / f"{int(time.time() * 1000)}_{idx}.png")
                        saved[name] = saved.get(name, 0) + 1
                        if len(list(d.glob("*.png"))) >= 3:
                            known.add(name)
                # 收起（点确定；兜底再点一次）
                try:
                    if not self._tap_text(texts, "确定"):
                        self.adb.tap(x, y)
                except Exception:
                    pass
                time.sleep(0.7)
            # 下一屏：向上滑动看更多
            try:
                self.adb.swipe(540, int(0.80 * h), 540, int(0.45 * h), 400)
            except Exception:
                pass
            time.sleep(1.5)
        logger.info(f"[认全卡] 扫到 {len(saved)} 张：{list(saved)[:12]}")
        return saved
