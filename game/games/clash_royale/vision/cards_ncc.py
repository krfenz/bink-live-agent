"""皇室战争视觉识别：手牌模板匹配（零额外依赖，纯 numpy，尺度无关）。

手牌槽位置固定，直接裁 ROI；把 ROI 和模板都缩放到同一小尺寸后做**归一化互相关**，
这样「卡组界面的大卡图」也能匹配「对局里的小手牌」。

卡面会随版本变化；模板放 ``assets/cards/<card>.png``，用你的实际卡组从游戏里裁。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from loguru import logger

from ..geometry import (
    HAND_HALF_PX,
    HAND_SLOTS,
    NEXT_CARD,
    NEXT_HALF_PX,
    REF_HEIGHT,
    REF_WIDTH,
)

CARDS_DIR = Path(__file__).resolve().parent / "assets" / "cards"
#: 卡组界面采到的模板（学习产出）；手牌匹配也一并读取，保证「学到即用」。
DECK_CARDS_DIR = Path(__file__).resolve().parent / "assets" / "cards_deck"

#: 手牌 4 槽（归一化中心）——来自 KataCR part3 几何（采集/识别共用，保证对齐）
DEFAULT_SLOTS = list(HAND_SLOTS)

#: 对局手牌卡面的半宽/半高（按 1080 宽标定；实际帧更小时按比例缩放）
HAND_HALF_W, HAND_HALF_H = HAND_HALF_PX
#: 「下一张」小卡的位置与半尺寸（1080×2400 实测，左下角）
NEXT_SLOT = NEXT_CARD
NEXT_HALF_W, NEXT_HALF_H = NEXT_HALF_PX
#: 下一张小卡更小、可能被屏幕裁切，阈值放宽一点
NEXT_THRESHOLD = 0.42
NEXT_MARGIN = 0.06

#: 比对用的统一尺寸（宽, 高）
MATCH_SIZE = (16, 22)


def _prep(img) -> np.ndarray:
    from PIL import Image

    # 只比**卡面插画**：去掉上下边框 / 等级条 / 费用徽章。
    # 卡牌边框会因「进化紫 / 普通金」而不同，整卡灰度匹配会把同一张卡认成别的。
    w, h = img.size
    img = img.crop((int(0.04 * w), int(0.08 * h), int(0.94 * w), int(0.64 * h)))
    gray = img.convert("L").resize(MATCH_SIZE, Image.BILINEAR)
    return np.asarray(gray, dtype=np.float32).ravel()


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6
    return float(np.dot(a, b) / denom)


class CardMatcher:
    def __init__(self, cards_dir: str | Path | None = None, threshold: float = 0.45,
                 slots: list[tuple[float, float]] | None = None, search: int = 6,
                 margin: float = 0.08, pool: list[str] | None = None):
        self.dir = Path(cards_dir or CARDS_DIR)
        self.threshold = threshold
        self.margin = margin
        self.slots = slots or DEFAULT_SLOTS
        self.search = search
        #: 允许的卡池（世界模型：手牌一定是卡组的子集）；None 表示不限。
        self.pool = set(pool) if pool else None
        self.templates: dict[str, np.ndarray] = {}
        self._load()

    def _load(self) -> None:
        from PIL import Image

        # ``cards_deck``（认到的当前卡组/学到的最新卡面）**优先**于通用库 ``cards``：
        # 同一张卡两者都有时，用当前实机卡面更准（卡面会随版本/进化变化）。
        dirs = [DECK_CARDS_DIR, self.dir] if DECK_CARDS_DIR != self.dir else [self.dir]
        for d in dirs:
            if not d.exists():
                continue
            for p in sorted(d.glob("*.png")):
                if p.stem in self.templates:      # 先加载的目录优先，不被覆盖
                    continue
                if self.pool is not None and p.stem not in self.pool:
                    continue                      # 不在卡组池里的模板不参与匹配
                try:
                    self.templates[p.stem] = _prep(Image.open(p))
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"[视觉] 读取模板失败 {p.name}: {e}")
        if not self.templates:
            logger.warning(f"[视觉] 卡牌模板目录不存在或为空：{self.dir}")
        else:
            logger.info(f"[视觉] 已加载 {len(self.templates)} 个卡牌模板"
                        + (f"（卡组池 {len(self.pool)}）" if self.pool else ""))

    def _match_one(self, frame, cx: int, cy: int,
                   half_w: int = HAND_HALF_W, half_h: int = HAND_HALF_H) -> tuple[str, float, float]:
        """返回 (最佳卡名, 最佳分, 次佳分)。"""
        from PIL import Image

        # 帧可能不是 1080×2400（推流缩放/小图），ROI 像素按比例缩放，保证卡面尺度一致。
        scale_x = frame.shape[1] / REF_WIDTH
        scale_y = frame.shape[0] / REF_HEIGHT
        hw = max(2, int(round(half_w * scale_x)))
        hh = max(2, int(round(half_h * scale_y)))
        scores: dict[str, float] = {}
        for dy in range(-self.search, self.search + 1, self.search or 1):
            for dx in range(-self.search, self.search + 1, self.search or 1):
                box = (cx + dx - hw, cy + dy - hh, cx + dx + hw, cy + dy + hh)
                if box[0] < 0 or box[1] < 0 or box[2] > frame.shape[1] or box[3] > frame.shape[0]:
                    continue
                roi = _prep(Image.fromarray(frame[box[1]:box[3], box[0]:box[2]]))
                for name, tmpl in self.templates.items():
                    score = _ncc(roi, tmpl)
                    if score > scores.get(name, -1.0):
                        scores[name] = score
        if not scores:
            return "unknown", -1.0, -1.0
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.0
        return best[0], best[1], second

    def read_hand(self, frame: np.ndarray) -> list[str]:
        """返回 4 张手牌的卡名；识别不出为 ``unknown``。

        判定：最佳分 >= threshold **且** 比次佳高出一个 margin（避免张冠李戴）。
        """
        if frame is None or not self.templates:
            return []
        h, w = frame.shape[:2]
        result = []
        for nx, ny in self.slots:
            name, score, second = self._match_one(frame, int(nx * w), int(ny * h))
            ok = score >= self.threshold and (score - second) >= self.margin
            result.append(name if ok else "unknown")
            logger.debug(f"[视觉] 手牌槽 ({nx},{ny}) -> {name} ({score:.3f} vs {second:.3f})")
        return result

    def read_next(self, frame: np.ndarray) -> str:
        """识别左下角「下一张」小卡；认不出返回 ``unknown``。"""
        if frame is None or not self.templates:
            return "unknown"
        h, w = frame.shape[:2]
        name, score, second = self._match_one(
            frame, int(NEXT_SLOT[0] * w), int(NEXT_SLOT[1] * h),
            half_w=NEXT_HALF_W, half_h=NEXT_HALF_H)
        ok = score >= NEXT_THRESHOLD and (score - second) >= NEXT_MARGIN
        logger.debug(f"[视觉] 下一张 -> {name} ({score:.3f} vs {second:.3f})")
        return name if ok else "unknown"
