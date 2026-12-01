"""手牌 / 下一张检测。

手牌用**模板 NCC**（:class:`vision.cards_ncc.CardMatcher`）匹配 —— 模板由
:class:`vision.deck_labeler.DeckLabeler` 通过 **OCR 卡名**自主学会（不依赖旧的直方图/哈希识别）。

* :class:`HandDetector` —— 本地模板 NCC（默认，KataCR 里分类器的等价替代）；
* :class:`CrbotHandDetector` —— crbot 感知哈希（保留为可选后端）。
"""

from __future__ import annotations

from ...geometry import (
    CRBOT_SCREENSHOT,
    HAND_HALF_PX,
    HAND_SLOTS,
    REF_HEIGHT,
    REF_WIDTH,
)
from ..types import Observation
from .base import BaseDetector

_HALF_W = HAND_HALF_PX[0] / REF_WIDTH
_HALF_H = HAND_HALF_PX[1] / REF_HEIGHT


def _slot_bbox(i: int) -> tuple[float, float, float, float]:
    nx, ny = HAND_SLOTS[i]
    return (round(nx - _HALF_W, 3), round(ny - _HALF_H, 3),
            round(nx + _HALF_W, 3), round(ny + _HALF_H, 3))


class HandDetector(BaseDetector):
    """手牌识别：**训练分类器优先**（真实手牌样本训练），模板 NCC 兜底。"""

    name = "hand_ncc"

    def __init__(self, matcher=None, pool: list[str] | None = None, classifier=None):
        self._m = matcher
        self._c = classifier
        self.pool = list(pool) if pool else None

    def _matcher(self):
        if self._m is None:
            from ...vision.cards_ncc import CardMatcher

            self._m = CardMatcher(pool=self.pool)
        return self._m

    def _classifier(self):
        if self._c is None:
            import json
            from pathlib import Path

            from ...vision.hand_cnn import BATTLE_LABELS, BATTLE_ONNX
            from ...vision.hand_classifier import HandClassifier

            # 对战专用模型只认它训练过的那副牌；**当前卡组超出它的类别**时（例如换了卡组），
            # 用它会把所有牌认成训练牌——改用通用模型（类别多），避免整手牌全错。
            use_battle = Path(BATTLE_ONNX).exists() and Path(BATTLE_LABELS).exists()
            if use_battle and self.pool:
                try:
                    labels = set(json.loads(Path(BATTLE_LABELS).read_text(encoding="utf-8")))
                    if not set(self.pool) <= labels:
                        use_battle = False
                except Exception:
                    pass
            if use_battle:
                from ...vision.card_recognizer import CardRecognizer

                self._c = CardRecognizer(
                    HandClassifier(onnx_path=BATTLE_ONNX, labels_path=BATTLE_LABELS))
            else:
                # 与「整帧识别」共用同一分类器实例（参考的 ResNet 角色，本机用真实卡面训练）。
                from ...vision.card_recognizer import shared_recognizer

                self._c = shared_recognizer()
        return self._c

    def load(self) -> None:
        self._matcher()
        self._classifier()

    def _crop(self, frame, i):
        from ...geometry import hand_card_boxes

        x0, y0, x1, y1 = hand_card_boxes(frame)[i + 1]   # [0] 是 next
        return frame[y0:y1, x0:x1]

    def detect(self, frame) -> list[Observation]:
        names = self._matcher().read_hand(frame)
        clf = self._classifier()
        out: list[Observation] = []
        for i in range(len(HAND_SLOTS)):
            name = names[i] if i < len(names) else "unknown"
            # 分类器优先（真实样本训练）——**在卡组池内**取最可能的牌，
            # 这样绝不会认出「卡组里没有的牌」，决策也就不会去下不存在的牌。
            if clf.ready:
                try:
                    fn = getattr(clf, "classify_in", None)
                    cname, conf = (fn(self._crop(frame, i), self.pool) if fn
                                   else clf.classify(self._crop(frame, i)))
                    if cname and conf >= 0.4:
                        name = cname
                except Exception:
                    pass
            out.append(Observation(kind="hand_card", value=name, conf=1.0,
                                   bbox=_slot_bbox(i), slot=i, team="ally",
                                   source=self.name))
        nxt = self._matcher().read_next(frame)
        if nxt not in ("", "unknown"):
            out.append(Observation(kind="next_card", value=nxt, conf=0.8,
                                   team="ally", source=self.name))
        return out


class CrbotHandDetector(BaseDetector):
    """crbot 感知哈希后端（139 卡图，可选）。"""

    name = "hand_crbot"

    def __init__(self):
        self._det = None
        self._failed = False

    def load(self) -> None:
        if self._det is not None or self._failed:
            return
        from ...vision.crbot.detectors.card_detector import CardDetector
        from ...vision.crbot.namespaces.cards import Card, Cards

        all_cards = [v for v in vars(Cards).values() if isinstance(v, Card)]
        self._det = CardDetector(all_cards)

    def detect(self, frame) -> list[Observation]:
        if self._failed:
            return []
        if self._det is None:
            try:
                self.load()
            except Exception:
                self._failed = True
                return []
        from PIL import Image

        img = Image.fromarray(frame).resize(CRBOT_SCREENSHOT, Image.BILINEAR)
        try:
            cards, ready = self._det.run(img)
        except Exception:
            return []
        out: list[Observation] = []
        for i, c in enumerate(cards[1:5]):
            out.append(Observation(kind="hand_card", value=c.name, conf=1.0,
                                   bbox=_slot_bbox(i), slot=i, team="ally",
                                   source=self.name))
        if cards:
            out.append(Observation(kind="next_card", value=cards[0].name, conf=0.8,
                                   team="ally", source=self.name))
        for i in ready:
            out.append(Observation(kind="ready", value=int(i), source=self.name))
        return out

    def release(self) -> None:
        self._det = None


__all__ = ["HandDetector", "CrbotHandDetector"]
