"""统一卡牌识别：**定位 + 分类**（把参考的「检测+分类」与本机方法接成一条链）。

参考（KataCR）用「YOLO 检测 + ResNet 分类」；本机没有其数据集/权重，于是：

* **定位**：`card_grid_detect.locate_cards`（OCR 读「N级/满级」→ 卡框；滚动安全，不写死网格）；
* **分类**：`hand_classifier.HandClassifier`（**真实卡面**训练的模型，承担参考里 ResNet 的角色）；
* **采集**：`deck_labeler`（点开卡 → OCR 读名 → 存真实带名卡面到 ``card_samples``）→ 训练。

一条闭环::

    OCR读名打标(deck_labeler) → card_samples → train() → 分类器
        → locate_cards + 分类器 → 手牌 / 收藏 / 任意卡 识别

这样「参考的识别方法（定位+分类）」与「本机的采集/定位方法」就连起来了，且**同一分类器处处复用**。
"""

from __future__ import annotations

from .card_grid_detect import locate_cards
from .hand_classifier import HandClassifier


class CardRecognizer:
    def __init__(self, classifier=None):
        self.clf = classifier or HandClassifier()

    @property
    def ready(self) -> bool:
        return self.clf.ready

    def classify(self, crop) -> tuple[str, float]:
        """单张卡面 -> (卡名, 置信度)。"""
        return self.clf.predict(crop)

    def classify_in(self, crop, pool) -> tuple[str, float]:
        """单张卡面 -> **候选池内**最可能的卡（手牌⊆卡组约束）。"""
        fn = getattr(self.clf, "predict_in", None)
        return fn(crop, pool) if fn else self.clf.predict(crop)

    def recognize_frame(self, frame) -> list[tuple[str, float, tuple]]:
        """整帧识别：定位所有卡 -> 逐张分类。返回 ``[(卡名, 置信度, 归一化框)]``。"""
        if frame is None or not self.ready:
            return []
        h, w = frame.shape[:2]
        out = []
        for (x0, y0, x1, y1) in locate_cards(frame):
            crop = frame[max(0, int(y0 * h)):int(y1 * h), max(0, int(x0 * w)):int(x1 * w)]
            if not crop.size:
                continue
            name, conf = self.clf.predict(crop)
            out.append((name, conf, (x0, y0, x1, y1)))
        return out


#: 进程内共享实例（分类器模型只加载一份，省内存）。
_shared: "CardRecognizer | None" = None


def shared_recognizer() -> "CardRecognizer":
    global _shared
    if _shared is None:
        _shared = CardRecognizer()
    return _shared


def reset_shared() -> None:
    """丢弃共享实例：重训分类器后调用，下次识别即重新加载新模型。"""
    global _shared
    _shared = None
