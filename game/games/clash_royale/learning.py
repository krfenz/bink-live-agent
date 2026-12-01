"""对战结束后的**学习巩固**：用新样本重训「手牌分类器」。

流程（对标参考「离线训练」的思路，只是放到每局结束后增量做）：

* 对局中：感知采手牌样本；
* 对局结束：样本够就重训 -> 覆盖模型 -> 下一局识别即用**更新后的模型**。

> 对战**策略**不走这里：参考架构下策略由 ``offline.train``（DT/StARformer）离线训练成
> ``memory/train/policy_torch.pt``，对战统一走它。

训练在后台线程跑（不卡对局/界面）；带节流，样本没明显增长就不重训。
"""

from __future__ import annotations

import threading

from loguru import logger

from .vision.hand_classifier import SAMPLES_DIR
from .vision.hand_cnn import train as train_hand

_lock = threading.Lock()
_state = {"running": False, "hand_at": 0}


def _count_hand() -> int:
    try:
        d = SAMPLES_DIR
        if not d.exists():
            return 0
        return sum(len(list(s.glob("*.png"))) for s in d.iterdir()
                   if s.is_dir() and not s.name.startswith("_"))
    except Exception:
        return 0


def consolidate(min_hand: int = 40, growth: int = 20, force: bool = False) -> dict:
    """对局结束后巩固：手牌分类器样本够（且较上次有增长）就重训。

    对战策略不在此重训（参考架构：``offline.train`` 离线训练 ``policy_torch.pt``）。
    """
    out: dict = {}
    n_hand = _count_hand()
    if n_hand >= min_hand and (force or n_hand - _state["hand_at"] >= growth):
        try:
            r = train_hand(epochs=30, min_per_class=1)
            if r.get("ok"):
                _state["hand_at"] = n_hand
                # 重训后热重载分类器（下次识别即用新 ONNX）。
                try:
                    from .vision.card_recognizer import reset_shared

                    reset_shared()
                except Exception:
                    pass
            out["hand"] = r
        except Exception as e:  # noqa: BLE001
            out["hand_err"] = str(e)
    if out:
        logger.info(f"[巩固] {out}")
    return out


def consolidate_async(on_done=None, **kwargs) -> bool:
    """后台巩固（同一时刻只跑一个）。``on_done(result)`` 在训练完成后回调（用于热重载策略）。"""
    with _lock:
        if _state["running"]:
            return False
        _state["running"] = True

    def work():
        try:
            r = consolidate(**kwargs)
            if on_done is not None:
                try:
                    on_done(r)
                except Exception:  # noqa: BLE001
                    pass
        finally:
            _state["running"] = False

    threading.Thread(target=work, daemon=True, name="Consolidate").start()
    return True


class SelfStudy:
    """空闲**自主学习**：让 bink 自己采集卡面 -> 训练分类器 -> 用（无需人工）。

    只在「大厅/空闲」且**节流**触发；在后台线程跑，不阻塞主循环。
    """

    def __init__(self, deck_labeler, model=None, interval: float = 180.0, pages: int = 1):
        self.deck_labeler = deck_labeler
        self.model = model
        self.interval = max(30.0, float(interval))
        self.pages = max(1, int(pages))
        self.enabled = True
        self._last = 0.0
        self.runs = 0

    def step(self, screen: str = "", frame=None) -> bool:
        """空闲时调用；到点就后台跑一轮「采集+训练」。返回是否已触发。"""
        if not self.enabled or self.deck_labeler is None:
            return False
        if screen not in ("lobby", ""):
            return False
        import time as _t

        now = _t.time()
        if now - self._last < self.interval:
            return False
        self._last = now
        self.runs += 1
        threading.Thread(target=self._work, daemon=True, name="SelfStudy").start()
        return True

    def _work(self) -> None:
        try:
            r = self.deck_labeler.scan_collection(pages=self.pages)
            logger.info(f"[自学] 第 {self.runs} 轮采集卡面 {sum(r.values())} 张：{list(r)[:8]}")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[自学] 采集失败：{e}")
        # 样本够了就训练分类器（并热重载策略）。
        consolidate_async()

    def summary(self) -> dict:
        return {"runs": self.runs, "enabled": self.enabled}

