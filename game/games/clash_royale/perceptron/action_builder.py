"""动作构建器（对齐 KataCR ``perceptron/action_builder.py``）。

**识别我方（或人）的出牌动作**，用于离线强化学习的 `(state, action, reward)` 采集：

1. **手牌记忆**：跟踪 5 格（下一张 + 手牌 4），某格「消失/换牌」= 该卡被出；
2. **费用徽章**：出牌处会出现 ``elixir`` 费用徽章 → :class:`ElixirClassifier` 读费用；
3. **卡名 OCR**：徽章**上方**会显示卡名 → OCR + 编辑距离匹配到「刚消失的卡」；
4. **落点**：徽章**底边中心** → 网格格点（对齐参考的 down-bias 0.2 格）。

输出动作契约对齐 :mod:`..sar`：``{"select": 槽位+1, "pos": (gy,gx), "card", "offset"}``，
无出牌时 ``select=0``。
"""

from __future__ import annotations

from collections import deque

from loguru import logger

from ..geometry import norm_to_cell
from . import ocr as _ocr
from .elixir_classifier import ElixirClassifier

#: 徽章上方卡名文字框（相对徽章中心：宽 ±0.17，高从 -0.30 到 -0.02）
_TEXT_DX, _TEXT_Y0, _TEXT_Y1 = 0.17, -0.30, -0.02


class ActionBuilder:
    def __init__(self, deck: list[str] | None = None, elixir_clf: ElixirClassifier | None = None):
        self.deck = list(deck or [])
        self._elixir = elixir_clf
        self.cards_memory: list[str | None] = [None] * 5     # [next, h0..h3]
        self.deploy_cards: dict[str, int] = {}               # 卡名 -> 槽位(0..3)
        self.actions: deque[dict] = deque(maxlen=8)
        self._seen_badges: set = set()
        self.frame_count = 0

    # ------------------------------------------------------------------ 更新
    def update(self, state: dict, frame=None) -> None:
        self.frame_count += 1
        self._update_cards(state)
        self._find_action(state, frame)

    def _update_cards(self, state: dict) -> None:
        hand = list(state.get("hand") or [])
        nxt = state.get("next_card") or "unknown"
        detected = [nxt] + [hand[i] if i < len(hand) else "unknown" for i in range(4)]
        self.cards_memory[0] = detected[0] if detected[0] not in ("", None) else None
        for i in range(1, 5):
            nc, mc = detected[i], self.cards_memory[i]
            if nc in ("", None, "unknown"):
                if mc not in (None, "unknown"):
                    self.deploy_cards[mc] = i - 1
                    self.cards_memory[i] = "unknown"
                continue
            if nc == mc:
                # 拖出又拖回：撤销
                self.deploy_cards.pop(mc, None)
                continue
            if mc not in (None, "unknown"):
                self.deploy_cards[mc] = i - 1
            self.cards_memory[i] = nc

    def _cost_of(self, card: str) -> int | None:
        try:
            from ..card_registry import registry

            return int(registry.cost(card))
        except Exception:
            return None

    def _find_action(self, state: dict, frame) -> None:
        if frame is None:
            return
        units = state.get("units") or []
        for u in units:
            if u.get("card") != "elixir" or u.get("team") != "ally":
                continue
            tid = u.get("track_id")
            if tid in self._seen_badges:
                continue
            bbox = u.get("bbox")
            if not bbox:
                x, y = float(u.get("x", 0.5)), float(u.get("y", 0.5))
                bbox = (x - 0.03, y - 0.035, x + 0.03, y + 0.035)
            self._seen_badges.add(tid)
            if not self.deploy_cards:
                continue
            cost, conf = (self._elixir.cost(self._crop(frame, bbox))
                          if self._elixir is not None and self._elixir.ready else (None, 0.0))
            card = self._match_by_text(frame, bbox)
            if card is None and cost is not None:
                cands = [c for c in self.deploy_cards if self._cost_of(c) == cost]
                card = cands[0] if len(cands) == 1 else None
            if card is None or card not in self.deploy_cards:
                continue
            slot = self.deploy_cards.pop(card)
            x0, y0, x1, y1 = bbox
            gx, gy = norm_to_cell((x0 + x1) / 2, y1)          # 底边中心
            gy = max(0, int(round(gy - 0.2)))                  # 参考的 down-bias 0.2 格
            self.actions.append({"select": slot + 1, "pos": (int(gy), int(gx)),
                                 "card": card, "offset": 0, "conf": round(conf, 3)})
            logger.info(f"[动作] 我方出牌 {card} 槽{slot + 1} -> 格({gx},{gy})"
                        f"（费用徽章 conf={conf:.2f}）")

    def _crop(self, frame, bbox):
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = bbox
        x0, x1 = max(0, int(x0 * W)), min(W, int(x1 * W))
        y0, y1 = max(0, int(y0 * H)), min(H, int(y1 * H))
        return frame[y0:y1, x0:x1]

    def _match_by_text(self, frame, bbox) -> str | None:
        """OCR 徽章上方的卡名，匹配到 deploy_cards。"""
        if not self.deploy_cards:
            return None
        x0, y0, x1, y1 = bbox
        cx = (x0 + x1) / 2
        box = (cx - _TEXT_DX, y0 + _TEXT_Y0, cx + _TEXT_DX, y0 + _TEXT_Y1)
        crop = self._crop(frame, box)
        if crop.size == 0:
            return None
        for t in _ocr.read_texts(crop):
            name = _ocr.match_name(t.text, list(self.deploy_cards))
            if name:
                return name
        return None

    # ------------------------------------------------------------------ 取动作
    def get_action(self) -> dict:
        """取一个动作；无则返回 ``select=0``（对齐参考：每帧取一次）。"""
        if self.actions:
            return self.actions.popleft()
        return {"select": 0, "pos": (0, -1), "card": "", "offset": 0}

    def reset(self) -> None:
        self.cards_memory = [None] * 5
        self.deploy_cards = {}
        self.actions.clear()
        self._seen_badges.clear()
        self.frame_count = 0


__all__ = ["ActionBuilder"]
