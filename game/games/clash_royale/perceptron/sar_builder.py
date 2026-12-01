"""SAR 构建器（对齐 KataCR ``perceptron/sar_builder.py``）。

把「状态/动作/奖励」串成一条流水线：每帧 ``update(state, frame)``，再 ``get_sar()``
取 ``(s, a, r)``。供「看人打」逐帧采集与在线自对弈使用。

* ``s`` = :func:`..sar.build_feature`（arena+mask+cards+elixir+towers）
* ``a`` = :class:`ActionBuilder`（我方/人的出牌；无则 select=0）
* ``r`` = :class:`RewardBuilder`（OCR 塔血奖励）
"""

from __future__ import annotations

from ..sar import build_feature
from .action_builder import ActionBuilder
from .elixir_classifier import ElixirClassifier
from .reward_builder import RewardBuilder


class SARBuilder:
    def __init__(self, deck: list[str] | None = None):
        self.elixir = ElixirClassifier()
        self.action = ActionBuilder(deck, elixir_clf=self.elixir)
        self.reward = RewardBuilder()
        self._s = None
        self._r = 0.0

    def update(self, state: dict, frame=None) -> float:
        """更新动作/奖励，缓存状态。返回本帧奖励。"""
        self.action.update(state, frame)
        self._r = float(self.reward.update(state, frame))
        self._s = build_feature(state)
        return self._r

    def get_sar(self) -> tuple[dict, dict, float]:
        return self._s, self.action.get_action(), self._r

    def reset(self) -> None:
        self.action.reset()
        self.reward.reset()
        self._s = None
        self._r = 0.0


__all__ = ["SARBuilder"]
