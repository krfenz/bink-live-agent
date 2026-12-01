"""对战奖励（对齐 KataCR 的 ``RewardBuilder``）。

由相邻两帧 StateV2 算标量奖励，用于离线训练 / 自对弈反馈 / 日志。对齐参考的算法：

* **塔血归一化**：每座塔记录满血基线 ``full_hp``，伤害奖励 = ``±(旧血-新血)/满血``
  （打敌方塔为正，自己掉血为负）；
* **破塔**：血从 >阈值 变 0 -> ``±1``；国王塔被破 -> ``±3``；
* **开国王塔**：国王塔血条首次出现、且该侧公主塔都还在 -> ``±0.1``（自己亏/对手亏）；
* **圣水溢出**：满圣水持续 ``ELIXIR_OVER_FRAMES`` 帧 -> 每段 ``-0.05``。

bink 的 ``towers`` 是 0~1 填充比（读不到就不产出该 key = 未知，跳过），
国王塔在感知层暂不产出，故相关项**有则计、无则跳过**，不影响现有行为。
"""

from __future__ import annotations

#: 破塔奖励
TOWER_DESTROYED = 1.0
KING_DESTROYED = 3.0
#: 国王塔提前暴露（血条首次可见且公主塔全在）惩罚
KING_OPEN_PENALTY = 0.1
#: 圣水满时的惩罚（每段）
ELIXIR_OVER_PENALTY = 0.05
#: 满圣水持续多少帧才扣一次（对齐参考的 10 帧 ≈ 1s @10fps）
ELIXIR_OVER_FRAMES = 10
#: 归一化血量 <= 此值视为「已破」（血条见底）
DESTROY_THRESHOLD = 0.02

#: 我方 / 敌方塔 key（国王塔可选，感知层有则计）
_MY_TOWERS = ("my_left", "my_right")
_EN_TOWERS = ("en_left", "en_right")
_MY_KING = "my_king"
_EN_KING = "en_king"


class RewardBuilder:
    def __init__(self):
        self.prev: dict | None = None
        self.total = 0.0
        self.full_hp: dict[str, float] = {}
        self._over_frames = 0
        self._king_seen = {"my": False, "en": False}

    # ------------------------------------------------------------------ 内部
    def _damage(self, r: float, prev: dict, now: dict, keys, sign: float) -> float:
        """同一组塔的伤害/破塔奖励；``sign``：敌方 +1，我方 -1。"""
        for k in keys:
            old, new = prev.get(k), now.get(k)
            if old is None or new is None:
                continue
            if old == 0 and new == 0:
                continue
            full = self.full_hp.get(k) or 1.0
            if new > full:                       # 首次读到（或血条上限更高）-> 更新满血基线
                self.full_hp[k] = full = new
            if old > new:                        # 掉血
                r += sign * (old - new) / full
            if old > DESTROY_THRESHOLD and new <= DESTROY_THRESHOLD:  # 破塔
                r += sign * TOWER_DESTROYED
        return r

    def _king(self, r: float, prev: dict, now: dict, key: str, side: str, sign: float) -> float:
        old, new = prev.get(key), now.get(key)
        if old is None or new is None:
            return r
        full = self.full_hp.get(key) or 1.0
        if not self._king_seen[side]:            # 国王塔血条首次出现
            self._king_seen[side] = True
            self.full_hp[key] = max(new, full)
            # 该侧公主塔都还在时国王塔暴露 -> 提前开国王塔，惩罚（自己亏 / 对手亏）。
            princess = _MY_TOWERS if side == "my" else _EN_TOWERS
            if all(now.get(k, 1.0) > DESTROY_THRESHOLD for k in princess):
                r += -sign * KING_OPEN_PENALTY
        elif old > new:
            r += sign * (old - new) / full
        if old > DESTROY_THRESHOLD and new <= DESTROY_THRESHOLD:
            r += sign * KING_DESTROYED
        return r

    # ------------------------------------------------------------------ 更新
    def update(self, state: dict) -> float:
        """输入 StateV2（raw dict），返回本帧奖励。"""
        towers = state.get("towers") if isinstance(state, dict) else None
        if not isinstance(towers, dict):
            towers = {}
        r = 0.0
        prev = self.prev
        if prev is not None:
            r = self._damage(r, prev, towers, _EN_TOWERS, +1.0)
            r = self._damage(r, prev, towers, _MY_TOWERS, -1.0)
            r = self._king(r, prev, towers, _EN_KING, "en", +1.0)
            r = self._king(r, prev, towers, _MY_KING, "my", -1.0)
        # 圣水溢出：满圣水持续 ELIXIR_OVER_FRAMES 帧才扣一次。
        try:
            if int(round(float(state.get("elixir") or 0))) >= 10:
                self._over_frames += 1
                if self._over_frames >= ELIXIR_OVER_FRAMES:
                    r -= ELIXIR_OVER_PENALTY
                    self._over_frames = 0
            else:
                self._over_frames = 0
        except Exception:
            self._over_frames = 0
        self.prev = towers
        self.total += r
        return r

    def reset(self) -> None:
        self.prev = None
        self.total = 0.0
        self.full_hp = {}
        self._over_frames = 0
        self._king_seen = {"my": False, "en": False}
