"""奖励构建器（对齐 KataCR ``perceptron/reward_builder.py``）。

逐帧算标量奖励：

* **塔血（OCR 数字）**：对检测到的 ``tower-bar`` / ``king-tower-bar`` 框，按参考的
  子区域比例裁出**血条数字**，OCR 读整数；奖励 = ``±(旧-新)/满血``（满血=历史最大值）。
  OCR 读不到时回退到 ``state['towers']``（亮度条填充比 0~1）。
* **破塔**：血量从 >阈值 变 0 -> ``±1``；国王塔 -> ``±3``。
* **提前开国王塔**：国王塔血条首次出现且该侧公主塔都在 -> ``∓0.1``。
* **圣水溢出**：满圣水持续 ``ELIXIR_OVER_FRAME`` 帧 -> 每段 ``-0.05``。

> 与参考一致：`i`（0=敌方/上方, 1=我方/下方）、`j`（0=左, 1=右）由检测框位置决定。
"""

from __future__ import annotations

from . import ocr as _ocr

#: 参考的塔血数字子区域比例（相对血条框）
XYXY_TOWER_BAR_NUM = [(0.26, 0.1, 1.0, 0.9), (0.26, 0.0, 1.0, 0.8)]
XYXY_KING_TOWER_BAR_NUM = [(0.3, 0.4, 1.0, 1.0), (0.4, 0.0, 1.0, 0.5)]

TOWER_DESTROYED = 1.0
KING_DESTROYED = 3.0
KING_OPEN_PENALTY = 0.1
ELIXIR_OVER_PENALTY = 0.05
ELIXIR_OVER_FRAME = 10
DESTROY_THRESHOLD = 0.02
MAX_DELTA_HP = 1600


def _sub_xyxy(bbox, sub):
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    sx0, sy0, sx1, sy1 = sub
    return (x0 + sx0 * w, y0 + sy0 * h, x0 + sx1 * w, y0 + sy1 * h)


class RewardBuilder:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.full_hp = {"tower": [1, 1], "king": [1, 1]}   # 满血基线（0=敌/上, 1=我/下）
        self.hp_tower = [[-1, -1], [-1, -1]]               # [i][j]
        self.hp_king = [-1, -1]
        self._over = 0
        self._king_seen = [False, False]
        self.frame_count = 0
        self.total = 0.0

    # ------------------------------------------------------------------ 读血
    def _read_hp(self, frame, bbox, sub, kind: str):
        """OCR 读塔血数字；失败返回 None。"""
        if frame is None or not bbox:
            return None
        try:
            return _ocr.read_number(frame, _sub_xyxy(bbox, sub))
        except Exception:
            return None

    def _tower_hp(self, state, frame):
        """返回 (now_tower[2][2], now_king[2], seen_tower[2][2], seen_king[2])。

        优先 OCR 数字；无 OCR 结果时回退 ``state['towers']``（比例 -> 用 1 为满血基线）。
        """
        now_t = [[None, None], [None, None]]
        now_k = [None, None]
        seen_t = [[False, False], [False, False]]
        seen_k = [False, False]
        H = W = 1.0
        if frame is not None:
            H, W = frame.shape[:2]
        for u in (state.get("units") or []):
            card = u.get("card")
            if card not in ("tower-bar", "king-tower-bar"):
                continue
            x, y = float(u.get("x", 0.5)), float(u.get("y", 0.5))
            i = 0 if y < 0.5 else 1          # 0=敌方/上方, 1=我方/下方
            j = 0 if x < 0.5 else 1
            bbox = u.get("bbox")
            if card == "tower-bar":
                hp = self._read_hp(frame, bbox, XYXY_TOWER_BAR_NUM[i], "tower")
                if hp is not None:
                    now_t[i][j] = hp
                    seen_t[i][j] = True
            else:
                hp = self._read_hp(frame, bbox, XYXY_KING_TOWER_BAR_NUM[i], "king")
                if hp is not None:
                    now_k[i] = hp
                    seen_k[i] = True
        # 回退：亮度条比例（0~1）→ 用满血基线换算成相对值
        tw = state.get("towers") or {}
        keys = {("my_left"): (1, 0), "my_right": (1, 1), "en_left": (0, 0), "en_right": (0, 1)}
        for k, (i, j) in keys.items():
            if not seen_t[i][j] and isinstance(tw.get(k), (int, float)):
                now_t[i][j] = round(float(tw[k]) * 1000)   # 比例*1000 当“数字”，full 自学习
                seen_t[i][j] = True
        return now_t, now_k, seen_t, seen_k

    # ------------------------------------------------------------------ 更新
    def update(self, state: dict, frame=None) -> float:
        self.frame_count += 1
        now_t, now_k, seen_t, seen_k = self._tower_hp(state, frame)
        r = 0.0
        # 公主塔
        for i in range(2):
            sign = 1.0 if i == 0 else -1.0            # 敌方掉血 = 正奖励
            for j in range(2):
                if not seen_t[i][j]:
                    continue
                now = now_t[i][j]
                old = self.hp_tower[i][j]
                full = self.full_hp["tower"][i]
                if old not in (-1, 0) and now == 0:
                    r += sign * TOWER_DESTROYED
                if old == -1:
                    self.full_hp["tower"][i] = max(now, full)
                elif old != -1 and now != -1:
                    d = old - now
                    if abs(d) <= MAX_DELTA_HP:
                        r += sign * d / max(full, 1)
                self.hp_tower[i][j] = now
        # 国王塔
        for i in range(2):
            sign = 1.0 if i == 0 else -1.0
            if not seen_k[i]:
                continue
            now = now_k[i]
            old = self.hp_king[i]
            full = self.full_hp["king"][i]
            if old not in (-1, 0) and now == 0:
                r += sign * KING_DESTROYED
            if old == -1:
                self.full_hp["king"][i] = max(now, full)
                if not self._king_seen[i]:
                    self._king_seen[i] = True
                    if all(self.hp_tower[i][j] not in (-1, 0) for j in range(2)):
                        r += -sign * KING_OPEN_PENALTY
            elif old != -1 and now != -1:
                d = old - now
                if abs(d) <= MAX_DELTA_HP:
                    r += sign * d / max(full, 1)
            self.hp_king[i] = now
        # 圣水溢出
        try:
            if int(round(float(state.get("elixir") or 0))) >= 10:
                self._over += 1
                if self._over >= ELIXIR_OVER_FRAME:
                    r -= ELIXIR_OVER_PENALTY
                    self._over = 0
            else:
                self._over = 0
        except Exception:
            self._over = 0
        self.total += r
        return r


__all__ = ["RewardBuilder"]
