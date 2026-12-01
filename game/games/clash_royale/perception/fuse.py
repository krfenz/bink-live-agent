"""感知融合：IoU 跟踪 + **track_id 时序证据记忆**，产出 StateV2。

借鉴 KataCR ``StateBuilder`` 的做法：同一 ``track_id`` 的阵营/类别做**多数投票**，抵消
单帧分类器抖动（crbot 的 side 分类器尤其容易闪）；单位框跨帧稳定后才写回。

输出是 :mod:`..state_schema` 定义的 StateV2（``units`` 合并列表 + ``team``）。
"""

from __future__ import annotations

import time
from collections import Counter

from loguru import logger

from ..geometry import GRID, norm_to_cell
from .types import Observation


def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / ua if ua > 0 else 0.0


class Tracker:
    """按 IoU 分配 ``track_id``，并对同一 id 的阵营/类别做多数投票（去抖）。"""

    def __init__(self, iou_threshold: float = 0.3, max_age: float = 1.0,
                 vote_min: int = 2):
        self.iou_threshold = float(iou_threshold)
        self.max_age = float(max_age)
        self.vote_min = max(1, int(vote_min))
        self._tracks: dict[int, dict] = {}
        self._next = 1

    def _expire(self, now: float) -> None:
        self._tracks = {tid: t for tid, t in self._tracks.items()
                        if now - t["last_seen"] <= self.max_age}

    def update(self, observations: list[Observation],
               now: float | None = None) -> list[Observation]:
        now = now or time.time()
        self._expire(now)
        units = [o for o in observations if o.kind == "unit" and o.bbox is not None]
        used: set[int] = set()
        for obs in units:
            best_id, best_iou = None, self.iou_threshold
            for tid, t in self._tracks.items():
                if tid in used:
                    continue
                i = _iou(obs.bbox, t["bbox"])
                if i >= best_iou:
                    best_id, best_iou = tid, i
            if best_id is None:
                best_id = self._next
                self._next += 1
                self._tracks[best_id] = {"bbox": obs.bbox, "last_seen": now,
                                         "team": Counter(), "cls": Counter(), "hits": 0}
            t = self._tracks[best_id]
            used.add(best_id)
            t["bbox"] = obs.bbox
            t["last_seen"] = now
            t["hits"] += 1
            if obs.team:
                t["team"][obs.team] += 1
            if obs.value:
                t["cls"][obs.value] += 1
            # 证据足够后，用多数投票覆盖单帧结果（去抖）。
            if t["hits"] >= self.vote_min:
                if t["team"]:
                    obs.team = t["team"].most_common(1)[0][0]
                if t["cls"]:
                    obs.value = t["cls"].most_common(1)[0][0]
            obs.track_id = best_id
        return observations


class Fusion:
    """跑检测器 + 跟踪，把观测汇成 StateV2。

    **按需启动**：轻量检测器（界面/圣水）总是跑；重量检测器（ONNX 单位/塔血、手牌）
    只在「检测到对局」时才跑 —— 空闲不加载 ONNX/模板模型，省内存与 CPU。
    """

    #: 重量检测器（会加载 ONNX / 模板模型）。
    HEAVY = {"crbot_units", "yolo_units", "crbot_towers", "hand_ncc", "hand_crbot"}

    def __init__(self, detectors: list | None = None, tracker: Tracker | None = None):
        dets = list(detectors or [])
        self.cheap = [d for d in dets if getattr(d, "name", "") not in self.HEAVY]
        self.heavy = [d for d in dets if getattr(d, "name", "") in self.HEAVY]
        self.detectors = dets
        self.tracker = tracker or Tracker()
        self.last_observations: list[Observation] = []

    def warmup(self) -> None:
        """只预热**轻量**检测器；重量模型（ONNX/模板）留到真正对局再懒加载（省内存）。"""
        for d in self.cheap:
            try:
                if hasattr(d, "load"):
                    d.load()
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[感知] 检测器 {getattr(d, 'name', '?')} 预热失败：{e}")

    def run(self, frame) -> dict:
        observations: list[Observation] = []
        # 1) 轻量检测：界面 + 圣水（便宜，随时跑）。
        for det in self.cheap:
            observations.extend(self._detect(det, frame))
        # 2) 只有「在对局中」才跑重量检测（ONNX/手牌），空闲不加载模型。
        #    触发条件放宽：**画面判为 in_game** 或读到圣水 —— 免得圣水一失手，塔/单位/手牌全都不跑。
        screen = next((o.value for o in observations if o.kind == "screen"), None)
        in_match = screen == "in_game" or any(o.kind == "elixir" for o in observations)
        if in_match:
            for det in self.heavy:
                observations.extend(self._detect(det, frame))
        observations = self.tracker.update(observations)
        self._read_bars(frame, observations)
        self.last_observations = observations
        return self.build_state(observations)

    @staticmethod
    def _read_bars(frame, observations) -> None:
        """给单位观测补血量比 + **按检测到的血条框**裁 bar1/bar2（对齐参考 `StateBuilder.BarItem`）。

        参考用检测器给出的 ``bar``/``tower_bar``/``king_tower_bar`` 框裁血条图像；
        这里优先用这些框（`bar_from_box`），没有才退回「单位框上方启发式带」。
        """
        try:
            from .bars import (bar_from_box, pick_bar, pick_bar2,
                               read_unit_bar_images, read_unit_hp)
        except Exception:  # noqa: BLE001
            return
        bars = [o for o in observations if o.kind == "bar" and o.bbox is not None]
        for o in observations:
            if o.kind != "unit" or o.bbox is None:
                continue
            try:
                hp = read_unit_hp(frame, o.bbox, o.team)
            except Exception:  # noqa: BLE001
                hp = None
            if hp is not None:
                o.meta["hp"] = hp
            b1 = b2 = None
            # 1) 优先：检测到的血条框 -> 24×8 灰度（参考做法）
            bb = pick_bar(bars, o.bbox, o.value)
            if bb is not None:
                b1 = bar_from_box(frame, bb.bbox)
            if o.value in ("skeleton_king", "dagger_duchess_tower"):
                bb2 = pick_bar2(bars, o.bbox)
                if bb2 is not None:
                    b2 = bar_from_box(frame, bb2.bbox)
            # 2) 兜底：单位框上方启发式带
            if b1 is None:
                try:
                    b1, b2b = read_unit_bar_images(frame, o.bbox, o.team)
                    if b2 is None:
                        b2 = b2b
                except Exception:  # noqa: BLE001
                    pass
            if b1 is not None:
                o.meta["bar1"] = b1
            if b2 is not None:
                o.meta["bar2"] = b2

    def _detect(self, det, frame) -> list[Observation]:
        try:
            out = det.detect(frame) or []
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[感知] 检测器 {getattr(det, 'name', '?')} 失败：{e}")
            return []
        for o in out:
            if not o.source:
                o.source = getattr(det, "name", "")
        return out

    def release_heavy(self) -> None:
        """空闲时释放重量模型（ONNX/模板），下次对局再懒加载。"""
        for d in self.heavy:
            try:
                if hasattr(d, "release"):
                    d.release()
            except Exception:
                pass

    # ------------------------------------------------------------------ 汇总
    @staticmethod
    def build_state(observations: list[Observation]) -> dict:
        st: dict = {"schema_version": 2, "grid": {"w": GRID[0], "h": GRID[1]}}
        hand: list[str | None] = [None] * 4
        ready: list[int] = []
        towers: dict[str, float] = {}
        units: list[dict] = []
        for o in observations:
            k = o.kind
            if k == "screen":
                st["screen"] = o.value
            elif k == "elixir":
                st["elixir"] = o.value
            elif k == "hand_card":
                if 0 <= o.slot < 4:
                    hand[o.slot] = o.value
            elif k == "next_card":
                st["next_card"] = o.value
            elif k == "ready":
                ready.append(o.value)
            elif k == "tower":
                towers[o.meta.get("key", "?")] = o.value
            elif k == "unit":
                x = o.meta.get("x")
                y = o.meta.get("y")
                if (x is None or y is None) and o.bbox is not None:
                    x = (o.bbox[0] + o.bbox[2]) / 2.0
                    y = (o.bbox[1] + o.bbox[3]) / 2.0
                if x is None or y is None:
                    continue
                gx, gy = o.grid if o.grid is not None else norm_to_cell(x, y)
                units.append({
                    "track_id": o.track_id, "card": o.value, "team": o.team,
                    "conf": o.conf, "gx": int(gx), "gy": int(gy),
                    "x": round(float(x), 3), "y": round(float(y), 3),
                    "bbox": tuple(round(float(v), 4) for v in o.bbox) if o.bbox else None,
                    "hp": o.meta.get("hp"), "shield": o.meta.get("shield"),
                    "bar1": o.meta.get("bar1"), "bar2": o.meta.get("bar2"),
                })
        st["hand"] = [c if c else "unknown" for c in hand]
        st["ready"] = ready
        st["towers"] = towers
        st["units"] = units
        return st

    def close(self) -> None:
        for d in self.detectors:
            try:
                d.close()
            except Exception:
                pass


__all__ = ["Tracker", "Fusion", "_iou"]
