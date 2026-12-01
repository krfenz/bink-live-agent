"""基本操作的「肌肉记忆」：**运行时自学习**，学到的写进 bink 记忆。

设计（对应「先识图学，学会后直接默认位置」）：

* 运行中需要点某个按钮时，若还没学会 -> 用识图（模板 NCC）找它；
* 每找到一次就累积一个样本，够 ``min_samples`` 个 -> 取中位数固化进
  ``calibration.json``，并把这条「技能」写进 **bink 的 MemoryStore**；
* 学会之后 ``resolve`` 直接返回固定坐标，**不再识图**。

这样 bink 一边跑一边自己学基本操作，不需要人工介入；学到的技能是 bink 长期记忆的一部分。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from loguru import logger

#: 每个技能要学会所需的样本数（要够多才固化，免得被噪声带偏）
DEFAULT_MIN_SAMPLES = 8
#: 样本最大离散度：超过就不固化（说明识图不稳定）。
MAX_SPREAD = 0.06


class SkillMemory:
    def __init__(self, calibration, memory=None, min_samples: int = DEFAULT_MIN_SAMPLES):
        self.cal = calibration
        self.memory = memory  # bink MemoryStore（可为 None）
        self.min_samples = min_samples
        self._samples: dict[str, list[list[float]]] = {}

    # ------------------------------------------------------------------ 查询
    def is_learned(self, skill: str) -> bool:
        return int(self.cal.learned.get(skill, 0)) >= self.min_samples

    def progress(self, skill: str) -> tuple[int, int]:
        return len(self._samples.get(skill, [])), self.min_samples

    # ------------------------------------------------------------------ 解析
    def resolve(self, skill: str, frame=None) -> tuple[int, int]:
        """返回按钮像素坐标。没学会且给了 frame -> 顺便识图学习。"""
        if not self.is_learned(skill) and frame is not None:
            self._observe(skill, frame)
        return self.cal.px(self.cal.buttons[skill])

    def _observe(self, skill: str, frame) -> None:
        from .vision.buttons import locate

        pos, score = locate(frame, skill)
        if pos is None:
            return
        self._samples.setdefault(skill, []).append(pos)
        n = len(self._samples[skill])
        logger.info(f"[肌肉记忆] 学「{skill}」第 {n}/{self.min_samples} 次：({pos[0]:.3f}, {pos[1]:.3f}) 分 {score}")
        if n >= self.min_samples:
            arr = np.array(self._samples[skill])
            med_arr = np.median(arr, axis=0)
            spread = float(np.max(np.abs(arr - med_arr)))
            if spread > MAX_SPREAD:
                # 样本太散 = 识图不稳 -> **不固化**（宁可继续识图，也别写错坐标）。
                logger.info(f"[肌肉记忆] 「{skill}」样本离散度 {spread:.3f} > {MAX_SPREAD}，暂不固化。")
                self._samples[skill] = self._samples[skill][-self.min_samples:]
                return
            med = [round(float(med_arr[0]), 4), round(float(med_arr[1]), 4)]
            self.cal.buttons[skill] = med
            self.cal.learned[skill] = n
            self.cal.save()
            logger.info(f"[肌肉记忆] 学会「{skill}」= {med}（已固化，之后不再识图）")
            self._remember(skill, med)

    # ------------------------------------------------------------------ 记忆
    def _remember(self, skill: str, pos: list[float]) -> None:
        if self.memory is None:
            return
        try:
            self.memory.add(
                "assistant",
                f"学会了基本操作「{skill}」的位置 ({pos[0]:.3f}, {pos[1]:.3f})，已记入肌肉记忆。",
                source="game_learn",
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[肌肉记忆] 写入 bink 记忆失败：{e}")


#: 下牌记忆的落盘路径
DEFAULT_PLAY_PATH = "memory/cr_play_memory.json"


class PlayMemory:
    """下牌肌肉记忆：记住「哪张牌在哪个槽」「成功放到哪」，场上快速复用。

    * ``note_hand``：每读到一次手牌就更新 牌->槽 映射（手牌会轮转，取最近一次）。
    * ``remember_play``：每次成功放牌记录 (牌, 槽, 落点, 战术)，落点取最近成功值。
    * ``recall_play``：给定牌（可选战术）返回上次成功的落点，用于快速反应。
    """

    def __init__(self, memory=None, path: str | Path = DEFAULT_PLAY_PATH):
        self.memory = memory
        self.path = Path(path)
        self.data = self._load()

    def _load(self) -> dict:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"card_slot": {}, "plays": [], "best_point": {}}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ 手牌
    def note_hand(self, hand) -> None:
        if not hand:
            return
        changed = False
        for slot, card in enumerate(hand):
            if card and card != "unknown":
                if self.data["card_slot"].get(card) != slot:
                    self.data["card_slot"][card] = slot
                    changed = True
        if changed:
            self._save()

    def slot_of(self, card: str):
        return self.data["card_slot"].get(card)

    # ------------------------------------------------------------------ 下牌
    def remember_play(self, card: str, slot: int, point, tactic: str = "") -> None:
        first = card not in self.data["best_point"]
        rec = {"card": card, "slot": int(slot), "x": round(float(point[0]), 3),
               "y": round(float(point[1]), 3), "tactic": tactic}
        self.data["plays"].append(rec)
        self.data["plays"] = self.data["plays"][-500:]
        # 落点只在「跟已记住的接近」时才更新（避免一次乱放覆盖掉好落点）。
        old = self.data["best_point"].get(card)
        close = (old is None
                 or (abs(float(old.get("x", 0)) - rec["x"])
                     + abs(float(old.get("y", 0)) - rec["y"])) <= 0.15)
        if close:
            self.data["best_point"][card] = {"x": rec["x"], "y": rec["y"], "tactic": tactic}
        self._save()
        logger.info(f"[下牌记忆] {card} 槽{slot} -> ({rec['x']},{rec['y']}) 战术「{tactic}」"
                    f"{'' if close else '（偏离较大，保留旧落点）'}")
        if first or len(self.data["plays"]) % 10 == 0:
            self._remember(card, slot, point, tactic)

    def recall_play(self, card: str, tactic: str = ""):
        rec = self.data["best_point"].get(card)
        if not rec:
            return None
        return (rec["x"], rec["y"])

    def stats(self) -> dict:
        return {"cards": len(self.data["card_slot"]), "plays": len(self.data["plays"])}

    def _remember(self, card: str, slot: int, point, tactic: str) -> None:
        if self.memory is None:
            return
        try:
            self.memory.add(
                "assistant",
                f"下牌记忆：用 {card}（槽{slot}）放到 ({point[0]:.2f},{point[1]:.2f})，战术「{tactic}」。",
                source="game_play",
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[下牌记忆] 写入 bink 记忆失败：{e}")
