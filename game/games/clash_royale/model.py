"""游戏世界模型 / 情境意识（WorldModel）。

**目的**：把「游戏怎么运作」变成 **数据**，让 bink 在**任何地方**（对战 / 卡组 / 手牌 /
界面操作）都能推理，而不是把关系写死在代码里。KataCR 只有「对战」这一层意识，这里把它
推广成通用的一层。

包含三块知识（都可持久化、可被观测更新）：

* **实体与关系（facts）**：声明式常识，例如
  ``hand ⊆ deck``、``hand 顺序 ≠ deck 顺序``、``出牌后进队尾``、``圣水每 2.8s 回 1``。
  加一条常识只加一条数据。
* **手牌循环（cycle）**：由观测驱动，能推「下一张」、判断某张是否在卡组。
* **界面图（ui）**：界面之间的转移关系（``源界面 --动作--> 目标界面``），由探索器累积。

对外统一 ``context()``：给决策/提示词一段「我现在知道的游戏常识」。
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path

from loguru import logger

#: 世界模型落盘位置
MODEL_PATH = Path("memory/cr_world.json")

#: 声明式常识（数据）。key 只作标识，value 是人类可读的规则。
DEFAULT_FACTS: dict = {
    "deck.size": "卡组固定 8 张（互不重复）。",
    "hand.size": "对局手牌 4 张 + 下一张 1 张。",
    "hand.subset_of_deck": "对局手牌一定是卡组 8 张的子集。",
    "hand.order_differs_from_deck": "对局手牌的顺序与卡组界面/牌库的排列**不同**，不能按位置对应。",
    "hand.cycle": "出一张牌后，它进 8 张队列的队尾，原「下一张」补进手牌。",
    "elixir.rate": "圣水每约 2.8 秒回 1，上限 10；加时双倍。",
    "deck_screen.layout": "卡组界面是 4×2 的 8 格，位置固定但**与对局手牌顺序无关**。",
    "deck_screen.tap_card": "点开一张卡会显示它的名字（可 OCR 读名），并打开牌库替换面板。",
    "ui.learn_by_explore": "没见过的界面靠探索器试点并记录「动作->结果界面」来熟悉。",
}

#: 声明式目标（数据）。**任务知识存在世界模型里，不是代码里的指令**。
#: 每个目标：``note``（说明）+ ``entry``（进入目标界面的入口文字）+ ``steps``（每步一组候选文字）
#: + ``kind``（tap / learn_deck / copy_deck）。
DEFAULT_GOALS: dict = {
    "claim_rewards": {"note": "领取免费/通行证奖励",
                      "entry": ["商店", "活动", "令牌"],
                      "steps": [["领取", "免费", "可获得", "收集", "领取全部"]]},
    "view_replay": {"note": "看回放",
                    "entry": ["对战记录", "战斗记录", "历史", "回放", "战斗日志", "对战日志"],
                    "steps": [["回放", "重放", "观战", "播放"]]},
    "send_emote": {"note": "发表情",
                   "entry": [],
                   "steps": [["表情", "Emote", "情绪"], ["大笑", "哈哈", "挑衅", "哭", "鼓掌", "谢谢"]]},
    "card_detail": {"note": "看卡牌详情（学习）",
                    "entry": ["卡组", "收藏"],
                    "steps": [["信息", "详情", "卡牌信息"]]},
    "learn_deck": {"note": "自主认卡组（OCR 卡名）", "kind": "learn_deck",
                   "entry": ["卡组", "收藏"], "steps": []},
    "configure_deck": {"note": "配卡组（进牌库选卡）",
                       "entry": ["卡组", "收藏"], "steps": [["我的牌库", "收藏"]]},
    "copy_deck": {"note": "从皇室频道复制一套卡组", "kind": "copy_deck",
                  "entry": ["皇室频道", "卡组分享", "推荐卡组", "复制卡组", "皇室TV", "TV", "分享"],
                  "steps": [["复制卡组", "复制", "套用", "使用此卡组", "使用卡组", "应用", "替换"]]},
}


class WorldModel:
    def __init__(self, deck: list[str] | None = None, path: str | Path = MODEL_PATH,
                 cycle_size: int = 8):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.facts: dict = dict(DEFAULT_FACTS)
        # 喂入「知识数据」里的机制（DeepSeek 生成，非写死）。
        try:
            from .constants import MECHANICS

            self.facts.update(MECHANICS)
        except Exception:
            pass
        self.goals: dict = dict(DEFAULT_GOALS)
        self.deck: list[str] = list(deck or [])
        self.cycle: list[str] = []
        self.cycle_size = int(cycle_size)
        self.last_hand: list[str] = []
        self.observations = 0
        self._load()
        self.load_deck_file()
        # 手牌循环必须 ⊆ 卡组，否则是旧卡组的残留 -> 清空重记。
        if self.cycle and self.deck and any(c not in self.deck for c in self.cycle):
            logger.info("[世界模型] 手牌循环与卡组不符（旧卡组残留），已清空。")
            self.cycle = []
        if not self.deck_complete:
            logger.warning(f"[世界模型] 卡组不完整（{len(self.deck)}/8），"
                           "已停用「手牌⊆卡组」去噪；请指挥「认卡组」补全。")
        try:
            n = self.prune_facts()      # 清洗旧的 OCR 垃圾
            if n:
                logger.info(f"[世界模型] 清理了 {n} 条无效界面转移。")
        except Exception:
            pass

    # ------------------------------------------------------------------ 存储
    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        self.facts.update(raw.get("facts", {}))
        self.goals.update(raw.get("goals", {}))
        if raw.get("deck"):
            self.deck = [str(c) for c in raw["deck"]]
        if raw.get("cycle"):
            self.cycle = [str(c) for c in raw["cycle"]]

    def load_deck_file(self, path: str | Path = "memory/cr_deck.json") -> None:
        """卡组以 ``cr_deck.json``（认卡结果）为**唯一真相**：有内容就覆盖旧卡组。"""
        p = Path(path)
        if not p.exists():
            return
        try:
            d = [str(c) for c in (json.loads(p.read_text(encoding="utf-8")).get("deck") or []) if c]
        except Exception:
            return
        if d:
            self.deck = d

    @property
    def deck_complete(self) -> bool:
        """卡组是否可信（满 8 张）。未满时不能用「手牌 ⊆ 卡组」去噪。"""
        return len(self.deck) >= self.cycle_size

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(
                {"facts": self.facts, "goals": self.goals, "deck": self.deck, "cycle": self.cycle},
                ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[世界模型] 保存失败：{e}")

    # ------------------------------------------------------------------ 知识
    def remember(self, key: str, value) -> None:
        """记一条常识/关系（数据），持久化。"""
        with self.lock:
            self.facts[key] = value
        self.save()

    def know(self, key: str, default=None):
        return self.facts.get(key, default)

    def add_goal(self, name: str, spec: dict) -> None:
        """把一个「目标」写进世界模型（数据）：加任务只加数据，不改执行器。"""
        with self.lock:
            self.goals[name] = dict(spec or {})
        self.save()

    def get_goal(self, name: str) -> dict | None:
        return self.goals.get(name)

    def set_deck(self, deck: list[str]) -> None:
        """更新卡组；**只有不比现有更少时才覆盖**（防止部分识别冲掉已记住的卡组）。"""
        new = [str(c) for c in deck if c]
        with self.lock:
            if len(new) >= len(self.deck):
                self.deck = new
            else:
                return
        self.save()

    def in_deck(self, card: str) -> bool:
        return bool(card) and card in self.deck

    def hand_subset_ok(self, hand: list[str]) -> bool:
        """手牌是否都属于卡组（只在卡组可信时才有意义）。"""
        if not self.deck_complete:
            return True
        known = [c for c in hand if c and c != "unknown"]
        return all(self.in_deck(c) for c in known) if known else True

    # ------------------------------------------------------------------ 手牌循环
    def observe_hand(self, hand: list[str], next_card: str = "") -> None:
        """由观测维护 8 张循环（顺序与卡组不同，靠出牌/下一张推）。"""
        self.observations += 1
        self.last_hand = list(hand or [])
        # 卡组不完整时不能可靠播种循环（会把误识别的卡写进循环）。
        if not self.deck_complete:
            return
        # 只用「在卡组里」的卡播种，避免误识别的卡进循环（手牌 ⊆ 卡组）。
        def ok(c):
            return bool(c) and c != "unknown" and c in self.deck

        known = [c for c in (hand or []) if ok(c)]
        nxt = next_card if ok(next_card) else ""
        if len(self.cycle) < self.cycle_size:
            seed = []
            for c in known + ([nxt] if nxt else []) + self.deck:
                if c and c not in seed:
                    seed.append(c)
            self.cycle = seed[:self.cycle_size]

    def note_played(self, card: str) -> None:
        if not card:
            return
        if card in self.cycle:
            self.cycle.pop(self.cycle.index(card))
            self.cycle.append(card)

    def next_card(self) -> str:
        return self.cycle[4] if len(self.cycle) > 4 else ""

    def disambiguate_hand(self, hand: list[str]) -> list[str]:
        """用世界模型修正手牌识别：

        1. **手牌 ⊆ 卡组**：识别出但不在卡组的，判为误识别 -> unknown；
        2. **循环补全**：循环已建立时，用 ``cycle`` 对应位置补上认不出的槽。

        **只有卡组可信（8 张）时才启用**；卡组不全时启用会把真卡误判成 unknown。
        """
        out = [c if c else "unknown" for c in (hand or [])]
        if not self.deck_complete:
            return out
        for i, c in enumerate(out):
            if c != "unknown" and c not in self.deck:
                out[i] = "unknown"
        if len(self.cycle) == self.cycle_size:
            present = {c for c in out if c != "unknown"}
            for i in range(len(out)):
                if out[i] == "unknown" and i < len(self.cycle):
                    cand = self.cycle[i]
                    if cand and cand not in present:
                        out[i] = cand
                        present.add(cand)
        return out

    # ------------------------------------------------------------------ 界面图
    #: 明显不是按钮的文字（倒计时/数值/状态），不记进界面图。
    _BAD_BTN = ("倒计时", "剩余", "胜率", "天", "小时", "分钟", "秒", "级", "宝箱进度")

    @classmethod
    def _plausible_button(cls, txt: str) -> bool:
        txt = (txt or "").strip()
        if not (1 <= len(txt) <= 6):
            return False
        if not any("\u4e00" <= ch <= "\u9fff" for ch in txt):
            return False
        if txt.isdigit() or any(b in txt for b in cls._BAD_BTN):
            return False
        return True

    def note_transition(self, src: str, action: str, dst: str) -> None:
        """记录界面转移（探索器/观察者调用）。**过滤 OCR 垃圾/状态文字**，只记像按钮的。"""
        txt = action.split(":", 1)[1] if action.startswith("tap:") else action
        if action.startswith("tap:") and not self._plausible_button(txt):
            return
        key = f"ui.{src}--{action}-->"
        self.remember(key, dst)

    def prune_facts(self) -> int:
        """清掉界面图里的 OCR 垃圾（旧数据一次性清洗）。"""
        bad = []
        for k in list(self.facts):
            if "--tap:" in k:
                txt = k.split("--tap:", 1)[1].rstrip("-").strip()
                if not self._plausible_button(txt):
                    bad.append(k)
        with self.lock:
            for k in bad:
                self.facts.pop(k, None)
        if bad:
            self.save()
        return len(bad)

    # ------------------------------------------------------------------ 上下文
    def context(self, max_facts: int = 12) -> str:
        lines = ["【游戏世界模型（bink 知道的常识）】"]
        # 先给「人话常识」（非界面图 key 的 facts）。
        shown = 0
        for k, v in self.facts.items():
            if k.startswith("ui."):
                continue
            if shown >= max_facts:
                break
            lines.append(f"- {v}")
            shown += 1
        if self.deck:
            lines.append(f"- 我的卡组（{len(self.deck)} 张）：{', '.join(self.deck)}")
        if self.cycle:
            lines.append(f"- 当前手牌循环：{self.cycle[:5]}")
        # 学到的「目标操作在哪个界面」（自我认知：我会做什么）。
        goals = []
        for k, v in self.facts.items():
            if k.startswith("ui.goal.") and isinstance(v, dict):
                goals.append((k.split("ui.goal.", 1)[1], v))
        if goals:
            lines.append("- 我学会的操作：" + "；".join(
                f"{n}（在 {v.get('screen', '?')} 点「{v.get('text', '?')}」）"
                for n, v in goals[:8]))
        return "\n".join(lines)

    def snapshot(self) -> dict:
        return {"deck": self.deck, "cycle": self.cycle,
                "facts": len(self.facts), "observations": self.observations}
