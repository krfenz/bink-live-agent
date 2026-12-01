"""对局信念（Belief）：让策略「根据实际情况」而不是一句战术词。

三件事：

* :class:`CycleTracker` —— 我的 8 张牌循环（手 4 + 下一张 + 后 3）。出牌即 pop→append，
  可预测下一张、推算手牌轮转；
* :class:`OpponentTracker` —— 对手**已暴露的牌**（由场上单位反查卡牌）+ 用「8 张不重复」
  做计数/贝叶斯推断对手整套牌 + 圣水估算；
* :class:`BeliefState` —— 把两者和当前 raw 状态合成一份精简快照，供策略/决策树使用。

铁律不变：这里只吃结构化数据，**永远不碰图片**。
"""

from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass, field

from loguru import logger

from .card_registry import CardRegistry, registry as default_registry

#: 圣水回复速率（每点所需秒数）
ELIXIR_SECONDS = 2.8
ELIXIR_SECONDS_DOUBLE = 1.4
DECK_SIZE = 8

#: 多对一单位的「同帧数量 -> 卡牌」消歧线索（barbarian 来自 3 张卡）
SPAWN_HINTS: dict[str, dict[int, str]] = {
    "barbarian": {5: "barbarians", 3: "barbarian_barrel", 1: "barbarian_hut"},
    "musketeer": {3: "three_musketeers", 1: "musketeer"},
}


class CycleTracker:
    """我方的 8 张牌循环。``order`` = [手0..手3, 下一张, 后3]。"""

    def __init__(self, deck: list[str]):
        self.deck = list(dict.fromkeys(deck))[:DECK_SIZE]
        self.order: list[str] = []

    def observe(self, hand: list[str], next_card: str = "") -> None:
        hand = [c for c in (hand or []) if c and c != "unknown"]
        if len(self.order) < DECK_SIZE:
            seed: list[str] = []
            for c in hand + ([next_card] if next_card else []):
                if c not in seed:
                    seed.append(c)
            for c in self.deck:
                if c not in seed:
                    seed.append(c)
            self.order = seed[:DECK_SIZE]
            return
        observed = [c for c in hand if c in self.order]
        if observed and set(observed) != set(self.order[:len(observed)]):
            rest = [c for c in self.order if c not in observed]
            self.order = (observed + rest)[:DECK_SIZE]

    def note_played(self, card: str) -> None:
        """出了一张牌：它移到循环末尾，原「下一张」进入手牌。"""
        if not card:
            return
        if card not in self.order:
            if card in self.deck:
                self.order.append(card)
            else:
                return
        self.order.pop(self.order.index(card))
        self.order.append(card)

    @property
    def hand(self) -> list[str]:
        return self.order[:4]

    @property
    def next_card(self) -> str:
        return self.order[4] if len(self.order) > 4 else ""

    @property
    def remaining(self) -> list[str]:
        return self.order[5:]

    def predict_after(self, plays: int) -> list[str]:
        """模拟再出 ``plays`` 张（按手牌顺序）后的手牌，粗略预测。"""
        order = list(self.order)
        for _ in range(max(0, plays)):
            if not order:
                break
            card = order.pop(0)
            order.append(card)
        return order[:4]


class OpponentTracker:
    """对手已暴露的牌 + 卡组推断 + 圣水估算 + **出牌反推日志**。

    出牌反推（对标 KataCR ``ActionBuilder`` 的思路）：由「本帧新出现的敌方单位」反查
    可能的卡牌（:meth:`CardRegistry.cards_of_unit`，已并入 KataCR 移植数据），用同帧数量 /
    建筑 / 人海等线索消歧，落成一条 :attr:`actions` 记录（卡名 + 落点 + 时刻），并扣减
    估算圣水。法术/物件不产生持续单位，无法由单位反推，故不记。
    """

    def __init__(self, reg: CardRegistry | None = None,
                 pool: list[str] | None = None):
        self.reg = reg or default_registry
        self.pool = set(pool or self.reg.pool())
        self.revealed: list[str] = []      # 按首次暴露顺序
        self.seen: set[str] = set()
        self.plays: deque[tuple[str, float]] = deque(maxlen=64)
        self.actions: deque[dict] = deque(maxlen=64)   # 反推出的出牌（卡名/落点/时刻）
        self.ambiguous: Counter = Counter()
        self.elixir = 5.0
        self._last_t = time.time()
        self._prev_units: set[str] = set()   # 上一帧可见单位，避免重复扣圣水

    # ------------------------------------------------------------------ 观察
    def note_units(self, en_units: list[dict]) -> None:
        units = [u for u in (en_units or []) if isinstance(u, dict)]
        names = [u.get("card", "") for u in units]
        counts = Counter(names)
        frame_units = {u for u in names if u and u != "unknown"}
        # 只有「本帧新出现」的单位才算一次出牌，避免每帧重复扣费/记录。
        new_units = {u for u in frame_units if u not in self._prev_units}
        for unit in new_units:
            pos = next((u for u in units if u.get("card") == unit), {})
            self._unit_seen(unit, counts[unit], frame_units, pos)
        self._prev_units = frame_units

    def _unit_seen(self, unit: str, count: int = 1, frame_units: set[str] | None = None,
                   pos: dict | None = None) -> None:
        if not unit or unit == "unknown":
            return
        cands = [c for c in self.reg.cards_of_unit(unit) if c in self.pool]
        if not cands:
            return
        if len(cands) == 1:
            self.note_card(cands[0], pos)
            return
        known = [c for c in cands if c in self.seen]
        if known:
            self.note_card(known[0], pos)
            return
        # 消歧 0：按同帧数量直接命中已知线索（最可靠）
        hint = SPAWN_HINTS.get(unit, {})
        if count in hint and hint[count] in cands:
            self.note_card(hint[count], pos)
            return
        # 消歧 1：候选里有建筑，且场上确实出现建筑单位 -> 建筑卡
        building_cands = [c for c in cands if self.reg.get(c).is_building]
        frame_has_building = any(
            self.reg.get(card) and self.reg.get(card).is_building
            for u in (frame_units or set()) for card in self.reg.cards_of_unit(u)
        )
        if building_cands and frame_has_building:
            self.note_card(building_cands[0], pos)
            return
        # 消歧 2：同帧数量 >=4 且候选里有人海 -> 人海卡（如 5 个 barbarian = barbarians）
        if count >= 4:
            swarm = [c for c in cands if self.reg.role(c) == "swarm"]
            if swarm:
                self.note_card(swarm[0], pos)
                return
        # 消歧 3：候选里只有一张不是「人海/召唤建筑」-> 取最便宜的核心单位卡
        non_swarm = [c for c in cands if self.reg.role(c) not in ("swarm",)]
        if len(non_swarm) == 1:
            self.note_card(non_swarm[0], pos)
            return
        # 仍不确定：记下歧义，不硬猜
        self.ambiguous[unit] += 1

    def note_card(self, card: str, pos: dict | None = None) -> None:
        if not card or card not in self.pool:
            return
        now = time.time()
        self.tick_elixir(now)
        if card not in self.seen:
            self.seen.add(card)
            self.revealed.append(card)
            logger.info(f"[信念] 对手暴露卡牌：{self.reg.name_cn(card)}"
                        f"（已见 {len(self.seen)}/8）")
        self.plays.append((card, now))
        self.elixir = max(0.0, self.elixir - self.reg.cost(card))
        # 出牌反推日志：卡名 + 落点（网格/归一化）+ 时刻。
        entry = {"card": card, "t": round(now, 3)}
        if isinstance(pos, dict):
            for k in ("gx", "gy", "x", "y", "count"):
                if pos.get(k) is not None:
                    entry[k] = pos.get(k)
        self.actions.append(entry)

    # ------------------------------------------------------------------ 圣水
    def tick_elixir(self, now: float | None = None, double: bool = False) -> None:
        now = now or time.time()
        rate = 1.0 / (ELIXIR_SECONDS_DOUBLE if double else ELIXIR_SECONDS)
        self.elixir = min(10.0, self.elixir + max(0.0, now - self._last_t) * rate)
        self._last_t = now

    # ------------------------------------------------------------------ 推断
    def known_deck(self) -> bool:
        return len(self.seen) >= DECK_SIZE

    def deck_probability(self) -> dict[str, float]:
        """未见牌进入对手卡组的概率（8 张不重复 + 均匀先验）。"""
        slots = max(0, DECK_SIZE - len(self.seen))
        unknown = [c for c in self.pool if c not in self.seen]
        if not unknown or slots == 0:
            return {}
        p = slots / len(unknown)
        return {c: round(p, 4) for c in unknown}

    def likely_deck(self) -> list[str]:
        """已暴露 + 概率最高的补足到 8 张。"""
        guess = list(self.revealed)
        if len(guess) < DECK_SIZE:
            top = sorted(self.deck_probability().items(), key=lambda kv: -kv[1])
            for card, _ in top:
                if card not in guess:
                    guess.append(card)
                if len(guess) >= DECK_SIZE:
                    break
        return guess

    def recent_actions(self, n: int = 5) -> list[dict]:
        """最近反推出的对手出牌（新 -> 旧）。"""
        return list(self.actions)[-max(1, int(n)):][::-1]

    def threats(self) -> dict:
        """按角色/类型汇总对手已暴露的威胁，供策略判断（例如有无对空、有无法术）。"""
        roles: Counter = Counter()
        kinds: Counter = Counter()
        for c in self.revealed:
            info = self.reg.get(c)
            if info:
                roles[info.role] += 1
                kinds[info.kind] += 1
        return {"roles": dict(roles), "kinds": dict(kinds),
                "has_spell": kinds.get("spell", 0) > 0,
                "has_building": kinds.get("building", 0) > 0,
                "has_win_condition": roles.get("win_condition", 0) > 0}


@dataclass
class BeliefState:
    deck: list[str]
    reg: CardRegistry = field(default_factory=lambda: default_registry)
    pool: list[str] | None = None
    my: CycleTracker = field(init=False)
    opp: OpponentTracker = field(init=False)

    def __post_init__(self):
        self.my = CycleTracker(self.deck)
        self.opp = OpponentTracker(self.reg, self.pool)

    # ------------------------------------------------------------------ 更新
    def update(self, raw: dict, now: float | None = None) -> None:
        if not isinstance(raw, dict):
            return
        self.my.observe(raw.get("hand") or [], raw.get("next_card") or "")
        self.opp.tick_elixir(now)
        self.opp.note_units(raw.get("en_units") or [])

    def note_my_play(self, card: str) -> None:
        self.my.note_played(card)

    # ------------------------------------------------------------------ 快照
    def snapshot(self) -> dict:
        return {
            "my_hand": self.my.hand,
            "my_next": self.my.next_card,
            "my_remaining": self.my.remaining,
            "opp_revealed": list(self.opp.revealed),
            "opp_known": len(self.opp.revealed),
            "opp_elixir_est": round(self.opp.elixir, 1),
            "opp_threats": self.opp.threats(),
            "opp_deck_locked": self.opp.known_deck(),
            "opp_actions": self.opp.recent_actions(5),
        }
