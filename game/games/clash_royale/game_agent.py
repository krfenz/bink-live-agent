"""GameAgent —— 皇室战争的「行为模型」载体（把散落的策略收成一处）。

设计原则（按你的要求）：**行为模式是数据，不是分支代码**。

* :class:`BehaviorPattern` —— 一条行为模式：``when``（条件）+ ``do``（高层战术）+ 优先级；
* :class:`BehaviorModel` —— 模式的有序集合，``evaluate(context)`` 返回命中的模式；
  可序列化（存盘/热改），也能导出成旧的决策树 spec（向后兼容）；
* :class:`GameAgent` —— 唯一入口：拥有卡牌注册表、对局信念、行为模型、语音教学经验，
  负责「更新信念 → 构造上下文 → 求值模型 → 落成具体动作」。感知(pipeline)与执行(executor)
  以插件形式挂在它下面。

新增行为模式只改 ``DEFAULT_PATTERNS``（数据），不再新增模块或散落特判。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from game.action_set import Command
from game.decision_tree import eval_cond

from .belief import BeliefState
from .card_registry import registry as default_registry
from .schema import normalize, resolve_tactic

DEFENSE_ROLES = ["building", "swarm", "mini_tank", "support", "small_spell"]
OFFENSE_ROLES = ["win_condition", "tank", "mini_tank"]
TACTICS = ("defend", "counter_push", "spell_value", "cycle", "wait")

_LLM_SYSTEM = """你是皇室战争战术选择器。只能从下面战术里选一个，输出一个 JSON，不要任何解释：
defend(防守) / counter_push(组织进攻) / spell_value(法术清场) / cycle(过牌) / wait(等待)
示例：{"action":"defend"}"""


def _extract_json(text: str) -> dict | None:
    if not text:
        return None
    text = re.sub(r"```[a-zA-Z]*", "", text).replace("```", "").strip()
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        return json.loads(text[a:b + 1])
    except json.JSONDecodeError:
        return None


# ====================================================================== 行为模型
@dataclass
class BehaviorPattern:
    name: str
    when: dict
    do: dict
    priority: int = 100
    notes: str = ""

    def to_dict(self) -> dict:
        return {"name": self.name, "when": self.when, "do": self.do,
                "priority": self.priority, "notes": self.notes}


class BehaviorModel:
    def __init__(self, patterns: list[BehaviorPattern] | None = None, name: str = "cr_default"):
        self.name = name
        self.patterns = sorted(patterns or [], key=lambda p: p.priority)

    # ------------------------------------------------------------------ 求值
    def evaluate(self, context: dict) -> BehaviorPattern | None:
        for p in self.patterns:
            try:
                if eval_cond(p.when, context):
                    return p
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[行为模型] 模式 {p.name} 求值失败：{e}")
        return None

    # ------------------------------------------------------------------ 序列化
    def to_dict(self) -> dict:
        return {"name": self.name, "patterns": [p.to_dict() for p in self.patterns]}

    @classmethod
    def from_dict(cls, data: dict) -> "BehaviorModel":
        pats = [BehaviorPattern(**p) for p in data.get("patterns", [])]
        return cls(pats, name=data.get("name", "custom"))

    @classmethod
    def from_file(cls, path: str | Path) -> "BehaviorModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
                              encoding="utf-8")

    def to_tree_spec(self) -> dict:
        """导出成旧决策树 spec（向后兼容，单一数据源）。"""
        children = [
            {"type": "if", "cond": p.when,
             "then": {"type": "action", "action": dict(p.do)}}
            for p in self.patterns
        ]
        children.append({"type": "wait"})
        return {"name": self.name, "root": {"type": "priority", "children": children}}


#: 默认行为模式（唯一数据源）。
DEFAULT_PATTERNS: list[BehaviorPattern] = [
    BehaviorPattern(
        name="spell_clear_cluster",
        priority=10,
        when={"all": [
            {"field": "en_unit_count", "op": ">=", "value": 3},
            {"field": "elixir", "op": ">=", "value": 4},
            {"field": "hand_roles", "op": "contains", "value": "big_spell"},
        ]},
        do={"action": "spell_value"},
        notes="敌方成堆且有法术 -> 清场",
    ),
    BehaviorPattern(
        name="defend_threat",
        priority=20,
        when={"all": [
            {"field": "en_unit_count", "op": ">=", "value": 1},
            {"field": "elixir", "op": ">=", "value": 3},
            {"field": "hand_roles", "op": "any",
             "where": {"op": "in", "value": DEFENSE_ROLES}},
        ]},
        do={"action": "defend"},
        notes="有敌方单位 -> 防守（对空由执行层按 en_has_air 选牌）",
    ),
    BehaviorPattern(
        name="punish_low_opp_elixir",
        priority=25,
        when={"all": [
            {"field": "opp_elixir", "op": "<=", "value": 3},
            {"field": "elixir", "op": ">=", "value": 4},
            {"field": "hand_roles", "op": "contains", "value": "win_condition"},
        ]},
        do={"action": "counter_push"},
        notes="信念：对手刚交完牌、圣水低 -> 趁机进攻",
    ),
    BehaviorPattern(
        name="push_double_elixir",
        priority=30,
        when={"all": [
            {"field": "phase", "op": "in", "value": ["double", "overtime"]},
            {"field": "elixir", "op": ">=", "value": 6},
            {"field": "hand_roles", "op": "any",
             "where": {"op": "in", "value": OFFENSE_ROLES}},
        ]},
        do={"action": "counter_push"},
        notes="双倍/加时更激进",
    ),
    BehaviorPattern(
        name="push_elixir_full",
        priority=40,
        when={"all": [
            {"field": "elixir", "op": ">=", "value": 9},
            {"field": "hand_roles", "op": "any",
             "where": {"op": "in", "value": OFFENSE_ROLES}},
        ]},
        do={"action": "counter_push"},
        notes="圣水充足 -> 组织进攻",
    ),
    BehaviorPattern(
        name="push_when_clear",
        priority=50,
        when={"all": [
            {"field": "en_unit_count", "op": "==", "value": 0},
            {"field": "elixir", "op": ">=", "value": 4},
            {"field": "hand_roles", "op": "contains", "value": "win_condition"},
        ]},
        do={"action": "counter_push"},
        notes="场上无威胁且有核心牌 -> 进攻",
    ),
    BehaviorPattern(
        name="cycle_when_full",
        priority=60,
        when={"field": "elixir", "op": ">=", "value": 10},
        do={"action": "cycle"},
        notes="圣水快满 -> 过牌",
    ),
]


# ====================================================================== Agent
class _TreeModel:
    """把旧决策树 spec 包成「行为模型」接口（兼容 ``cr.tree`` 自定义树）。"""

    def __init__(self, tree):
        self.tree = tree

    def evaluate(self, context: dict) -> BehaviorPattern | None:
        action = self.tree.evaluate(context)
        if not action:
            return None
        return BehaviorPattern(name="tree", when={}, do=dict(action))


class GameAgent:
    """唯一的对局决策入口（对外暴露与旧 Planner 相同的 ``plan`` 接口）。"""

    def __init__(self, deck: list[str] | None = None, model: BehaviorModel | None = None,
                 roles: dict | None = None, costs: dict | None = None,
                 min_interval: float = 0.8, fsm=None, fallback_channel=None,
                 lessons=None, belief: BeliefState | None = None,
                 reg=default_registry):
        self.reg = reg
        self.deck = list(deck or [])
        self.model = model or BehaviorModel(DEFAULT_PATTERNS)
        self.roles = roles or {}
        self.costs = costs or {}
        self.fsm = fsm
        self.fallback_channel = fallback_channel
        self.channel = fallback_channel          # 供 controller.stop 关闭
        self.lessons = lessons
        self.belief = belief or BeliefState(self.deck, self.reg)
        self.min_interval = max(0.2, float(min_interval))
        self.last_tactic = ""
        self.last_command = Command(action="wait")
        self.last_context: dict = {}
        self._last_call = 0.0
        self._last_card = ""
        self._last_deploy = 0.0
        self.card_cooldown = 3.0
        self._phase_start: float | None = None
        self._last_ctx = 0.0

    # ------------------------------------------------------------------ 上下文
    def _context(self, raw: dict) -> dict:
        data = normalize(raw, self.roles)
        # 更新信念并展平成模型可用的字段。
        try:
            # 用**规范化后的 data**（含 ``en_units``）而不是 raw（StateV2 只有 ``units``），
            # 否则对手单位永远进不了信念，出牌反推会失效。
            self.belief.update(data)
            snap = self.belief.snapshot()
            threats = snap.get("opp_threats", {})
            data["belief"] = snap
            data["opp_known"] = snap.get("opp_known", 0)
            data["opp_deck_locked"] = snap.get("opp_deck_locked", False)
            data["opp_elixir"] = snap.get("opp_elixir_est", 5.0)
            data["opp_has_spell"] = threats.get("has_spell", False)
            data["opp_has_win_condition"] = threats.get("has_win_condition", False)
            data["my_next"] = snap.get("my_next", "")
            reg = self.belief.reg
            data["my_has_air_answer"] = any(
                reg.card_can_hit_air(c) for c in (data.get("hand") or []))
            data["en_has_air"] = any(
                reg.unit_is_air(u.get("card", ""))
                for u in (data.get("en_units") or []) if isinstance(u, dict))
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[GameAgent] 信念更新失败：{e}")
        if self.fsm is not None:
            try:
                now = time.time()
                # 用「本局已进行时间」推导 time_left/overtime（extractor 不产出这两个字段），
                # 间隔 >20s 视为新一局，重置计时。
                if self._phase_start is None or (now - self._last_ctx) > 20.0:
                    self._phase_start = now
                self._last_ctx = now
                elapsed = now - self._phase_start
                data.setdefault("time_left", max(0.0, 180.0 - elapsed))
                data.setdefault("overtime", elapsed > 180.0)
                data["phase"] = self.fsm.update(data)
                st = self.fsm.state()
                data["phase_params"] = st.params if st else {}
            except Exception:
                data.setdefault("phase", "unknown")
        else:
            data.setdefault("phase", "unknown")
        self.last_context = data
        return data

    # ------------------------------------------------------------------ 决策
    def plan(self, state, force: bool = False, force_tactic: str = "",
             is_held=None) -> Command | None:
        now = time.time()
        if not force and (now - self._last_call) < self.min_interval:
            return None
        self._last_call = now

        raw = state.raw if hasattr(state, "raw") else state
        data = self._context(raw)

        # 1) 选战术：实时指挥 > 行为模型 > 轻量 LLM 兜底
        if force_tactic:
            tactic = {"action": force_tactic}
        else:
            pattern = self.model.evaluate(data)
            tactic = dict(pattern.do) if pattern else None
            if (not tactic or tactic.get("action") in (None, "wait")) \
                    and self.fallback_channel is not None:
                tactic = self._llm_tactic(data) or tactic
        if not tactic:
            return None
        self.last_tactic = tactic.get("action", "")
        if self.last_tactic == "wait":
            self.last_command = Command(action="wait")
            return self.last_command

        # 2) 落成具体动作（对空等在 resolve_tactic 里按 en_has_air 选牌）
        resolved = resolve_tactic(tactic, data, self.roles, self.costs)
        if not resolved:
            resolved = resolve_tactic({"action": "cycle"}, data, self.roles, self.costs)
        if not resolved:
            return None

        params = {k: v for k, v in resolved.items() if k != "action"}
        card = params.get("card", "")

        # 3) 语音教学经验：否决「留着」的牌，覆盖落点
        if self.lessons is not None and card:
            if self.lessons.is_hold(card):
                logger.info(f"[GameAgent] 经验：{card} 先留着，不出")
                self.last_command = Command(action="wait")
                return self.last_command
            px, py = self.lessons.position(card, (params.get("x", 0.5), params.get("y", 0.7)))
            if (px, py) != (params.get("x"), params.get("y")):
                params["x"], params["y"] = round(px, 3), round(py, 3)

        # 4) 实时指挥的「临时按住」优先于自主出牌
        if is_held is not None and card and is_held(card):
            logger.info(f"[GameAgent] {card} 被临时按住，不出")
            self.last_command = Command(action="wait")
            return self.last_command

        # 5) 同牌冷却（圣水够也别连刷同一张）
        if card and card == self._last_card and (now - self._last_deploy) < self.card_cooldown:
            self.last_command = Command(action="wait")
            return self.last_command
        self._last_card = card
        self._last_deploy = now
        if card:
            try:
                self.belief.note_my_play(card)
            except Exception:
                pass

        command = Command(action=resolved["action"], params=params)
        self.last_command = command
        logger.info(f"[GameAgent][{data.get('phase')}] {self.last_tactic} -> "
                    f"deploy {card} @ ({params.get('x')},{params.get('y')}) "
                    f"slot={params.get('slot')}")
        return command

    # ------------------------------------------------------------------ LLM 兜底
    def _llm_tactic(self, data: dict) -> dict | None:
        try:
            user = (f"阶段：{data.get('phase')}\n"
                    f"状态：{json.dumps(data, ensure_ascii=False, default=str)[:800]}\n"
                    f"请输出战术 JSON：")
            text = self.fallback_channel.complete(_LLM_SYSTEM, user)
            obj = _extract_json(text)
            if obj and obj.get("action") in TACTICS:
                logger.info(f"[GameAgent] LLM 兜底战术：{obj['action']}")
                return obj
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[GameAgent] LLM 兜底失败：{e}")
        return None

    def close(self) -> None:
        if self.channel is not None:
            try:
                self.channel.close()
            except Exception:
                pass
