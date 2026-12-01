"""通用有限状态机（FSM）——游戏宏观阶段用，零依赖。

和决策树共用同一套条件表达式（``game.decision_tree.eval_cond``），
所以「阶段迁移条件」和「出牌条件」写法一致，便于统一调参。

用法::

    fsm = StateMachine(
        states=[FSMState("early"), FSMState("double")],
        transitions=[FSMTransition("*", "double", {"field":"time_left","op":"<=","value":60})],
        initial="early",
    )
    phase = fsm.update(state_dict)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from loguru import logger

from game.decision_tree import eval_cond


@dataclass
class FSMState:
    name: str
    tree: dict | None = None                 # 可选：该阶段专用的决策树
    params: dict = field(default_factory=dict)  # 该阶段的参数（阈值/权重）


@dataclass
class FSMTransition:
    source: str          # 状态名，或 "*" 表示任意状态
    target: str
    cond: dict           # 决策树条件表达式
    priority: int = 0    # 越大越先判断


class StateMachine:
    def __init__(self, states: list[FSMState], transitions: list[FSMTransition],
                 initial: str, name: str = ""):
        self.name = name
        self._states = {s.name: s for s in states}
        self._transitions = sorted(transitions, key=lambda t: -t.priority)
        self._current = initial if initial in self._states else next(iter(self._states), "")
        self.history: list[str] = [self._current]

    @property
    def current(self) -> str:
        return self._current

    def reset(self, name: str | None = None) -> None:
        self._current = name or (self.history[0] if self.history else self._current)
        self.history = [self._current]

    def state(self, name: str | None = None) -> FSMState | None:
        return self._states.get(name or self._current)

    def update(self, data: dict) -> str:
        """按条件推进状态，返回当前状态名。"""
        for t in self._transitions:
            if t.source not in (self._current, "*"):
                continue
            try:
                if eval_cond(t.cond, data):
                    if t.target != self._current and t.target in self._states:
                        self._current = t.target
                        self.history.append(t.target)
                        logger.info(f"[FSM:{self.name}] -> {self._current}")
                    break
            except Exception:  # noqa: BLE001
                continue
        return self._current

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "current": self._current,
            "states": [{"name": s.name, "params": s.params} for s in self._states.values()],
            "transitions": [
                {"source": t.source, "target": t.target, "cond": t.cond, "priority": t.priority}
                for t in self._transitions
            ],
        }

    @classmethod
    def from_dict(cls, spec: dict) -> "StateMachine":
        states = [FSMState(name=s["name"], params=s.get("params", {})) for s in spec.get("states", [])]
        transitions = [
            FSMTransition(t["source"], t["target"], t.get("cond", {}), t.get("priority", 0))
            for t in spec.get("transitions", [])
        ]
        return cls(states, transitions, spec.get("initial") or (states[0].name if states else ""),
                   name=spec.get("name", ""))
