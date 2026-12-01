"""皇室战争阶段 FSM（宏观）。

阶段由时间/加时决定，用于给决策树提供上下文（阶段参数），
与「出牌」的决策树解耦：

* ``early``    开局（180~120s）：试探、过牌、留圣水
* ``mid``      中期（120~60s）：正常攻防
* ``double``   双倍圣水（60~0s）：更激进
* ``overtime`` 加时/突然死亡：全力推进、抢塔

每个阶段带 ``aggression`` 参数，决策树/解析器可按需读取。
"""

from __future__ import annotations

from game.fsm import FSMState, FSMTransition, StateMachine

PHASES: dict[str, dict] = {
    "early": {"aggression": 0.5, "desc": "开局试探"},
    "mid": {"aggression": 0.7, "desc": "中期攻防"},
    "double": {"aggression": 1.0, "desc": "双倍圣水强攻"},
    "overtime": {"aggression": 1.2, "desc": "加时抢塔"},
}


def build_phase_fsm() -> StateMachine:
    states = [FSMState(name=name, params=dict(params)) for name, params in PHASES.items()]
    transitions = [
        FSMTransition("*", "overtime", {"any": [
            {"field": "overtime", "op": "==", "value": True},
            {"field": "time_left", "op": "<=", "value": 0},
        ]}, priority=100),
        FSMTransition("*", "double", {"all": [
            {"field": "time_left", "op": "<=", "value": 60},
            {"field": "time_left", "op": ">", "value": 0},
        ]}, priority=90),
        FSMTransition("*", "mid", {"all": [
            {"field": "time_left", "op": "<=", "value": 120},
            {"field": "time_left", "op": ">", "value": 60},
        ]}, priority=80),
        FSMTransition("*", "early", {"field": "time_left", "op": ">", "value": 120}, priority=70),
    ]
    return StateMachine(states, transitions, initial="early", name="clash_royale")
