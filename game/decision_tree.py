"""数据驱动的决策树引擎（游戏无关）。

用 JSON 描述战术，不写死在代码里，便于反复调参。节点类型：

* ``{"type":"priority","children":[...]}`` 依次求值，返回第一个非空动作
* ``{"type":"if","cond":<cond>,"then":<node>,"else":<node>}``
* ``{"type":"action","action":{...}}`` 叶子：返回一个动作 dict
* ``{"type":"wait"}`` 叶子：等待

条件 ``<cond>``：

* 逻辑组合：``{"all":[...]}`` / ``{"any":[...]}`` / ``{"not":<cond>}``
* 叶子：``{"field":"elixir","op":">=","value":4}``
* 列表谓词：``{"field":"en_units","op":"any","where":<cond>}``
  （``all`` 同理；``where`` 里的 ``field`` 相对列表元素）

支持的操作符：== != > >= < <= contains not_contains exists in not_in
count_ge count_le any all

字段路径用点号：``towers.en_king``、``player.hp``。
"""

from __future__ import annotations

from typing import Any

from loguru import logger

from game.action_set import Command


def get_path(state: Any, path: str, default=None):
    cur = state
    for key in path.split("."):
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        elif isinstance(cur, list):
            try:
                cur = cur[int(key)]
            except (ValueError, IndexError):
                return default
        else:
            return default
    return cur


def _num(v):
    return v if isinstance(v, (int, float)) else None


def _leaf_cond(cond: dict, state: Any) -> bool:
    field = cond.get("field", "")
    op = cond.get("op", "==")
    value = cond.get("value")
    # field 为 ""/"$"/"this" 表示「当前元素本身」（用于 any/all 的元素谓词）。
    if field in ("", "$", "this"):
        cur = state
    else:
        cur = get_path(state, field)

    if op == "exists":
        return cur is not None
    if op == "==":
        return cur == value
    if op == "!=":
        return cur != value
    if op in (">", ">=", "<", "<="):
        a, b = _num(cur), _num(value)
        if a is None or b is None:
            return False
        return {">": a > b, ">=": a >= b, "<": a < b, "<=": a <= b}[op]
    if op == "contains":
        try:
            return value in cur
        except TypeError:
            return False
    if op == "not_contains":
        try:
            return value not in cur
        except TypeError:
            return True
    if op == "in":
        try:
            return cur in value
        except TypeError:
            return False
    if op == "not_in":
        try:
            return cur not in value
        except TypeError:
            return True
    if op in ("count_ge", "count_le"):
        try:
            n = len(cur)
        except TypeError:
            return False
        return n >= value if op == "count_ge" else n <= value
    if op in ("any", "all"):
        if not isinstance(cur, list):
            return False
        where = cond.get("where", {})
        results = [eval_cond(where, item) for item in cur]
        return any(results) if op == "any" else (all(results) if results else False)
    return False


def eval_cond(cond: dict, state: Any) -> bool:
    if not isinstance(cond, dict):
        return False
    if "all" in cond:
        return all(eval_cond(c, state) for c in cond["all"])
    if "any" in cond:
        return any(eval_cond(c, state) for c in cond["any"])
    if "not" in cond:
        return not eval_cond(cond["not"], state)
    return _leaf_cond(cond, state)


class DecisionTree:
    def __init__(self, spec: dict):
        self.spec = spec or {}

    @classmethod
    def from_file(cls, path) -> "DecisionTree":
        import json
        from pathlib import Path

        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data)

    def evaluate(self, state: dict) -> dict | None:
        return self._eval(self.spec.get("root"), state)

    def _eval(self, node, state) -> dict | None:
        if not isinstance(node, dict):
            return None
        t = node.get("type")
        if t == "priority":
            for child in node.get("children", []):
                action = self._eval(child, state)
                if action is not None:
                    return action
            return None
        if t == "if":
            if eval_cond(node.get("cond", {}), state):
                return self._eval(node.get("then"), state)
            return self._eval(node["else"], state) if node.get("else") else None
        if t == "action":
            action = dict(node.get("action", {}))
            return action or None
        if t == "wait":
            return {"action": "wait"}
        return None


class DecisionTreePlanner:
    """把决策树包装成和 Planner 相同接口（``plan(state) -> Command``）。

    默认决策间隔较短（实时游戏），并支持一个 ``transform`` 预处理状态。
    """

    def __init__(self, tree: DecisionTree, min_interval: float = 1.0,
                 transform=None, resolve=None):
        self.tree = tree
        self.min_interval = max(0.2, float(min_interval))
        self.transform = transform
        self.resolve = resolve
        self._last_call = 0.0
        self.last_command = Command(action="wait")

    def plan(self, state, force: bool = False,
             force_tactic: str = "", is_held=None) -> Command | None:
        import time

        now = time.time()
        if not force and (now - self._last_call) < self.min_interval:
            return None
        self._last_call = now

        raw = state.raw if hasattr(state, "raw") else state
        data = self.transform(raw) if self.transform else raw
        action = self.tree.evaluate(data)
        if not action:
            return None
        if self.resolve:
            action = self.resolve(action, data)
        if not action:
            return None

        params = {k: v for k, v in action.items() if k != "action"}
        command = Command(action=action.get("action", "wait"), params=params)
        self.last_command = command
        logger.info(f"[决策树] {action}")
        return command
