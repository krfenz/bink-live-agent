"""受限动作集 + 严格 JSON 指令解析。

LLM 只能从下面的白名单里选动作，**不允许原始键鼠坐标**。
解析器对任何非法/超纲/带 markdown 的输出都兜底为 ``wait``。

指令格式（唯一合法形态）::

    {"action": "move_left", "duration": 1.2}
    {"action": "jump"}
    {"action": "move_towards", "target_id": 1}
    {"action": "wait"}
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field

#: 动作白名单（先控制在 5-8 个，跑通再扩）。
ACTION_SPECS: dict[str, dict] = {
    "move_left": {"desc": "向左移动", "params": {"duration": "移动秒数，默认1.0"}},
    "move_right": {"desc": "向右移动", "params": {"duration": "移动秒数，默认1.0"}},
    "move_up": {"desc": "向上（跳跃平台）移动", "params": {"duration": "移动秒数，默认1.0"}},
    "move_down": {"desc": "向下（下蹲/下落）移动", "params": {"duration": "移动秒数，默认1.0"}},
    "jump": {"desc": "跳跃", "params": {}},
    "attack": {"desc": "攻击最近的敌人", "params": {}},
    "move_towards": {"desc": "朝指定敌人移动", "params": {"target_id": "敌人 id（整数）"}},
    "wait": {"desc": "原地等待（无合适动作时使用）", "params": {"duration": "等待秒数，默认1.0"}},
}

ALLOWED_ACTIONS: tuple[str, ...] = tuple(ACTION_SPECS.keys())


@dataclass
class Command:
    action: str = "wait"
    duration: float = 0.0
    target_id: int | None = None
    params: dict = field(default_factory=dict)
    cmd_id: str = ""

    def __post_init__(self):
        if not self.cmd_id:
            self.cmd_id = str(uuid.uuid4())

    def describe(self) -> str:
        parts = [self.action]
        if self.action in ("move_left", "move_right", "move_up", "move_down", "wait"):
            parts.append(f"{self.duration or 1.0}s")
        if self.target_id is not None:
            parts.append(f"target={self.target_id}")
        return " ".join(parts)

    def to_dict(self) -> dict:
        data: dict = {"cmd_id": self.cmd_id, "action": self.action}
        if self.duration:
            data["duration"] = self.duration
        if self.target_id is not None:
            data["target_id"] = self.target_id
        data.update(self.params)
        return data


DEFAULT_COMMAND = Command(action="wait")


def build_action_prompt() -> str:
    """把动作白名单渲染成给 LLM 的说明文本。"""
    lines = []
    for name, spec in ACTION_SPECS.items():
        params = spec.get("params") or {}
        if params:
            p = "，".join(f"{k}: {v}" for k, v in params.items())
            lines.append(f'- "{name}"：{spec["desc"]}（{p}）')
        else:
            lines.append(f'- "{name}"：{spec["desc"]}')
    return "\n".join(lines)


def _extract_json(text: str) -> str | None:
    if not text:
        return None
    # 去掉 ```json ... ``` 包裹。
    text = re.sub(r"```[a-zA-Z]*", "", text).replace("```", "").strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    return text[start:end + 1]


def validate_command(data: dict) -> Command:
    """把解析出的 dict 收敛成合法 Command；非法则返回 wait。"""
    if not isinstance(data, dict):
        return Command(action="wait")
    action = str(data.get("action", "")).strip()
    if action not in ACTION_SPECS:
        return Command(action="wait")

    duration = data.get("duration", 0.0)
    try:
        duration = float(duration)
    except (TypeError, ValueError):
        duration = 0.0
    duration = max(0.0, min(duration, 10.0))  # 上限，防呆

    target_id = data.get("target_id")
    if target_id is not None:
        try:
            target_id = int(target_id)
        except (TypeError, ValueError):
            target_id = None

    if action == "move_towards" and target_id is None:
        return Command(action="wait")

    known = {"action", "duration", "target_id"}
    extra = {k: v for k, v in data.items() if k not in known}
    return Command(action=action, duration=duration, target_id=target_id, params=extra)


def parse_command(text: str) -> Command:
    """从 LLM 输出里解析出 Command；任何异常都兜底为 wait。"""
    raw = _extract_json(text or "")
    if raw is None:
        return Command(action="wait")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return Command(action="wait")
    return validate_command(data)
