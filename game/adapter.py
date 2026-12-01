"""单个游戏的适配器（配置/提示词补充）。

动作集是全局受限白名单；适配器只负责补一句游戏相关的背景提示，
以及标记该游戏优先用哪种执行方式（插件 / 按键兜底）。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GameAdapter:
    name: str = "default"
    extra_prompt: str = ""          # 追加到规划系统提示词里的游戏背景
    prefer_plugin: bool = True      # True=优先用游戏插件 API 执行
    notes: str = ""
