"""bink 的自我层：人格 / 记忆 / 游戏共享的同一个「我」。

* :class:`Identity` —— 静态身份内核（``personas/<name>/identity.yaml``）
* :class:`SelfState` —— 动态自我状态（技能/情绪/目标/自我事实，落盘 JSON）
* :class:`SelfModel` —— 统一入口：``render_prompt(domain)`` 现渲染提示词，
  ``update_match`` / ``note_experience`` / ``reflect`` 让「我」随经历演化。

性格由 Self 渲染，而不是 prompt 写死。
"""

from .model import Identity, SelfModel, SelfState

__all__ = ["Identity", "SelfState", "SelfModel"]
