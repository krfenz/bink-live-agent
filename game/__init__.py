"""bink 游戏模块（v2：状态驱动，不把图片喂给 LLM）。

数据流：

    StateExtractor(插件/YOLO) -> GameState(JSON)
        -> StateChangeFilter -> Planner(受限指令 JSON) -> CommandExecutor(游戏API)
        -> detect_events -> CommentaryEngine(独立线程) -> 现有 TTS-RVC

只定义接口与默认实现；真实游戏接入时替换 StateExtractor / CommandExecutor 即可。
协议见 `game/protocol.md`；C# 插件骨架见 `plugins/BepInEx/BinkBridge/`。
"""

from game.action_set import ALLOWED_ACTIONS, Command, build_action_prompt, parse_command
from game.adapter import GameAdapter
from game.base import ScreenSource
from game.capture import MssScreenSource, NullScreenSource
from game.commentary import CommentaryEngine
from game.controller import GameController
from game.decision_tree import DecisionTree, DecisionTreePlanner, eval_cond
from game.estop import EmergencyStop
from game.events import GameEvent, detect_events
from game.fsm import FSMState, FSMTransition, StateMachine
from game.executor import (
    ActionResult,
    CommandExecutor,
    DryRunExecutor,
    PluginCommandExecutor,
    PynputExecutor,
)
from game.game_memory import GameMemory, GoalManager
from game.llm_channel import LLMChannel, NullChannel
from game.metrics import GameMetrics
from game.outcome import MatchResult, OutcomeTracker
from game.planner import Planner
from game.simulator import ScriptedStateExtractor, demo_script
from game.state import (
    GameState,
    NullStateExtractor,
    PluginStateExtractor,
    StateChangeFilter,
    StateExtractor,
    YoloStateExtractor,
    clean_state,
)

__all__ = [
    "ALLOWED_ACTIONS",
    "Command",
    "parse_command",
    "build_action_prompt",
    "GameAdapter",
    "ScreenSource",
    "NullScreenSource",
    "MssScreenSource",
    "StateExtractor",
    "NullStateExtractor",
    "PluginStateExtractor",
    "YoloStateExtractor",
    "GameState",
    "StateChangeFilter",
    "clean_state",
    "Planner",
    "DecisionTree",
    "DecisionTreePlanner",
    "eval_cond",
    "StateMachine",
    "FSMState",
    "FSMTransition",
    "OutcomeTracker",
    "MatchResult",
    "LLMChannel",
    "NullChannel",
    "ActionResult",
    "CommandExecutor",
    "DryRunExecutor",
    "PynputExecutor",
    "PluginCommandExecutor",
    "CommentaryEngine",
    "GameEvent",
    "detect_events",
    "GameController",
    "GameMemory",
    "GoalManager",
    "GameMetrics",
    "EmergencyStop",
    "ScriptedStateExtractor",
    "demo_script",
]
