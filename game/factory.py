"""按配置组装游戏控制器（结构化状态 -> 受限指令 -> 执行）。"""

from __future__ import annotations

from game.adapter import GameAdapter
from game.capture import MssScreenSource
from game.commentary import CommentaryEngine
from game.controller import GameController
from game.executor import CommandExecutor, DryRunExecutor, PluginCommandExecutor, PynputExecutor
from game.game_memory import GameMemory, GoalManager
from game.llm_channel import LLMChannel
from game.metrics import GameMetrics
from game.planner import Planner
from game.state import (
    NullStateExtractor,
    PluginStateExtractor,
    StateChangeFilter,
    StateExtractor,
    YoloStateExtractor,
)


def _build_channel(channel_cfg, llm_cfg) -> LLMChannel:
    """通道未单独配置时，回退到主 LLM 的地址/Key/模型。"""
    base_url = channel_cfg.base_url or llm_cfg.predict_url
    api_key = channel_cfg.api_key or (llm_cfg.api_key or "dummy")
    model = channel_cfg.model or llm_cfg.model_id
    return LLMChannel(
        base_url=base_url,
        api_key=api_key,
        model=model,
        max_tokens=channel_cfg.max_tokens,
        temperature=channel_cfg.temperature,
        timeout=channel_cfg.timeout,
    )


def _build_extractor(config) -> StateExtractor:
    source = config.state_source
    if source == "file":
        return PluginStateExtractor(mode="file", path=config.state_path,
                                    state_timeout=config.state_timeout)
    if source == "socket":
        return PluginStateExtractor(mode="socket", host=config.state_host, port=config.state_port,
                                    state_timeout=config.state_timeout)
    if source == "yolo":
        return YoloStateExtractor(source=MssScreenSource())
    return NullStateExtractor()


def _build_executor(config) -> CommandExecutor:
    if config.dry_run or config.executor == "dry":
        return DryRunExecutor()
    if config.executor == "plugin":
        return PluginCommandExecutor(mode=config.plugin_mode, path=config.plugin_path,
                                     host=config.plugin_host, port=config.plugin_port)
    return PynputExecutor()


def build_controller(bot_config, hub, on_command=None, on_state=None,
                     on_event=None, on_comment=None, on_ask=None, memory=None,
                     soul=None) -> GameController:
    game = bot_config.game
    llm_cfg = bot_config.pipeline.llm

    if getattr(game, "mode", "generic") == "clash_royale":
        from game.games.clash_royale.agent import build_clash_royale_controller

        return build_clash_royale_controller(
            bot_config, hub,
            on_command=on_command, on_state=on_state,
            on_event=on_event, on_comment=on_comment, on_ask=on_ask, memory=memory,
            soul=soul,
        )

    extractor = _build_extractor(game)
    executor = _build_executor(game)

    memory = GameMemory(game.memory_path) if game.memory_enable else None
    goals = GoalManager(game.goals_path) if game.memory_enable else None
    metrics = GameMetrics(game.metrics_path)

    decision_channel = _build_channel(game.decision, llm_cfg)
    planner = Planner(
        decision_channel,
        min_interval=game.decision_interval,
        max_history=game.planner_history,
        memory=memory,
        goals=goals,
        max_failures=game.decision_max_failures,
        backoff=game.decision_backoff,
        metrics=metrics,
    )

    commentary = None
    if game.commentary_enable:
        commentary_channel = _build_channel(game.commentary, llm_cfg)
        commentary = CommentaryEngine(
            commentary_channel,
            persona=bot_config.character.persona,
            bot_name=bot_config.character.bot_name,
            cooldown=game.commentary_cooldown,
            on_comment=on_comment,
            metrics=metrics,
        )

    return GameController(
        extractor=extractor,
        planner=planner,
        executor=executor,
        commentary=commentary,
        change_filter=StateChangeFilter(threshold=game.change_threshold),
        metrics=metrics,
        memory=memory,
        goals=goals,
        tick_interval=game.tick_interval,
        max_actions=game.max_actions,
        estop_hotkey=game.estop_hotkey,
        on_state=on_state,
        on_command=on_command,
        on_event=on_event,
    )


def build_adapter(config) -> GameAdapter:
    return GameAdapter(name=config.adapter)
