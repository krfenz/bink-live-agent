"""皇室战争适配层：感知(perception) / 状态契约(state_schema) / 几何(geometry) /
行为模型(game_agent) / 执行器 / 兼容旧视觉(vision)。"""

from game.games.clash_royale import constants, geometry, perception, state_schema
from game.games.clash_royale.agent import build_clash_royale_controller
from game.games.clash_royale.events import detect_cr_events, detect_cr_match_end
from game.games.clash_royale.executor import CRWindowConfig, ClashRoyaleExecutor
from game.games.clash_royale.game_agent import (
    DEFAULT_PATTERNS,
    BehaviorModel,
    BehaviorPattern,
    GameAgent,
)
from game.games.clash_royale.phase_fsm import build_phase_fsm
from game.games.clash_royale.schema import CARD_ROLES, normalize, resolve_tactic, role_of
from game.games.clash_royale.perception import ManualStateExtractor

__all__ = [
    "constants",
    "geometry",
    "perception",
    "state_schema",
    "build_clash_royale_controller",
    "DEFAULT_PATTERNS",
    "BehaviorModel",
    "BehaviorPattern",
    "GameAgent",
    "detect_cr_events",
    "detect_cr_match_end",
    "build_phase_fsm",
    "CRWindowConfig",
    "ClashRoyaleExecutor",
    "CARD_ROLES",
    "normalize",
    "resolve_tactic",
    "role_of",
    "ManualStateExtractor",
]
