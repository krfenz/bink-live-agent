"""皇室战争 Agent 组装：感知(perception) + 行为模型(决策) + 执行 + 独立吐槽。

感知走 :mod:`perception`（FrameSource -> detectors -> Fusion -> StateV2，可后台线程）；
决策走 :class:`GameAgent`（声明式行为模型 + 对局信念 + 语音教学经验）。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from game.commentary import CommentaryEngine
from game.controller import GameController
from game.executor import DryRunExecutor
from game.factory import _build_channel
from game.games.clash_royale.events import (
    detect_cr_events,
    detect_cr_match_end,
    infer_match_result,
)
from game.games.clash_royale.executor import (
    AdbClashRoyaleExecutor,
    ClashRoyaleExecutor,
    CRWindowConfig,
)
from game.games.clash_royale.geometry import PERCEPTION_SIZE
from game.games.clash_royale.perception import (
    AdbSource,
    Fusion,
    ManualStateExtractor,
    PerceptionWorker,
    StreamSource,
    VisionExtractor,
    WindowSource,
    default_detectors,
)
from game.games.clash_royale.phase_fsm import build_phase_fsm
from game.metrics import GameMetrics
from game.outcome import OutcomeTracker
from game.state import StateChangeFilter

#: 认到的卡组落盘位置（DeckLabeler 写，决策层读）
DECK_PATH = Path("memory/cr_deck.json")


def _load_deck() -> list[str]:
    """真实卡组：优先读 DeckLabeler 认到的，否则用默认卡组。"""
    from .constants import DEFAULT_DECK

    try:
        if DECK_PATH.exists():
            d = json.loads(DECK_PATH.read_text(encoding="utf-8")).get("deck") or []
            if d:
                return [str(c) for c in d]
    except Exception:
        pass
    return list(DEFAULT_DECK)


_EN2ZH: dict | None = None


def _zh_card(card: str) -> str:
    """英文卡 ID -> 中文名（用于把战况说成人话）。"""
    global _EN2ZH
    if _EN2ZH is None:
        try:
            from .vision.card_names_zh import EN2ZH

            _EN2ZH = EN2ZH
        except Exception:
            _EN2ZH = {}
    return _EN2ZH.get(card, card)


_TOWER_UNITS = {"king_tower", "queen_tower", "princess_tower", "dagger_duchess_tower",
                "skeleton_king", "tower", "king_tower_bar", "tower_bar"}


def situation_text(raw: dict) -> str:
    """把当前 StateV2 说成一句口语中文战况（给 TTS 播报）。"""
    try:
        parts: list[str] = []
        el = raw.get("elixir")
        if el is not None:
            parts.append(f"圣水{int(round(float(el)))}")
        hand = [c for c in (raw.get("hand") or []) if c and c != "unknown"]
        if hand:
            parts.append("手里是" + "、".join(_zh_card(c) for c in hand))
        units = [u for u in (raw.get("units") or []) if isinstance(u, dict)]
        enemy = [u for u in units
                 if str(u.get("team", "")).lower() in ("enemy", "en", "opp")
                 and u.get("card") not in _TOWER_UNITS]
        if enemy:
            left = sum(1 for u in enemy
                       if isinstance(u.get("x"), (int, float)) and u["x"] < 0.5)
            right = len(enemy) - left
            lane = "左路" if left > right else "右路" if right > left else "两路都有"
            names = "、".join(_zh_card(u.get("card", "")) for u in enemy[:3]
                              if u.get("card") and u.get("card") != "unknown")
            tail = f"（{names}）" if names else ""
            parts.append(f"对面{lane}{len(enemy)}个单位{tail}")
        else:
            parts.append("场上暂时没威胁")
        mine = {k: v for k, v in (raw.get("towers") or {}).items()
                if k.startswith("my_") and isinstance(v, (int, float))}
        if mine:
            k = min(mine, key=lambda kk: mine[kk])
            side = "左" if "left" in k else "右" if "right" in k else ""
            parts.append(f"我{side}塔还剩{int(round(mine[k] * 100))}%血")
        return "，".join(parts) + "。"
    except Exception:
        return ""


def _lane_of(x: float) -> str:
    return "左路" if x < 0.45 else "右路" if x > 0.55 else "中路"


def _depth_of(y: float) -> str:
    if y < 0.55:
        return "对面半场"
    if y < 0.66:
        return "桥头"
    if y < 0.80:
        return "中场"
    return "家里"


#: 防御型角色（下这些牌通常是在防守）。
_DEF_ROLES = {"building", "swarm", "mini_tank", "support", "air_defense", "small_spell"}


def play_reason(raw: dict, params: dict) -> str:
    """**由实际决策+当前状态**生成一句「为什么下这张牌」（不靠 LLM 瞎编，可实时播报）。"""
    try:
        card = str(params.get("card", "") or "")
        if not card:
            return ""
        x = float(params.get("x", 0.5))
        y = float(params.get("y", 0.56))
        zh = _zh_card(card)
        lane = _lane_of(x)
        depth = _depth_of(y)
        try:
            from .constants import role_of

            role = role_of(card, None)
        except Exception:
            role = ""
        units = [u for u in (raw.get("units") or []) if isinstance(u, dict)]
        enemy = [u for u in units
                 if str(u.get("team", "")).lower() in ("enemy", "en", "opp")
                 and u.get("card") not in _TOWER_UNITS]
        el = raw.get("elixir")
        el = int(round(float(el))) if isinstance(el, (int, float)) else None

        if role in _DEF_ROLES or role in ("big_spell", "spell"):
            if enemy:
                en_lane = _lane_of(sum(u.get("x", 0.5) for u in enemy) / len(enemy))
                what = "清场" if role in ("big_spell", "spell") else "防守"
                return f"对面{en_lane}有{len(enemy)}个单位，我下{zh}{what}，放{lane}{depth}。"
            return f"先下{zh}到{lane}{depth}稳一下场面。"
        if role in ("win_condition", "tank"):
            if enemy:
                en_lane = _lane_of(sum(u.get("x", 0.5) for u in enemy) / len(enemy))
                return (f"对面在{en_lane}压，我反手把{zh}下到{lane}{depth}，"
                        f"打另一路反推。")
            if el is not None and el >= 8:
                return f"圣水够了、对面没兵，我{zh}直接{lane}{depth}发起进攻。"
            return f"场上没威胁，我{zh}下{lane}{depth}试探/推进。"
        if el is not None and el >= 9:
            return f"圣水快满了，我下{zh}到{lane}{depth}过一张，别浪费。"
        return f"我下{zh}到{lane}{depth}。"
    except Exception:
        return ""


def _build_extractor(cr, adb_client, deck=None):
    """按配置构建「感知提取器 + 可选后台线程」。

    返回 ``(extractor, worker_or_None)``。``window/stream/adb/crbot/vision`` 走新感知管线；
    ``manual`` 走 JSON 状态。``deck`` 作为手牌匹配的卡组池（手牌 ⊆ 卡组）。
    """
    src = getattr(cr, "state_source", "manual")
    dev = (cr.device_width, cr.device_height)
    interval = float(getattr(cr, "detect_interval", 0.5))

    if src in ("window", "stream", "adb", "crbot", "vision"):
        if src == "crbot":  # crbot 用哪个采集（window/adb）
            cap = getattr(cr, "capture", "window")
            src = cap if cap in ("window", "adb") else "window"
        elif src == "vision":  # 旧的 PC 窗口识别已并入 window 采集
            src = "window"
        if src == "window":
            source = WindowSource(cr.window_title, out_size=PERCEPTION_SIZE, device_size=dev)
        elif src == "stream":
            source = StreamSource(adb=adb_client, device_size=dev, out_size=PERCEPTION_SIZE,
                                  stream_scale=getattr(cr, "stream_scale", 0.5))
        else:
            source = AdbSource(adb=adb_client, out_size=PERCEPTION_SIZE, device_size=dev)

        hand_backend = "crbot" if getattr(cr, "hand_backend", "ncc") == "crbot" else "ncc"
        unit_backend = getattr(cr, "unit_backend", "crbot")
        fusion = Fusion(default_detectors(hand_backend=hand_backend, crbot=True, deck=deck,
                                          unit_backend=unit_backend))
        extractor = VisionExtractor(source, fusion, detect_interval=interval)
        # 后台线程轮询；实际识别频率由 extractor.detect_interval 控制。
        worker = PerceptionWorker(extractor, interval=max(0.02, min(0.2, interval or 0.05)))
        return extractor, worker

    return ManualStateExtractor(cr.state_path), None


def build_clash_royale_controller(bot_config, hub, on_command=None, on_state=None,
                                  on_event=None, on_comment=None, on_ask=None,
                                  memory=None, soul=None) -> GameController:
    game = bot_config.game
    cr = bot_config.clash_royale
    llm_cfg = bot_config.pipeline.llm

    # 手机端 adb 客户端（执行/截屏任一用到就建）
    adb_client = None
    if (cr.executor == "adb" or cr.state_source in ("adb", "stream")
            or (cr.state_source == "crbot" and getattr(cr, "capture", "") == "adb")):
        from game.games.clash_royale.adb import AdbClient

        adb_client = AdbClient(cr.adb_path, cr.serial)

    # 真实卡组（世界模型）：既约束手牌匹配，也供决策/循环推理。
    deck = _load_deck()
    # 感知：新管线（window/stream/adb/crbot）或旧实现（vision/manual）。
    extractor, perception_worker = _build_extractor(cr, adb_client, deck)
    if hasattr(extractor, "detect_interval") and perception_worker is None:
        extractor.detect_interval = max(0.0, float(getattr(cr, "detect_interval", 0.5)))

    # 执行方式
    from .calibration import Calibration
    from .skill_memory import PlayMemory

    cal = Calibration.load()
    cal.device = {"width": cr.device_width, "height": cr.device_height}
    plays = PlayMemory(memory=memory)
    if cr.executor == "adb" and adb_client is not None:
        executor = AdbClashRoyaleExecutor(
            adb_client, cal, drag_hold_ms=cr.drag_hold_ms,
            dry_run=cr.dry_run or game.dry_run, play_memory=plays,
        )
    elif cr.executor == "pynput":
        window = CRWindowConfig(
            left=cr.window_left, top=cr.window_top, width=cr.window_width, height=cr.window_height,
            arena=tuple(cr.arena), card_slots=[tuple(s) for s in cr.card_slots],
            drag_hold_ms=cr.drag_hold_ms, dry_run=cr.dry_run or game.dry_run,
        )
        executor = ClashRoyaleExecutor(window)
    else:
        executor = DryRunExecutor()

    # 世界模型 / 情境意识：把「游戏怎么运作」当数据，各处都能推理（对战/卡组/手牌/UI）。
    from .model import WorldModel
    from .perceptron.reward_builder import RewardBuilder
    from .sar import build_feature

    world = WorldModel(deck)
    reward = RewardBuilder()

    # 通用 UI 观察者：屏幕聚类 + 元素记忆 + 转移日志（不改变现有决策行为）。
    ui = None
    navigator = None
    ocr_explorer = None
    try:
        from ui.observer import UiObserver

        ui = UiObserver(
            adb=adb_client, calibration=cal,
            device=(cr.device_width, cr.device_height),
            dry_run=cr.dry_run or game.dry_run,
        )
        from ui.actions import Action
        from ui.explorer import OcrExplorer
        from ui.navigator import Navigator

        from . import knowledge

        def _home(key: str, screen: str):
            xy = knowledge.resolve(key, screen)
            return (f"tap:{key}", Action(type="tap", x=xy[0], y=xy[1])) if xy else None

        home = [a for a in (_home("nav_battle", "lobby"), _home("tab_deck", "deck_edit"),
                            _home("tab_collection", "deck_edit"), _home("close_x", "popup")) if a]
        navigator = Navigator(ui, ask=on_ask, home_actions=home)
        # OCR 驱动自主探索：**默认关**（写死的自主行为会抢指挥、乱点）。
        # 只有显式 `clash_royale.explore: true` 才开。
        if getattr(cr, "explore", False):
            ocr_explorer = OcrExplorer(ui, model=world)
    except Exception as e:  # noqa: BLE001
        from loguru import logger as _logger

        _logger.debug(f"[UI] 观察者初始化失败：{e}")

    # 基本操作状态机（肌肉记忆）+ 自主认卡（OCR）。界面探索由 ui/explorer.OcrExplorer 负责。
    from .ops_fsm import OpsFSM
    from .skill_memory import SkillMemory

    skills = SkillMemory(cal, memory=memory)
    # 连麦教的 UI 操作技能（数据驱动，可复用）。
    from .ui_lessons import UiSkills

    ui_skills = UiSkills()
    if ocr_explorer is not None:
        ocr_explorer.ui_skills = ui_skills   # 探索时优先复用你教的步骤
    if cr.executor == "adb":
        from .battle_learner import BattleLearner

        # 卡牌识别一律走**图像**（分类器/NCC），**不用 OCR 认卡组**：
        # OCR 读中文卡名不稳；改为「裁卡面 -> 分类器」在卡组页/对局手牌通用（尺寸无关）。
        deck_labeler = None
        ops = OpsFSM(executor, cal, skills=skills, deck_labeler=deck_labeler,
                     learn_cards=False, auto_battle=getattr(cr, "auto_battle", True))
        # 对局自学：用已学模板精修手牌。
        battle_learner = BattleLearner(deck, memory=memory)
        self_study = None
    else:
        deck_labeler = ops = battle_learner = None
        self_study = None

    # 语音教学 + 主动提问：把你现场说的话学成经验，并主动问你没教过的牌。
    from .lessons import LessonMemory, VoiceCoach

    lessons = LessonMemory(memory=memory, soul=soul)
    # 主动提问的问题由 LLM 现场生成（不写死模板）。
    coach = VoiceCoach(lessons, ask_fn=on_comment,
                       channel=_build_channel(game.commentary, llm_cfg))
    # 有通用提问通道时，问题走它：回答可来自语音/打字，且不再绑死在对局里。
    if on_ask is not None:
        coach.ask_fn = lambda q, _c=coach: on_ask(
            q, handler=lambda a, _c=_c: bool(_c.answer(a)), kind="lesson")

    fsm = build_phase_fsm() if cr.phase_fsm else None
    fallback_channel = _build_channel(game.decision, llm_cfg) if cr.llm_fallback else None

    # GameAgent：行为模型 + 对局信念 + 卡牌注册表的统一入口（不碰图片）。
    # 自定义决策树（cr.tree）仍兼容；默认走声明式行为模型。
    from .belief import BeliefState
    from .game_agent import GameAgent, _TreeModel

    model = None
    if cr.tree:
        from game.decision_tree import DecisionTree

        model = _TreeModel(DecisionTree.from_file(cr.tree))
    # 策略可插拔：有训练好的模型就用「学习策略(行为克隆)」，否则规则策略。
    from .policy import build_policy

    base_agent = GameAgent(
        deck=deck, model=model, roles=cr.roles, costs=cr.costs,
        min_interval=cr.decision_interval, fsm=fsm,
        fallback_channel=fallback_channel, lessons=lessons,
        belief=BeliefState(deck),
    )
    if getattr(cr, "collect_mode", False):
        # 采集引导：规则出牌产样本（**不参与对战决策**；对战统一走参考的学习策略）。
        from .policy import RulePolicy

        planner = RulePolicy(base_agent)
    else:
        planner = build_policy(base_agent)

    metrics = GameMetrics(game.metrics_path)
    outcome = OutcomeTracker(cr.outcome_path)

    commentary = None
    if game.commentary_enable:
        channel = _build_channel(game.commentary, llm_cfg)
        commentary = CommentaryEngine(
            channel,
            persona=(soul.render_prompt("game") if soul is not None
                     else bot_config.character.persona),
            bot_name=bot_config.character.bot_name,
            cooldown=game.commentary_cooldown,
            on_comment=on_comment,
            metrics=metrics,
        )

    _ctx: dict = {}

    def _reload_policy(_result=None):
        """训练完成后热重载策略：下次对战即用更新后的模型。"""
        ctrl = _ctx.get("controller")
        if ctrl is None or getattr(cr, "collect_mode", False):
            return
        try:
            ctrl.planner = build_policy(base_agent)
            from loguru import logger as _lg

            _lg.info(f"[巩固] 策略已热重载：{type(ctrl.planner).__name__}"
                     f"({getattr(ctrl.planner, 'kind', '')})")
        except Exception as e:  # noqa: BLE001
            from loguru import logger as _lg

            _lg.debug(f"[巩固] 策略热重载失败：{e}")

    def _on_match_end(_result):
        if fsm is not None:
            fsm.reset()
        try:
            reward.reset()
        except Exception:
            pass
        # 样本分集：每局一个 episode id（session + 递增），离线数据集据此切分。
        _last["ep"] = int(_last.get("ep", 0)) + 1
        try:
            if hasattr(planner, "reset"):
                planner.reset()
        except Exception:
            pass
        # 对局结果写进「自我」：技能/情绪/目标随之演化。
        if soul is not None:
            try:
                soul.update_match(_result)
                soul.maybe_reflect()   # 每局结束后节流反思
            except Exception as e:  # noqa: BLE001
                from loguru import logger as _logger

                _logger.debug(f"[自我] 对局结果写入失败：{e}")
        # **关闭对战结束后的自动巩固/热重载**（按"纯参考"原则）：
        # `consolidate_async` 会在结算误判时**对局中途重载策略**，清空模型历史上下文
        # （实测日志里 `已加载 StARformer` 一局出现多次）。手牌分类器改为离线手动重训。

    _last = {"raw": {}, "reward": 0.0, "reward_pending": 0.0, "ep": 0,
             "session": int(time.time())}
    #: 战况播报节流（对局中每隔一段时间说一句当前状况）。
    _narrate = {"t": 0.0, "interval": 8.0}

    def _collect_sample(command):
        """出牌时落一条训练样本 (SAR 特征, 动作, 奖励, 分集) 到 memory/train/。"""
        raw = _last.get("raw")
        if not isinstance(raw, dict) or not raw:
            return
        try:
            from .policy import collect, featurize
            from .sar import build_feature, encode_action

            p = command.params or {}
            card = p.get("card", "")
            gx = int(round(float(p.get("x", 0.5)) * 18))
            gy = int(round(float(p.get("y", 0.5)) * 32))
            hand = list(raw.get("hand") or [])
            a = encode_action(card, gx, gy, hand=hand)
            s = build_feature(raw)
            r = float(_last.get("reward_pending", 0.0) or 0.0)
            _last["reward_pending"] = 0.0
            collect({
                "x": featurize(s).tolist(), "select": a["select"],
                "gy": a["pos"][0], "gx": a["pos"][1], "delay": a["delay"],
                "r": r,
                "ts": float(time.time()),
                "ep": f"{_last['session']}-{_last['ep']}", "av": 2,
            })
        except Exception:
            pass

    def _on_state_wrap(state):
        try:
            raw = getattr(state, "raw", None) or {}
            if isinstance(raw, dict):
                hand = raw.get("hand") or []
                world.observe_hand(hand, raw.get("next_card") or "")
                # 用世界模型修正：剔除不在卡组的 + 循环补全未知槽。
                fixed = world.disambiguate_hand(hand)
                if fixed != hand:
                    raw["hand"] = fixed
                # 对战奖励（对齐 KataCR RewardBuilder，OCR 塔血）：累计到下次出牌样本（DT 的 rtg 需要）。
                r = float(reward.update(raw, getattr(extractor, "last_frame", None)) or 0.0)
                _last["reward_pending"] = float(_last.get("reward_pending", 0.0)) + r
                # 参考策略算 rtg（对齐 eval.py 的 now_rtg -= r）：挂到策略的 agent 上，
                # 由 RefTorchPolicy.plan 读取（见 policy_ref.py）。
                try:
                    base_agent.frame_reward = r
                except Exception:
                    pass
                _last["raw"] = raw
                # 战况播报：对局中每隔一段时间把当前状况说出来（走 TTS/口播）。
                if on_comment is not None:
                    now = time.time()
                    if now - _narrate["t"] >= _narrate["interval"]:
                        text = situation_text(raw)
                        if text:
                            _narrate["t"] = now
                            try:
                                on_comment(text)
                            except Exception:
                                pass
        except Exception:
            pass
        if on_state is not None:
            on_state(state)

    #: 下牌思路播报节流（每张牌最多隔 2s 说一次，避免刷屏）。
    _play_say = {"t": 0.0, "interval": 2.0}

    def _on_command_wrap(command):
        try:
            if getattr(command, "action", "") == "deploy":
                world.note_played((command.params or {}).get("card", ""))
                _collect_sample(command)
                # **实时**说出「为什么下这张牌」——用真实决策 + 当前状态生成，不是 LLM 自说自话。
                if on_comment is not None:
                    now = time.time()
                    if now - _play_say["t"] >= _play_say["interval"]:
                        txt = play_reason(_last.get("raw") or {}, command.params or {})
                        if txt:
                            _play_say["t"] = now
                            try:
                                on_comment(txt)
                            except Exception:
                                pass
        except Exception:
            pass
        if on_command is not None:
            on_command(command)

    controller = GameController(
        extractor=extractor,
        planner=planner,
        executor=executor,
        commentary=commentary,
        change_filter=StateChangeFilter(threshold=game.change_threshold),
        metrics=metrics,
        memory=None,
        goals=None,
        tick_interval=game.tick_interval,
        max_actions=game.max_actions,
        estop_hotkey=game.estop_hotkey,
        event_detector=detect_cr_events,
        outcome=outcome,
        match_end_detector=detect_cr_match_end,
        result_inferrer=infer_match_result,
        ops=ops,
        play_memory=plays,
        battle_learner=battle_learner,
        lessons=lessons,
        coach=coach,
        ui=ui,
        navigator=navigator,
        perception=perception_worker,
        explorer=ocr_explorer,
        ui_skills=ui_skills,
        self_study=self_study,
        autonomy=getattr(cr, "autonomy", False),
        on_match_end=_on_match_end,
        on_state=_on_state_wrap,
        on_command=_on_command_wrap,
        on_event=on_event,
    )
    # 世界模型 / 对战奖励 / SAR 特征契约 挂到控制器。
    controller.model = world
    controller.reward = reward
    controller.build_feature = build_feature
    _ctx["controller"] = controller
    # 预热：提前加载检测模型，避免开局第一帧慢。
    try:
        if hasattr(extractor, "warmup"):
            extractor.warmup()
        elif hasattr(extractor, "_init_detectors"):
            extractor._init_detectors()
        if hasattr(extractor, "_matcher") and extractor._matcher is None:
            extractor._read_hand  # noqa: B018 - 触发懒加载
    except Exception:
        pass
    # 玩家技能层：声明式基础操作（看卡详情/配卡/回放/部落…），供状态机/决策调用。
    try:
        from .skills import SkillRunner

        controller.skills = SkillRunner(ui, navigator) if ui is not None else None
    except Exception:
        controller.skills = None
    # 声明式任务层：用 OCR 找按钮，自主完成领奖励/发表情/看回放/学卡详情/认卡组等。
    try:
        from .tasks import TaskRunner

        controller.tasks = (TaskRunner(ui, ask=on_ask, deck_labeler=deck_labeler,
                                       model=world, ui_skills=ui_skills)
                            if ui is not None else None)
    except Exception:
        controller.tasks = None
    # 自然语言指挥解释器：你说啥，LLM 结合**当前界面**理解并执行（不写死关键词）。
    try:
        from .commander import Commander

        controller.commander = Commander(
            channel=_build_channel(game.commentary, llm_cfg),
            ui=ui, tasks=controller.tasks, world=world, executor=executor, deck=deck)
    except Exception:
        controller.commander = None

    def _apply_deck(new_deck):
        """把（新）卡组同步到**所有持有者**——学习要传播，不能各拿启动快照。"""
        d = [str(c) for c in (new_deck or []) if c]
        if not d:
            return
        targets = [world, base_agent, getattr(base_agent, "belief", None),
                   lessons, battle_learner, getattr(controller, "commander", None),
                   getattr(controller, "tasks", None)]
        for t in targets:
            if t is None:
                continue
            for attr in ("deck", "cards", "pool"):
                try:
                    if hasattr(t, attr):
                        setattr(t, attr, list(d))
                except Exception:
                    pass
        # 手牌匹配器的候选池（手牌 ⊆ 卡组）
        try:
            dets = (getattr(extractor, "_detectors", None)
                    or getattr(extractor, "detectors", None)
                    or getattr(getattr(extractor, "fusion", None), "detectors", None) or [])
            for det in dets:
                if getattr(det, "pool", None) is not None:
                    det.pool = list(d)
                m = getattr(det, "_m", None)
                if m is not None and getattr(m, "pool", None) is not None:
                    m.pool = list(d)
        except Exception:
            pass
        from loguru import logger as _lg

        _lg.info(f"[卡组] 已同步到各组件：{d}")

    controller.apply_deck = _apply_deck
    try:
        _apply_deck(deck)   # 启动即同步一次（含 lessons/commander 自带的卡组）
    except Exception:
        pass
    return controller


def start_match(controller) -> bool:
    """预热好后，点「对战」按钮开始匹配。"""
    ex = getattr(controller, "executor", None)
    if ex is not None and hasattr(ex, "start_match"):
        ex.start_match()
        return True
    return False
