"""游戏主控制器：状态 -> 变化过滤 -> 规划 -> 执行（+ 事件 -> 吐槽）。

数据流（不碰图片）：

    StateExtractor -> GameState(JSON) -> StateChangeFilter -> Planner(受限指令) -> Executor
                                     \\-> detect_events -> CommentaryEngine(独立线程)

性能与故障隔离：
* 状态没变化就不调用 LLM；
* 插件断连（超时无状态）→ 暂停决策，不疯狂调用 LLM；
* 吐槽在独立线程，不阻塞决策；
* 执行结果通过插件 ack 回收，写入指标。
"""

from __future__ import annotations

import threading
import time
from typing import Callable

from loguru import logger

from game.action_set import Command
from game.commentary import CommentaryEngine
from game.estop import EmergencyStop
from game.events import detect_events
from game.executor import CommandExecutor
from game.metrics import GameMetrics
from game.planner import Planner
from game.state import GameState, StateChangeFilter, StateExtractor
from mind.command import commands as _default_commands


class GameController:
    def __init__(
        self,
        extractor: StateExtractor,
        planner: Planner,
        executor: CommandExecutor,
        commentary: CommentaryEngine | None = None,
        change_filter: StateChangeFilter | None = None,
        metrics: GameMetrics | None = None,
        memory=None,
        goals=None,
        tick_interval: float = 0.25,
        max_actions: int = 0,
        estop_hotkey: str = "",
        event_detector=None,
        outcome=None,
        match_end_detector=None,
        result_inferrer=None,
        ops=None,
        play_memory=None,
        battle_learner=None,
        lessons=None,
        coach=None,
        commands=None,
        ui=None,
        navigator=None,
        perception=None,
        explorer=None,
        ui_skills=None,
        self_study=None,
        autonomy: bool = False,
        on_match_end: Callable[[object], None] | None = None,
        on_state: Callable[[GameState], None] | None = None,
        on_command: Callable[[Command], None] | None = None,
        on_event: Callable[[str], None] | None = None,
    ):
        self.extractor = extractor
        self.planner = planner
        self.executor = executor
        self.commentary = commentary
        self.change_filter = change_filter or StateChangeFilter()
        self.metrics = metrics or GameMetrics()
        self.memory = memory
        self.goals = goals
        self.event_detector = event_detector or detect_events
        self.outcome = outcome
        self.match_end_detector = match_end_detector
        self.result_inferrer = result_inferrer
        self.ops = ops
        self.play_memory = play_memory
        self.battle_learner = battle_learner
        self.lessons = lessons
        self.coach = coach
        self.commands = commands or _default_commands
        self.ui = ui
        self.navigator = navigator
        self.perception = perception
        self.explorer = explorer
        self.ui_skills = ui_skills
        self.tasks = None          # 由 agent 装配后注入（TaskRunner）
        self.commander = None      # 自然语言指挥解释器（Commander）
        #: **是否允许自主行为**（自学/探索/导航/操作/自动对战）。
        #: 默认 False = 待命模式：空闲时什么都不自己干，**只听从指挥**。
        self.autonomy = bool(autonomy)
        self.self_study = self_study
        self._on_match_end = on_match_end or (lambda r: None)
        self.tick_interval = max(0.1, float(tick_interval))
        self.max_actions = max_actions
        self._on_state = on_state or (lambda s: None)
        self._on_command = on_command or (lambda c: None)
        self._on_event = on_event or (lambda m: None)

        self._stop = threading.Event()
        self._stop.set()
        self._thread: threading.Thread | None = None
        self._estop = EmergencyStop(estop_hotkey, on_stop=self.stop) if estop_hotkey else None
        self.status = "未启动"
        self.actions = 0
        self._prev: GameState | None = None
        self._prev_screen = ""
        self._last_ack_id = ""
        self._last_start_try = 0.0

    @property
    def running(self) -> bool:
        return not self._stop.is_set()

    def start(self) -> None:
        if not self._stop.is_set():
            return
        self._stop.clear()
        if self.commentary is not None:
            self.commentary.start()
        if self._estop is not None:
            self._estop.start()
        if self.perception is not None:
            self.perception.start()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="GameController")
        self._thread.start()
        self.status = "运行中"
        logger.info("[游戏] 控制器已启动（结构化状态 -> 受限指令）。")

    def stop(self) -> None:
        was_running = not self._stop.is_set()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self.perception is not None:
            try:
                self.perception.stop()
            except Exception:
                pass
        if self.commentary is not None:
            self.commentary.stop()
        if self._estop is not None:
            self._estop.stop()
        for obj in (self.executor, self.extractor, self.ui,
                    getattr(self.planner, "channel", None),
                    getattr(self.commentary, "channel", None) if self.commentary else None):
            try:
                if obj is not None:
                    obj.close()
            except Exception:
                pass
        self.status = "已停止"
        if was_running:
            logger.info("[游戏] 控制器已停止。")

    # --------------------------------------------------------------- 语音教学
    def can_teach(self, text: str) -> bool:
        """这句话是不是在教我怎么打（或怎么操作界面，或是在回答我的提问）。"""
        if self.ui_skills is not None:
            from game.games.clash_royale.ui_lessons import TEACH_MARKERS, parse_ui_sequence

            steps = parse_ui_sequence(text, min_steps=1)
            # 多步流程，或「带教学标记的单步基本操作」都算教 UI。
            if len(steps) >= 2 or (steps and any(m in text for m in TEACH_MARKERS)):
                return True
        if self.lessons is None:
            return False
        if self.coach is not None and self.coach.pending:
            return True
        from game.games.clash_royale.lessons import parse_lesson

        return parse_lesson(text) is not None

    def teach(self, text: str) -> str | None:
        """学一条经验/技能，返回要回的话（交给 TTS 说出来）。"""
        # 1) 教 UI 操作：解析成可复用技能（连麦教 bink 怎么点）。
        if self.ui_skills is not None:
            r = self.ui_skills.learn(text)
            if r:
                return f"好，我记住这个操作了：{' → '.join(r['steps'])}"
        # 2) 教打牌经验。
        if self.lessons is None:
            return None
        from game.games.clash_royale.lessons import CARD_ALIASES

        if self.coach is not None and self.coach.pending:
            lesson = self.coach.answer(text)
        else:
            lesson = self.lessons.learn(text)
        if lesson is None:
            return None
        name = CARD_ALIASES.get(lesson["card"], [lesson["card"]])[0]
        detail = self.lessons.describe_one(lesson["card"]).split("：", 1)[-1]
        return f"好，记住啦：{name} {detail}"

    def maybe_ask(self) -> None:
        """该提问就提问（由总控「允许主动提问」开关控制；对局中不打扰，空闲才问）。

        注意：不受 ``autonomy``（自主行为总开关）限制——主动提问是**只读**的互动，
        用户用总控里的开关单独控制，和自主点屏/探索/自动对战无关。
        """
        if self.coach is None:
            return
        in_match = self.perception is not None and self.perception.state() is not None
        self.coach.maybe_ask(in_match=in_match)

    # ------------------------------------------------------------------ 主循环
    def _loop(self) -> None:
        while not self._stop.is_set():
            self.maybe_ask()
            # **实时指挥最优先**：不管在哪个界面（大厅/收藏/对局），先把你说的做掉，
            # 免得被自主探索/操作抢占（这就是「指挥了它却乱点」的根因）。
            try:
                if self._handle_task() or self._handle_emote():
                    time.sleep(self.tick_interval)
                    continue
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[指挥] 处理失败：{e}")
            try:
                if self.perception is not None:
                    # 感知在后台线程跑，这里只取最新状态（旧帧已被覆盖丢弃）。
                    state = self.perception.state()
                else:
                    state = self.extractor.read()
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[游戏] 读取状态失败：{e}")
                state = None

            healthy = getattr(self.extractor, "healthy", True)
            if self.ui is not None:
                try:
                    self.ui.observe(getattr(self.extractor, "last_frame", None),
                                    getattr(self.extractor, "screen", ""))
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"[UI] 观察失败：{e}")
            # 结果屏出现 = 对局确实结束（比国王塔血更可靠的信号）。
            screen = getattr(self.extractor, "screen", "")
            if (screen == "result" and self._prev_screen == "in_game"
                    and self.match_end_detector is not None and self.outcome is not None):
                result = None
                if self.result_inferrer is not None:
                    try:
                        result = self.result_inferrer(self._prev)
                    except Exception:  # noqa: BLE001
                        result = None
                if result is not None:
                    self._fire_match_end(result)
            self._prev_screen = screen
            if state is None:
                if not healthy:
                    self.status = "插件断连，暂停"
                elif not self.autonomy:
                    # 待命：不自主探索/操作/自动对战；但仍会**点掉弹窗/结算**回到正常界面，
                    # 否则卡在奖励/结算页连指挥都下不了。
                    if self.ops is not None:
                        try:
                            self.ops.dismiss_popup(getattr(self.extractor, "last_frame", None))
                        except Exception:
                            pass
                    self.status = "待命（只听从指挥）"
                elif self.self_study is not None and self.self_study.step(
                        getattr(self.extractor, "screen", ""),
                        getattr(self.extractor, "last_frame", None)):
                    self.status = f"自学：{self.self_study.summary()}"
                elif self.explorer is not None and self.explorer.step(
                        getattr(self.extractor, "last_frame", None),
                        getattr(self.extractor, "screen", "")):
                    s = self.ui.summary() if self.ui is not None else {}
                    self.status = (f"探索：{self.explorer.summary()}"
                                   f"（屏{s.get('screens', 0)}/边{s.get('edges', 0)}）")
                elif self.navigator is not None and self.navigator.should_take_over(
                        getattr(self.extractor, "screen", "")):
                    # 认不出的界面：先按图寻路 / 安全探索 / 卡住就开口问。
                    self.navigator.step(getattr(self.extractor, "screen", ""),
                                        getattr(self.extractor, "last_frame", None))
                    s = self.ui.summary() if self.ui is not None else {}
                    self.status = (f"导航：{self.navigator.status}"
                                   f"（屏{s.get('screens', 0)}/边{s.get('edges', 0)}）")
                elif self.ops is not None:
                    # 基本操作状态机（肌肉记忆）：会用固定坐标；没学会的按钮顺便识图学习。
                    self.ops.update(
                        getattr(self.extractor, "screen", "unknown"),
                        getattr(self.extractor, "last_frame", None),
                    )
                    self.status = f"操作：{self.ops.state}"
                elif getattr(self.extractor, "screen", "") == "lobby" and hasattr(self.executor, "start_match"):
                    now = time.time()
                    if now - self._last_start_try >= 8.0:
                        self._last_start_try = now
                        self.status = "大厅：自动点对战"
                        logger.info("[游戏] 检测到大厅，自动点「对战」。")
                        try:
                            self.executor.start_match()
                            self._on_event("auto_start")
                        except Exception as e:  # noqa: BLE001
                            logger.warning(f"[游戏] 自动点对战失败：{e}")
                time.sleep(self.tick_interval)
                continue
            self.status = "运行中"
            if self.ops is not None:
                self.ops.in_match()

            self._handle_state(state)
            time.sleep(self.tick_interval)

    def _fire_match_end(self, result) -> None:
        """统一的对局结束处理：记录结果 + 通知 ops/自我 + 事件。"""
        if result is None:
            return
        if self.outcome is not None:
            try:
                self.outcome.record(result)
            except Exception:  # noqa: BLE001
                pass
        try:
            winrate = self.outcome.stats().get("winrate") if self.outcome else None
        except Exception:
            winrate = None
        logger.info(f"[游戏] 对局结束：{result.result} | 胜率 {winrate}")
        self._on_event(f"match_end:{result.result}")
        if self.ops is not None:
            self.ops.on_match_end()
        try:
            self._on_match_end(result)
        except Exception:
            pass

    def _handle_state(self, state: GameState) -> None:
        self._on_state(state)
        if self.play_memory is not None and isinstance(state.raw, dict):
            hand = state.raw.get("hand")
            if hand:
                self.play_memory.note_hand(hand)
                # 对局自学：边打边收集卡面样本、认全卡组。
                if self.battle_learner is not None:
                    try:
                        self.battle_learner.observe(
                            getattr(self.extractor, "last_frame", None), hand)
                    except Exception as e:  # noqa: BLE001
                        logger.debug(f"[对战自学] 采集失败：{e}")
        if self.memory is not None:
            player = state.raw.get("player") if isinstance(state.raw, dict) else None
            if isinstance(player, dict) and player.get("pos"):
                self.memory.note_position(player["pos"])

        events = self.event_detector(self._prev, state)
        changed = self.change_filter.changed(state)
        prev = self._prev
        self._prev = state

        # 对局结束 -> 记录结果（状态级：国王塔被打掉）
        if self.match_end_detector is not None and self.outcome is not None:
            try:
                result = self.match_end_detector(prev, state)
            except Exception:
                result = None
            if result is not None:
                self._fire_match_end(result)

        # ack 闭环：插件在下一次状态里回执行结果。
        ack = state.ack
        if ack and ack.get("cmd_id") and ack.get("cmd_id") != self._last_ack_id:
            self._last_ack_id = ack.get("cmd_id", "")
            self.metrics.log_ack(ack)
            if not ack.get("ok"):
                logger.warning(f"[游戏] 指令执行失败：{ack.get('detail', '')}")

        # 事件 -> 吐槽（独立线程，不阻塞决策）。
        if events:
            self._on_event("；".join(f"{e.kind}:{e.detail}" for e in events))
            if self.commentary is not None:
                self.commentary.submit(events, state, getattr(self.planner, "last_tactic", ""))
            if self.goals is not None and any(e.kind == "kill" for e in events):
                self.goals.complete()

        # 实时指挥优先于自主决策（不受状态是否变化限制）。
        if self._handle_task():
            return
        if self._handle_emote():
            return
        if self._apply_directive(state):
            return
        if self.commands.is_stopped():
            return

        # 状态没变化就不打扰 LLM；规划器内部还有冷却/退避。
        if not changed:
            return
        command = self.planner.plan(
            state,
            force_tactic=self.commands.forced_tactic(),
            is_held=self.commands.is_held,
        )
        if command is None:
            return
        result = self.executor.execute(command)
        self.metrics.log_decision(state, command, result)
        self._on_command(command)
        self.actions += 1
        if self.max_actions and self.actions >= self.max_actions:
            logger.info("[游戏] 达到最大动作数，自动停止。")
            self._stop.set()

    # ------------------------------------------------------------- 实时指挥
    def command_nl(self, text: str) -> str | None:
        """**自然语言指挥**：LLM 结合当前界面理解并执行。

        是操作 -> 执行并返回要说的话；不是操作 -> 返回 None（交给聊天链路）。
        """
        if self.commander is None:
            return None
        in_match, hand = False, []
        try:
            if self.perception is not None:
                st = self.perception.state()
                if st is not None:
                    in_match = True
                    raw = st.raw if hasattr(st, "raw") else {}
                    hand = list((raw or {}).get("hand") or [])
        except Exception:
            pass
        return self.commander.run(text, in_match=in_match, hand=hand)

    def _handle_task(self) -> bool:
        """处理「通用指挥」（非对战）：交给任务层去导航/点击世界模型里的目标。"""
        d = self.commands.next_task()
        if d is None:
            return False
        if self.tasks is None:
            logger.info("[指挥] 现在没法做界面任务（未接入任务层）。")
            return True
        if getattr(self.extractor, "screen", "") == "in_game":
            logger.info("[指挥] 对局中，先不执行界面任务。")
            return True
        try:
            if d.tactic == "lobby":
                ok = self.tasks.goto_lobby()
            elif d.tactic == "seek":
                ok = self.tasks.seek([d.note])
            elif d.tactic == "ui_skill":
                ok = self.tasks.run_ui_skill(d.note)
            elif d.tactic == "battle":
                if self.executor is not None and hasattr(self.executor, "start_match"):
                    self.executor.start_match()
                    ok = True
                else:
                    ok = self.tasks.seek(["对战", "开始战斗"])
            elif d.tactic == "list_skills":
                sk = getattr(self.tasks, "ui_skills", None)
                names = sk.list_skills() if sk is not None else []
                summary = ("我会的操作：" + "、".join(
                    f"{n}（{'→'.join(sk.data['skills'][n].get('steps', []))}）" for n in names)
                    ) if names else "我还没学过界面操作，你教教我呗～"
                logger.info(f"[指挥-任务] {summary}")
                if self.commentary is not None:
                    self.commentary.say(summary)
                ok = True
            else:
                ok = self.tasks.run(d.tactic)
            logger.info(f"[指挥-任务] {d.tactic}({d.note}) -> {ok}")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[指挥-任务] 执行失败：{e}")
        return True

    def _handle_emote(self) -> bool:
        """处理「发表情」指挥：点表情栏选一个。"""
        if self.commands.next_emote() is None:
            return False
        if self.ops is not None:
            self.ops.emote()
        else:
            logger.info("[指挥] 现在没法发表情（不在对局/无执行器）。")
        return True

    def _apply_directive(self, state: GameState) -> bool:
        """取一条实时指挥并执行；执行了返回 True（跳过本轮自主决策）。"""
        directive = self.commands.next_deploy()
        if directive is None:
            return False
        command = self._directive_to_command(directive, state)
        if command is None:
            return False
        try:
            result = self.executor.execute(command)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[指挥] 执行失败：{e}")
            return True
        self.metrics.log_decision(state, command, result)
        self._on_command(command)
        self.actions += 1
        logger.info(f"[指挥] 执行：{command.describe()}")
        return True

    def _directive_to_command(self, directive, state: GameState) -> Command | None:
        raw = state.raw if isinstance(state.raw, dict) else {}
        hand = list(raw.get("hand") or [])
        card = directive.card
        if not card:
            return None
        # 只在「手牌里有认出的牌、且都不含该牌」时才忽略；手牌全未知则**尽力而为**照做
        # （否则识别没训好时指挥会全部失效）。
        known = [c for c in hand if c and c != "unknown"]
        if known and card not in known:
            logger.info(f"[指挥] 手里没有「{card}」，忽略这条指令。")
            return None
        slot = hand.index(card) if card in hand else 0
        x = directive.x
        if x is None:
            x = 0.20 if directive.lane == "left" else 0.80 if directive.lane == "right" else 0.5
        y = directive.y if directive.y is not None else 0.56
        return Command(action="deploy",
                       params={"card": card, "slot": slot, "x": round(float(x), 3),
                               "y": round(float(y), 3), "tactic": "user"})
