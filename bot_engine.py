"""
bink.bot_engine —— 与界面无关的机器人内核。

把「对话 + 语音 + B 站弹幕 + 主动交流」这套逻辑从 bot.py 里抽出来，
通过回调把结果抛给调用方（命令行或可视化总控），两边共用同一份实现。

用法：
    engine = BotEngine(config, on_reply=..., on_event=..., on_log=..., on_speak=...)
    engine.start()
    engine.submit("你好")          # 手动输入
    engine.stop()
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Callable

from loguru import logger
from bink.data.pipeline.llm import Conversation, LLMQuery, RoleEnum

from bot_config import BotConfig
from common.concurrent.async_runner import AsyncRunner
from common.sysinfo import cleanup_temp_dir
from embedder import get_embedder
from ears import build_ears
from game.factory import build_controller as build_game_controller
from hub import PipelineHub
from memory import MemoryStore
from mind.command import commands as command_channel
from mind.inquiry import InquiryManager
from mind.intent import describe_directive, is_teaching_phrase, parse_command, parse_task_command


def _noop(*_args, **_kwargs):
    return None


#: 判断一句话是否在聊游戏（用于记忆检索分域加权）。
_GAME_HINTS = ("野猪", "滚木", "圣水", "卡牌", "下牌", "出牌", "对局", "皇室",
               "防守", "进攻", "法术", "骷髅", "加农炮", "冰精灵", "烟花",
               "地震", "狂战", "桥头", "塔", "卡组")


def build_system_prompt(config: BotConfig, soul=None, world=None) -> str:
    """把「自我」和「真实能力」拼成系统提示词。

    有自我模型（``soul``）时，人设由 :meth:`soul.render_prompt` 现渲染（会带上当前
    技能/情绪/目标/自我事实）；否则退回静态 ``character.persona``。能力说明按实际
    启用的功能补上，让回答与事实一致。
    """
    if soul is not None:
        try:
            base = soul.render_prompt("chat")
        except Exception:
            base = (config.character.persona or "").strip()
    else:
        base = (config.character.persona or "").strip()
    caps: list[str] = ["能和观众聊天，并监听、回复 B 站直播间弹幕"]

    game = config.game
    cr = config.clash_royale
    if game.enable:
        caps.append("能看手机/游戏画面（视觉识别：认手牌、读圣水、认场上单位）")
        can_control = (
            cr.executor == "adb" and not cr.dry_run and not game.dry_run
        )
        if can_control:
            caps.append("能通过 adb 直接操控手机（点击、拖拽放牌）")
        elif cr.executor == "adb":
            caps.append("已接入 adb 手机控制，但目前是「只看不打」的干跑模式")
        caps.append("能自己打皇室战争（参考 StARformer 学习策略出牌）")
        if getattr(cr, "llm_fallback", False):
            caps.append("策略拿不准时能问 LLM 兜底选战术")
        caps.append("能听懂主播的实时指挥（例如「下野猪左路」「别放滚木」「防守」「停手」）")
        caps.append("能从主播的话里学打牌经验（例如「野猪下左路桥头」「滚木留着别放」），也会主动提问")
    if config.ears.enable:
        caps.append("有麦克风，能把主播说的话转成文字（本地 Whisper）")
    if config.voice.enable:
        voice = "edge-tts"
        if config.voice.rvc.enable:
            voice += " + RVC 变声"
        caps.append(f"能用语音说话（{voice}）")
    if config.memory.enable:
        caps.append("有长期记忆，会记住聊过的事和教过的经验")

    lines = "\n".join(f"- {c}" for c in caps)
    guide = (
        "\n\n你的真实能力如下（被问到「你能做什么 / 能操控手机吗 / 会打游戏吗」这类问题时，"
        "请据此如实回答，不要说自己只能聊天）：\n"
        f"{lines}\n"
        "涉及操作手机/打游戏时，说明需要主播授权，或由主播直接用文字/语音下指令、做语音教学。"
        "不要编造清单以外、你其实做不到的能力（例如打电话、发消息、安装 App、控制其他 App）。"
    )
    # 游戏常识：让 bink 真的「懂」皇室战争（规则/觉醒/英雄/精英）+ 世界模型（游戏怎么运作）。
    if config.game.enable:
        try:
            from game.games.clash_royale import knowledge

            guide += "\n\n" + knowledge.rules_brief(500)
        except Exception:
            pass
        try:
            from game.games.clash_royale.model import WorldModel

            # 用**活的世界模型**（学到的东西能进对话），没有才新建。
            w = world if world is not None else WorldModel()
            guide += "\n\n" + w.context(10)
        except Exception:
            pass
    return base + guide


class BotEngine:
    """机器人内核：单线程串行处理对话，语音/弹幕/主动交流在后台线程。"""

    def __init__(
        self,
        config: BotConfig,
        on_reply: Callable[[str, str, str | None], None] | None = None,
        on_event: Callable[[str, str], None] | None = None,
        on_log: Callable[[str], None] | None = None,
        on_speak: Callable[[str], None] | None = None,
        on_delta: Callable[[str], None] | None = None,
    ):
        self.config = config
        self.hub = PipelineHub(config)

        self._on_reply = on_reply or _noop
        self._on_event = on_event or _noop
        self._on_log = on_log or _noop
        self._on_speak = on_speak or _noop
        self._on_delta = on_delta

        self._queue: queue.Queue = queue.Queue(maxsize=256)
        self._speech_q: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._stop_event.set()  # 初始为「已停止」
        self._threads: list[threading.Thread] = []
        self._danmaku_future = None
        self._danmaku_monitor = None

        # 自我模型：人格/记忆/游戏共享的「我」；渲染系统提示词（轻量、带缓存）。
        self.soul = None
        try:
            from soul import SelfModel

            self.soul = SelfModel(name=config.persona or config.character.bot_name)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"自我模型初始化失败（回退静态人设）：{e}")

        self._history = [Conversation(role=RoleEnum.system, content=build_system_prompt(config, self.soul))]
        self._last_activity = time.time()

        self._speak_impl: Callable[[str], object] | None = None
        self._rvc_worker = None
        self._rvc_lock = threading.Lock()
        # 通用提问通道：任何子系统都能让 bink 开口问，回答可来自语音或打字。
        self.inquiry = InquiryManager(on_ask=lambda q: self.speak_text(q))
        self.voice_status = "未启用" if not config.voice.enable else "准备中…"
        self.danmaku_status = "未启用" if not config.live_stream.bilibili.enable else "未连接"
        self.last_error: str | None = None

        self.memory: MemoryStore | None = None
        self._init_memory()

        self.ears = None
        self.game = None

    def _init_memory(self) -> None:
        """初始化记忆库（__init__ 和每次 start 都调用，支持停止后重启）。"""
        if not self.config.memory.enable or self.memory is not None:
            return
        try:
            embedder = get_embedder(
                self.config.embedder.name,
                model_name=self.config.embedder.model,
                cache_dir=self.config.embedder.cache_dir,
            )
            self.memory = MemoryStore(self.config.memory.path,
                                      namespace=self.config.memory.namespace,
                                      embedder=embedder)
        except Exception as e:  # noqa: BLE001
            self.memory = None
            logger.warning(f"记忆库初始化失败：{e}")

    def _enqueue(self, item) -> None:
        """有界入队：满了丢最旧的，避免弹幕洪峰把内存顶爆。"""
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(item)
            except Exception:
                pass

    # ------------------------------------------------------------------ 基础
    @property
    def running(self) -> bool:
        return not self._stop_event.is_set()

    def available(self) -> list[str]:
        return self.hub.available()

    def clear_memory(self):
        """清空当前人格命名空间下的记忆。"""
        if self.memory is not None:
            self.memory.clear()
            self.log("记忆已清空。")

    def memory_count(self) -> int:
        try:
            return self.memory.count() if self.memory is not None else 0
        except Exception:
            return 0

    def log(self, message: str):
        logger.info(message)
        try:
            self._on_log(message)
        except Exception:
            pass

    def event(self, kind: str, message: str):
        try:
            self._on_event(kind, message)
        except Exception:
            pass

    # ------------------------------------------------------------------ 语音
    def _prepare_voice(self):
        """在后台线程里初始化语音（RVC 首次加载较慢，避免卡住界面）。"""
        cfg = self.config.voice
        if not cfg.enable:
            self.voice_status = "未启用"
            return
        if self._stop_event.is_set():
            return
        try:
            from voice import synthesize  # noqa: F401
        except Exception as e:  # noqa: BLE001
            self.voice_status = f"edge-tts 不可用：{e}"
            self.log(self.voice_status)
            return

        voice_name = cfg.voice
        if cfg.rvc.enable:
            # 省内存：RVC 运行时（torch，常驻 ~700MB）**按需启动**——第一次要说话时才加载，
            # 空闲不再常驻。首次合成会慢几秒（在语音线程里，不卡界面）。
            rvc_cfg = cfg.rvc

            def _speak_rvc(text: str):
                from voice import synthesize

                with self._rvc_lock:
                    worker = self._rvc_worker
                    if worker is None:
                        self.voice_status = "正在加载 RVC 模型…"
                        from rvc import get_worker

                        worker = get_worker()
                        self._rvc_worker = worker
                        self.voice_status = f"edge-tts({voice_name}) + RVC({rvc_cfg.model})"
                    mp3 = synthesize(text, voice=voice_name)
                    return worker.convert(
                        mp3,
                        model=rvc_cfg.model,
                        f0_up=rvc_cfg.f0_up,
                        f0_method=rvc_cfg.f0_method,
                        index_rate=rvc_cfg.index_rate,
                    )

            self._speak_impl = _speak_rvc
            self.voice_status = f"edge-tts({voice_name}) + RVC({rvc_cfg.model})（按需加载）"
            self.log(f"语音就绪（RVC 首次说话时才加载）：{self.voice_status}")
            return

        if self._stop_event.is_set():
            return

        def _speak_edge(text: str):
            from voice import synthesize

            return synthesize(text, voice=voice_name)

        self._speak_impl = _speak_edge
        self.voice_status = f"edge-tts({voice_name})"
        self.log(f"语音就绪：{self.voice_status}")

    def _speech_loop(self):
        while not self._stop_event.is_set():
            try:
                item = self._speech_q.get(timeout=0.3)
            except queue.Empty:
                continue
            if item is None:
                return
            try:
                self._speak_text(item)
            except Exception as e:  # noqa: BLE001
                self.log(f"语音播放失败：{e}")

    def _speak_text(self, text: str):
        """按句**并行合成、顺序播放**：首句最快出声，其余边播边就绪（省延迟）。"""
        import re
        import threading

        from voice import play

        if not self._speak_impl:
            return
        parts = [p for p in re.split(r"(?<=[。！？!?；;\n])", text or "") if p.strip()]
        parts = parts or [text]
        paths: list = [None] * len(parts)

        def _prep(i: int, t: str):
            try:
                paths[i] = self._speak_impl(t)
            except Exception:
                paths[i] = None

        ths = [threading.Thread(target=_prep, args=(i, p), daemon=True)
               for i, p in enumerate(parts)]
        for t in ths:
            t.start()
        for i, t in enumerate(ths):
            t.join()
            if paths[i] is None:
                continue
            try:
                self._on_speak(str(paths[i]))
            except Exception:
                pass
            play(paths[i])

    # ------------------------------------------------------------------ 对话
    def _trim_history(self, history):
        max_n = self.config.character.max_history
        if max_n <= 0:
            return history[:1]   # max_history=0：只留系统提示
        if len(history) <= max_n + 1:
            return history
        return history[:1] + history[-max_n:]

    def _memory_domain(self, text: str) -> str | None:
        """聊游戏时给检索加权到 clash_royale 域。"""
        return "clash_royale" if any(k in (text or "") for k in _GAME_HINTS) else None

    def _build_query(self, text: str):
        """构建查询；启用记忆时注入检索结果。返回 (query, injected_msg)。

        ``injected_msg`` 只用于本次请求——绝不能被持久化进 ``self._history``，
        否则每轮都会多一条记忆消息、累积污染上下文。
        """
        history = self._history
        injected = None
        if self.memory is not None:
            ctx = self.memory.context(
                text,
                limit=self.config.memory.top_k,
                max_inject_chars=self.config.memory.max_inject_chars,
                domain=self._memory_domain(text),
            )
            if ctx:
                injected = Conversation(role=RoleEnum.system, content=ctx)
                history = [self._history[0], injected] + self._history[1:]
        return LLMQuery(text=text, history=history), injected

    def _predict(self, text: str):
        """根据是否配置了 on_delta 选择流式 / 非流式。"""
        query, injected = self._build_query(text)
        supports_stream = getattr(self.hub.llm, "supports_stream", None)
        if self._on_delta is not None and callable(supports_stream) and supports_stream():
            final = None
            prev = ""
            for pred in self.hub.llm.stream_predict(query):
                final = pred
                if pred is None or not pred.response:
                    continue
                cur = pred.response
                # 管线给的是累计文本，这里转成增量再抛给界面。
                new = cur[len(prev):] if cur.startswith(prev) else cur
                prev = cur
                if new:
                    try:
                        self._on_delta(new)
                    except Exception:
                        pass
            result = final
        else:
            result = self.hub.llm.predict(query)
        # 把注入的记忆消息从返回历史里剔除，避免被 reply() 持久化后逐轮累积。
        if injected is not None and result is not None:
            try:
                result.history = [h for h in result.history if h is not injected]
            except Exception:
                pass
        return result

    def _dispatch_command(self, text: str, source: str, username: str | None,
                          battle_only: bool = False) -> str | None:
        """实时指挥快路径：解析并下发，返回确认语；不是指挥返回 None。

        ``battle_only=True`` 时只认**对战**指令（放牌/停手/战术/表情），跳过界面任务关键词
        —— 给「LLM 指挥」让路（界面意图交给 LLM 理解，不再被写死的关键词抢先）。
        """
        directive = parse_command(text)
        if directive is None and not battle_only:
            directive = parse_task_command(text)   # 非对战：去某界面/领奖励/认卡组…
        if directive is None or getattr(self, "game", None) is None:
            return None
        command_channel.push(directive)
        ack = describe_directive(directive)
        logger.info(f"[指挥] {ack}（原话：{text}）")
        try:
            self._on_reply(ack, source, username)
        except Exception:
            pass
        if self.config.voice.enable and self._speak_impl:
            self._speech_q.put(ack)
        return ack

    def command(self, text: str) -> str | None:
        """总控面板/快捷键的实时指挥入口，返回确认语。"""
        return self._dispatch_command(text, "command", None)

    def ask(self, question: str, handler, *, kind: str = "general",
            ttl: float = 120.0, on_timeout=None):
        """通用提问入口：让 bink 开口问，回答（语音/打字）交给 handler。

        ``handler(text)`` 返回 ``False`` 表示这句话不是回答，会继续走后面的环节。
        """
        return self.inquiry.ask(question, handler, kind=kind, ttl=ttl,
                                on_timeout=on_timeout)

    def _teach_reply(self, game, text: str, source: str, username: str | None) -> bool:
        """走教学链路；学到经验返回 True，没学到返回 False（好继续走闲聊）。"""
        try:
            ack = game.teach(text)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"教学处理失败：{e}")
            ack = None
        if not ack:
            return False
        if self.memory is not None and self.config.memory.store:
            try:
                self.memory.add("user", text, source=source)
                self.memory.add("assistant", ack, source=source)
            except Exception:
                pass
        try:
            self._on_reply(ack, source, username)
        except Exception:
            pass
        if self.config.voice.enable and self._speak_impl:
            self._speech_q.put(ack)
        return True

    def reply(self, text: str, source: str = "manual", username: str | None = None):
        game = getattr(self, "game", None)
        # 指挥/教学只接受主播本人（手动输入、语音、指挥面板），弹幕不能指挥游戏。
        is_streamer = source in ("manual", "voice", "command")

        # -1) 正在等某个提问的回答：语音/打字都先交给提问方（界面求助、教学、配置确认…）。
        if source in ("manual", "voice") and self.inquiry.resolve(text):
            return None

        # 0) 游戏语音教学：优先于实时指挥，避免「野猪下左路桥头」被当成一次放牌指挥。
        if is_streamer and game is not None and hasattr(game, "can_teach") and game.can_teach(text):
            coach = getattr(game, "coach", None)
            answering = bool(coach is not None and getattr(coach, "pending", ""))
            if answering or is_teaching_phrase(text):
                if self._teach_reply(game, text, source, username):
                    return None

        # 1) 对战快路径（放牌/停手/战术/表情）：**毫秒级**，对局中不能等 LLM。
        if is_streamer and self._dispatch_command(text, source, username, battle_only=True):
            return None

        # 2) **自然语言指挥（主路径）**：LLM 结合当前界面理解并执行（不写死关键词）。
        #    是操作 -> 执行并回话；不是操作 -> 返回 None，继续往下走。
        if is_streamer and game is not None and hasattr(game, "command_nl"):
            try:
                ack = game.command_nl(text)
            except Exception as e:  # noqa: BLE001
                ack = None
                logger.warning(f"[指挥NL] 失败：{e}")
            if ack:
                logger.info(f"[指挥NL] {ack}（原话：{text}）")
                try:
                    self._on_reply(ack, source, username)
                except Exception:
                    pass
                if self.config.voice.enable and self._speak_impl:
                    self._speech_q.put(ack)
                return None

        # 3) 界面任务关键词兜底（LLM 不可用/没听懂时）。
        if is_streamer and self._dispatch_command(text, source, username):
            return None

        # 2) 其余教学口吻（如「野猪左路」这种没有动词、但明显是经验的），记下来。
        if is_streamer and game is not None and hasattr(game, "can_teach") and game.can_teach(text):
            if self._teach_reply(game, text, source, username):
                return None

        if self.hub.llm is None:
            self.last_error = "LLM 管线未启用"
            self.log("[错误] LLM 管线未启用")
            return None
        try:
            prediction = self._predict(text)
        except Exception as e:  # noqa: BLE001
            self.last_error = f"{type(e).__name__}: {e}"
            self.log(f"[错误] LLM 调用失败：{self.last_error}")
            return None
        if prediction is None:
            return None

        self._history = self._trim_history(prediction.history)
        self._last_activity = time.time()
        self.last_error = None

        if self.memory is not None and self.config.memory.store:
            try:
                if source in ("manual", "danmaku", "voice"):
                    self.memory.add("user", text, source=source)
                if prediction.response:
                    self.memory.add("assistant", prediction.response, source=source)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"写入记忆失败：{e}")

        try:
            self._on_reply(prediction.response, source, username)
        except Exception:
            pass

        if self.config.voice.enable and self._speak_impl and prediction.response:
            self._speech_q.put(prediction.response)
        return prediction

    def submit(self, text: str, source: str = "manual", username: str | None = None):
        """把一条输入放进队列，由后台调度线程串行处理。"""
        text = (text or "").strip()
        if text:
            self._enqueue((source, username, text))

    def _dispatcher(self):
        while not self._stop_event.is_set():
            try:
                kind, username, content = self._queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if kind == "danmaku":
                text = f"你收到了一条弹幕，观众“{username}”说：{content}"
            else:
                text = content
            self.reply(text, source=kind, username=username)

    # --------------------------------------------------------------- B 站弹幕
    def _start_danmaku(self):
        cfg = self.config.live_stream.bilibili
        if not cfg.enable:
            return
        if not cfg.room_id or cfg.room_id <= 0:
            self.danmaku_status = "未配置有效 room_id"
            self.log("[弹幕] 未配置有效的 room_id，已跳过。")
            return
        # 复用全局后台事件循环，避免每个功能各起一套 asyncio.run。
        try:
            self._danmaku_future = AsyncRunner.instance().submit(self._danmaku_loop(cfg))
        except Exception as e:  # noqa: BLE001
            self.danmaku_status = f"启动失败：{e}"
            self.log(f"B 站弹幕启动失败：{e}")

    async def _danmaku_loop(self, cfg):
        from bilibili_api import Credential
        from bilibili_api.live import LiveDanmaku

        credential = Credential(
            sessdata=cfg.credential.sessdata or None,
            bili_jct=cfg.credential.bili_jct or None,
            buvid3=cfg.credential.buvid3 or None,
        )
        monitor = LiveDanmaku(cfg.room_id, credential=credential)
        self._danmaku_monitor = monitor

        @monitor.on("VERIFICATION_SUCCESSFUL")
        def on_connect(_):
            self.danmaku_status = f"已连接：{cfg.room_id}"
            self.log(f"[弹幕] 已连接 B 站直播间：{cfg.room_id}")
            self.event("danmaku_connect", str(cfg.room_id))

        @monitor.on("DANMU_MSG")
        async def on_danmaku(event):
            info = event["data"]["info"]
            username = info[2][1]
            content = info[1]
            self.event("danmaku", f"{username}: {content}")
            self._enqueue(("danmaku", username, content))

        @monitor.on("DISCONNECT")
        async def on_disconnect(event=None):
            self.danmaku_status = "已断开"
            self.log("[弹幕] 与 B 站服务器断开连接。")
            self.event("danmaku_disconnect", "")

        @monitor.on("TIMEOUT")
        async def on_timeout(event=None):
            self.danmaku_status = "已断开"
            self.log("[弹幕] 与 B 站服务器连接超时。")
            self.event("danmaku_disconnect", "")

        try:
            await monitor.connect()
        except Exception as e:  # noqa: BLE001
            if not self._stop_event.is_set():
                self.danmaku_status = f"连接失败：{e}"
                self.log(f"B 站弹幕连接失败：{e}")

    # --------------------------------------------------------------- 主动交流
    def _start_proactive(self):
        cfg = self.config.proactive
        if not cfg.enable:
            return
        # 待命模式（只听从指挥）不主动搭话。
        if not getattr(self.config.clash_royale, "autonomy", False):
            self.log("待命模式：不主动搭话（想开就设 clash_royale.autonomy: true）。")
            return

        def loop():
            while not self._stop_event.is_set():
                time.sleep(1)
                # 主动说什么、隔多久，由「自我」的目标/情绪决定。
                interval, prompt = cfg.interval, cfg.prompt
                if self.soul is not None:
                    try:
                        hint = self.soul.proactive_hint()
                        prompt = hint.get("prompt") or prompt
                        interval = max(30.0, cfg.interval * float(hint.get("interval_scale", 1.0)))
                    except Exception:
                        pass
                if time.time() - self._last_activity >= interval:
                    self._last_activity = time.time()
                    self.event("proactive", prompt)
                    self._enqueue(("proactive", None, prompt))

        t = threading.Thread(target=loop, daemon=True, name="ProactiveThread")
        t.start()
        self._threads.append(t)

    # ------------------------------------------------------------------ 生命周期
    def start(self):
        if not self._stop_event.is_set():
            return
        self._stop_event.clear()
        self._last_activity = time.time()
        self._speak_impl = None          # 上一轮可能指向已关闭的 RVC worker
        self._init_memory()              # 停止时被置空，重启要重新初始化

        try:
            n = cleanup_temp_dir()
            if n:
                logger.info(f"[维护] 已清理 {n} 个过期临时音频。")
        except Exception:
            pass

        for target, name in (
            (self._dispatcher, "BotDispatcher"),
            (self._speech_loop, "BotSpeech"),
            (self._prepare_voice, "BotVoiceInit"),
        ):
            t = threading.Thread(target=target, daemon=True, name=name)
            t.start()
            self._threads.append(t)

        self._start_danmaku()
        self._start_proactive()
        self._start_optional()
        # 用**活的世界模型**刷新系统提示：让它学到的（卡组/界面/目标）真的进对话。
        try:
            live = getattr(getattr(self, "game", None), "model", None)
            if live is not None and self._history:
                self._history[0] = Conversation(
                    role=RoleEnum.system,
                    content=build_system_prompt(self.config, self.soul, world=live))
                logger.info("[内核] 系统提示已注入活的世界模型。")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[内核] 注入世界模型失败：{e}")
        self.log("机器人内核已启动。")

    def _start_optional(self):
        """启动可选能力（耳朵 / 游戏 Agent），失败不影响主流程。"""
        if self.config.ears.enable:
            try:
                self.ears = build_ears(
                    self.config.ears, self.hub,
                    on_transcript=lambda t: self.submit(t, source="voice"),
                )
                self.ears.start()
                self.log(f"耳朵已启动（{self.config.ears.vad} VAD）。")
            except Exception as e:  # noqa: BLE001
                self.ears = None
                self.log(f"耳朵启动失败：{e}")

        if self.config.game.enable:
            try:
                self.game = build_game_controller(
                    self.config, self.hub,
                    on_command=lambda c: self.event("game_command", c.describe()),
                    on_event=lambda m: self.event("game_event", m),
                    on_comment=self.speak_text,
                    on_ask=self.ask,
                    memory=self.memory,
                    soul=self.soul,
                )
                self.game.start()
                self.log(f"游戏控制器已启动：{self.config.game.adapter}")
            except Exception as e:  # noqa: BLE001
                self.game = None
                self.log(f"游戏控制器启动失败：{e}")

    def speak_text(self, text: str):
        """让角色说一句话：走现有 TTS-RVC 链路，并回调显示。"""
        text = (text or "").strip()
        if not text:
            return
        try:
            self._on_reply(text, "commentary", None)
        except Exception:
            pass
        if self.config.voice.enable and self._speak_impl:
            self._speech_q.put(text)

    def stop(self, join_timeout: float = 2.0):
        if self._stop_event.is_set():
            return
        self._stop_event.set()
        try:
            self._speech_q.put(None)
        except Exception:
            pass

        if self._danmaku_future is not None:
            try:
                self._danmaku_future.cancel()
            except Exception:
                pass
            self._danmaku_future = None
        if self._danmaku_monitor is not None:
            try:
                AsyncRunner.instance().submit(self._danmaku_monitor.disconnect())
            except Exception:
                pass
            self._danmaku_monitor = None

        for attr in ("ears", "game"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.stop()
                except Exception:
                    pass
                setattr(self, attr, None)

        with self._rvc_lock:
            worker, self._rvc_worker = self._rvc_worker, None
        if worker is not None:
            try:
                worker.close()
            except Exception:
                pass
        self._speak_impl = None   # 语音实现已失效，重启时由 _prepare_voice 重建

        for t in self._threads:
            if t.is_alive():
                t.join(timeout=join_timeout)
        self._threads.clear()

        if self.memory is not None:
            try:
                self.memory.close()
            except Exception:
                pass
            self.memory = None
        # 收播：反思沉淀自我事实，落盘自我状态。
        if self.soul is not None:
            try:
                self.soul.maybe_reflect(force=True)
                self.soul.state.save(force=True)
            except Exception:
                pass
        self.log("机器人内核已停止。")
