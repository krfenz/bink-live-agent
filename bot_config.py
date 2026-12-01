"""
bink 机器人配置：在管线配置之外，增加角色、语音、主动交流、直播弹幕等设置。
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from pipeline.base.config import PipelineConfig


class CharacterConfig(BaseModel):
    bot_name: str = Field(default="bink", description="机器人名字。")
    persona: str = Field(
        default=(
            "你是一个活泼、可爱的 AI 虚拟主播，名字叫 bink，正在直播。"
            "你会用简短、口语化的中文和观众聊天，回答要自然、有感情，每次回复控制在两三句话以内。"
        ),
        description="角色人设（系统提示词）。",
    )
    max_history: int = Field(default=20, description="最多保留的历史消息条数（不含系统提示）。")


class RvcConfig(BaseModel):
    enable: bool = Field(default=False, description="是否用 RVC 把语音转换成目标音色。")
    model: str = Field(default="deng.pth", description="RVC 模型文件名（位于 RVC 的 assets/weights）。")
    f0_up: int = Field(default=0, description="变调：男转女 +12，女转男 -12。")
    f0_method: str = Field(default="rmvpe", description="音高提取：rmvpe/fcpe/harvest/pm。")
    index_rate: float = Field(default=0.75, description="索引混合比例 0~1。")


class VoiceConfig(BaseModel):
    enable: bool = Field(default=False, description="是否朗读回复。")
    voice: str = Field(default="zh-CN-XiaoxiaoNeural", description="edge-tts 音色。")
    rvc: RvcConfig = Field(default_factory=RvcConfig,
                           description="RVC 变声设置（可选）。")


class ProactiveConfig(BaseModel):
    enable: bool = Field(default=False, description="是否开启主动交流。")
    interval: int = Field(default=120, description="空闲多少秒后主动说一句。")
    prompt: str = Field(
        default="（直播间现在比较安静，主动找观众聊一句吧，可以分享心情、吐槽或问个问题）",
        description="触发主动交流时发送给模型的提示。",
    )


class BilibiliCredential(BaseModel):
    sessdata: str = Field(default="", description="B 站 Cookie 中的 SESSDATA。")
    bili_jct: str = Field(default="", description="B 站 Cookie 中的 bili_jct。")
    buvid3: str = Field(default="", description="B 站 Cookie 中的 buvid3。")


class BilibiliConfig(BaseModel):
    enable: bool = Field(default=False, description="是否监听 B 站直播间弹幕。")
    room_id: int = Field(default=0, description="直播间房间号（必须为正整数）。")
    credential: BilibiliCredential = Field(default_factory=BilibiliCredential,
                                           description="B 站登录凭据，匿名可留空。")


class LiveStreamConfig(BaseModel):
    bilibili: BilibiliConfig = Field(default_factory=BilibiliConfig)


class MemoryConfig(BaseModel):
    enable: bool = Field(default=True, description="是否启用记忆库（SQLite）。")
    store: bool = Field(default=True, description="是否把对话写入记忆库。")
    path: str = Field(default="memory/bink_memory.db", description="记忆库文件路径。")
    namespace: str = Field(default="bink", description="记忆命名空间（按人格隔离）。")
    top_k: int = Field(default=4, description="每轮检索注入的历史条数。")
    max_inject_chars: int = Field(default=1200, description="注入上下文的最大字符数。")


class EmbedderConfig(BaseModel):
    name: str = Field(default="null", description="嵌入器：null（关键词检索）/ fastembed（语义检索）。")
    model: str = Field(default="BAAI/bge-small-zh-v1.5", description="fastembed 使用的模型名。")
    cache_dir: str = Field(default=".models", description="嵌入模型缓存目录（放项目内，别塞 C 盘）。")


class EarsConfig(BaseModel):
    enable: bool = Field(default=False, description="是否启用麦克风（耳朵）。")
    sample_rate: int = Field(default=16000, description="采样率。")
    device: str = Field(default="", description="麦克风设备：名称片段或索引；留空用系统默认。")
    vad: str = Field(default="energy", description="VAD 类型：energy / webrtc。")
    silence_ms: int = Field(default=700, description="判定一句话结束的静音时长（毫秒）。")
    max_utterance_s: float = Field(default=15.0, description="单句最长时长（秒）。")


class GameChannelConfig(BaseModel):
    """一条独立 LLM 通道（决策 / 吐槽各一条）。"""

    base_url: str = Field(default="", description="OpenAI 兼容地址；留空回退到主 LLM。")
    api_key: str = Field(default="", description="留空回退到主 LLM。")
    model: str = Field(default="", description="模型名；留空回退到主 LLM。")
    max_tokens: int = Field(default=256, description="最大输出 token（决策 256，吐槽 512）。")
    temperature: float = Field(default=0.2, description="采样温度。")
    timeout: float = Field(default=60.0, description="请求超时（秒）。")


class GameConfig(BaseModel):
    enable: bool = Field(default=False, description="是否启用游戏控制器。")
    mode: str = Field(default="generic", description="generic（通用 LLM/树） / clash_royale（皇室战争）。")
    adapter: str = Field(default="default", description="游戏适配器名。")
    dry_run: bool = Field(default=True, description="只观察不操作（安全默认）。")
    tick_interval: float = Field(default=0.25, description="主循环 tick 间隔（秒）。")
    decision_interval: float = Field(default=3.0, description="决策最小间隔（秒，硬下限 2）。")
    planner_history: int = Field(default=4, description="规划器保留的历史轮数（3-5）。")
    max_actions: int = Field(default=0, description="执行 N 个动作后自动停；0=不限。")
    change_threshold: float = Field(default=0.0, description="状态变化阈值，过滤微小抖动。")

    # ---- 状态来源 ----
    state_source: str = Field(default="null", description="null / file / socket / yolo。")
    state_path: str = Field(default="", description="file 模式的 JSON 路径。")
    state_host: str = Field(default="127.0.0.1", description="socket 模式监听地址。")
    state_port: int = Field(default=0, description="socket 模式监听端口。")
    state_timeout: float = Field(default=3.0, description="多久收不到状态判定为断连（秒）。")

    # ---- 指令执行 ----
    executor: str = Field(default="dry", description="dry / plugin / pynput。")
    plugin_mode: str = Field(default="file", description="plugin 执行：file / socket。")
    plugin_path: str = Field(default="", description="plugin file 模式的命令文件路径。")
    plugin_host: str = Field(default="127.0.0.1", description="plugin socket 模式地址。")
    plugin_port: int = Field(default=0, description="plugin socket 模式端口。")

    # ---- 记忆 / 目标 / 指标 / 急停 ----
    memory_enable: bool = Field(default=True, description="是否启用游戏记忆(JSON)与目标池。")
    memory_path: str = Field(default="memory/game_memory.json", description="游戏记忆存档路径。")
    goals_path: str = Field(default="memory/game_goals.json", description="目标池存档路径。")
    metrics_path: str = Field(default="memory/game_metrics.jsonl", description="决策/吐槽落盘路径。")
    decision_max_failures: int = Field(default=3, description="决策连续失败多少次后暂停。")
    decision_backoff: float = Field(default=15.0, description="决策暂停时长（秒）。")
    estop_hotkey: str = Field(default="f12", description="全局急停热键，留空关闭。")

    # ---- 两条独立通道 ----
    decision: GameChannelConfig = Field(default_factory=lambda: GameChannelConfig(max_tokens=256),
                                        description="决策通道（低频、短输出）。")
    commentary_enable: bool = Field(default=True, description="是否启用事件触发吐槽。")
    commentary_cooldown: float = Field(default=6.0, description="吐槽最小间隔（秒，硬下限 5）。")
    commentary: GameChannelConfig = Field(default_factory=lambda: GameChannelConfig(max_tokens=512),
                                          description="吐槽通道（事件触发、独立冷却）。")


class ClashRoyaleConfig(BaseModel):
    state_source: str = Field(default="manual", description="manual / crbot（完整检测栈） / window / adb / vision。")
    state_path: str = Field(default="game/io/cr_state.json", description="manual 模式的状态 JSON 路径。")
    capture: str = Field(default="window", description="crbot 采集来源：window / adb。")
    window_title: str = Field(default="Phone-", description="投屏窗口标题前缀（QtScrcpy 为 Phone-<serial>）。")
    executor: str = Field(default="dry", description="dry / adb（手机） / pynput（PC）。")
    adb_path: str = Field(default="", description="adb.exe 路径，留空自动查找。")
    serial: str = Field(default="", description="设备序列号，留空用第一个设备。")
    device_width: int = Field(default=720, description="设备像素宽（crbot 需 720）。")
    device_height: int = Field(default=1280, description="设备像素高（crbot 需 1280）。")
    decision_interval: float = Field(default=0.8, description="决策最小间隔（秒）。")
    phase_fsm: bool = Field(default=True, description="是否启用阶段 FSM（开局/中期/双倍/加时）。")
    llm_fallback: bool = Field(default=False, description="决策树给不出时是否用轻量 LLM 兜底选战术。")
    outcome_path: str = Field(default="memory/game_outcomes.jsonl", description="对局结果落盘路径。")
    tree: str = Field(default="", description="自定义决策树 JSON 路径，留空用默认。")
    roles: dict = Field(default_factory=dict, description="覆盖/补充卡牌角色映射。")
    costs: dict = Field(default_factory=dict, description="覆盖/补充卡牌圣水花费。")
    dry_run: bool = Field(default=True, description="只打印放牌不真点。")
    window_left: int = Field(default=0)
    window_top: int = Field(default=0)
    window_width: int = Field(default=1920)
    window_height: int = Field(default=1080)
    arena: list[float] = Field(default_factory=lambda: [0.096, 0.090, 0.899, 0.758],
                               description="竞技场在屏幕内的比例 [左,上,右,下]（720x1280 标定）。")
    card_slots: list[list[float]] = Field(
        default_factory=lambda: [[0.311, 0.889], [0.499, 0.889], [0.686, 0.889], [0.874, 0.889]],
        description="四个手牌槽在屏幕内的归一化坐标（720x1280 标定）。")
    drag_hold_ms: int = Field(default=120, description="拖拽按住时长（毫秒）。")
    stream_scale: float = Field(default=0.5, description="H.264 推流缩放（0.1~1.0）；越小解码越省 CPU。")
    detect_interval: float = Field(default=0.5, description="视觉识别最小间隔（秒）；越大越省 CPU。")
    auto_battle: bool = Field(default=True, description="大厅是否自动点「对战」开始匹配（关掉就只等你指挥）。")
    explore: bool = Field(default=False, description="是否让 bink 自主探索界面（写死的自主行为，默认关：只听从指挥）。")
    autonomy: bool = Field(default=False, description="是否允许 bink 自主行为（自学/探索/导航/自动对战）。默认关=待命模式，只听从指挥。")
    hand_backend: str = Field(default="ncc", description="手牌识别后端：ncc（本地模板，默认）/ crbot。")
    unit_backend: str = Field(default="crbot", description="场上单位识别后端：crbot（旧 ONNX）/ yolo（自训 YOLOv8，vision/assets/cr_det.onnx）。")
    collect_mode: bool = Field(default=False, description="采集引导：用规则策略出牌产样本（**不参与对战决策**）；对战统一走参考的学习策略。")
    perception_size: list[int] = Field(default_factory=lambda: [540, 1200],
                                       description="采集后降采样尺寸 [宽,高]（省内存）。")


class BotConfig(BaseModel):
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    character: CharacterConfig = Field(default_factory=CharacterConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    proactive: ProactiveConfig = Field(default_factory=ProactiveConfig)
    live_stream: LiveStreamConfig = Field(default_factory=LiveStreamConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    ears: EarsConfig = Field(default_factory=EarsConfig)
    game: GameConfig = Field(default_factory=GameConfig)
    clash_royale: ClashRoyaleConfig = Field(default_factory=ClashRoyaleConfig)
    persona: str = Field(default="", description="当前人格包名（personas/<name>），空表示不使用人格库。")


def load_bot_config(path: str | Path = "config.yaml") -> BotConfig:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在：{path.resolve()}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    persona_name = raw.get("persona")
    if persona_name:
        from persona import apply_persona_overrides

        raw = apply_persona_overrides(raw, persona_name)
    return BotConfig.model_validate(raw)
