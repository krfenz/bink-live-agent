# bink

单机整合版 AI 虚拟主播：对话（LLM）、语音（edge-tts + RVC）、Live2D 形象、B 站弹幕、
记忆（SQLite）、人格库，以及状态驱动的游戏控制框架。所有 AI 能力统一成一套管线接口。

> 想先看懂整体结构：见 **[ARCHITECTURE.md](ARCHITECTURE.md)**（分层、数据流、文件导览、扩展约定）。

## 目录结构

```
bink/
├── control.py            # 可视化总控（推荐入口）
├── bot.py                # 命令行完整机器人
├── bot_engine.py         # 与界面无关的机器人内核
├── main.py               # 简易文字聊天入口
├── hub.py                # 统一接口：BinkConfig / PipelineHub
├── persona.py            # 人格库
├── memory.py             # 记忆库（SQLite + 关键词/向量混合检索）
├── embedder.py           # 文本嵌入（语义记忆，可选）
├── ears.py               # 麦克风 + VAD + ASR（可选）
├── model_manager.py      # 重模型调度器（懒加载/互斥/显存守卫）
├── voice.py              # edge-tts 合成与播放（无需 Key）
├── rvc.py / rvc_server.py / rvc_convert.py   # RVC 变声（常驻进程）
├── viewer.py             # 单独 Live2D 窗口（OBS 用）
├── check.py              # 自检
├── pipeline/             # 各类模型管线（base / llm / asr / tts / ocr / imgcap / vidcap / vla）
├── game/                 # 游戏控制（状态驱动，不把图片喂给 LLM）
├── services/live2d/      # Live2D 查看器
├── common/               # 工具（sysinfo / async_runner 等）
├── personas/             # 人格包
├── vendor/bink_data/     # 内置 bink-data 1.5.0（离线可重建）
├── resources/models/     # Live2D 模型
└── config.example.yaml / requirements.txt
```

## 安装

```powershell
# 建议 Python 3.10 / 3.11
uv venv --python 3.11 .venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

> `bink-data`（管线数据模型）已 **vendor 进 `vendor/bink_data`（v1.5.0）**，
> `requirements.txt` 用本地路径安装，**离线可重建**，不依赖 GitHub 或外部文件夹。
> 手动安装：`uv pip install --no-build-isolation ./vendor/bink_data`

## 配置

```powershell
Copy-Item config.example.yaml config.yaml
# 然后编辑 config.yaml，至少填好 LLM 的 api_key
```

## 运行

```powershell
python main.py
```

## 可视化总控（推荐，一个入口控制全部）

```powershell
python control.py
```

一个 PyQt5 窗口搞定所有事，不用再分别开多个程序：

- **左栏**：内嵌 Live2D 形象，可切换 `resources/models` 下的模型，机器人说话时自动口型同步
- **对话**：直接打字聊天；一键启停机器人（B 站弹幕 + 主动交流 + 语音 + RVC）
- **服务**：启动/停止本地兜底模型服务（`local_model.py`），查看 RVC 运行时状态，跑健康检查（复用 `check.py`，可选真实调用）
- **配置**：表单 + `config.yaml` 原文双向编辑，保存前用 `BotConfig` 校验
- **日志**：实时显示 `bink.log` 与内核输出
- 状态栏常驻显示机器人 / 弹幕 / 语音 / 本地模型状态

内核逻辑抽到了 `bot_engine.py`，命令行版 `bot.py` 和总控 `control.py` 共用同一份实现。

## 机器适配与性能（已内置）

针对「16G 内存 + RTX 4070 8G + C 盘紧张」这类机器做了适配：

- **临时目录迁移**：启动时把 `TEMP/TMP` 指到项目内 `.temp`（`common/sysinfo.setup_temp_dir`），
  避免 edge-tts / pydub / RVC 的中间文件塞满 C 盘。`启动总控.bat` 也会设置。
- **资源守卫**：启动本地兜底模型前检查可用内存，低于 4 GB 会提示（CPU 版 3B 常驻约 3.5 GB）；
  状态栏实时显示「内存 / 显存空闲」。
- **统一后台事件循环**：`common/concurrent/async_runner.py` 的 `AsyncRunner` 统一驱动弹幕与语音合成，
  不再每个功能各起一套 `asyncio.run`；`run(coro, timeout=...)` 支持超时。
- **网络加固**：HTTP 管线使用线程级 `requests.Session`（连接池 + 自动重试 + 超时）。
- **日志**：loguru 直接推送到界面（不再轮询 `bink.log`），级别用环境变量 `BINK_LOG_LEVEL` 控制（默认 INFO）；
  日志/聊天控件自动限行，长时间运行不卡。
- **Live2D**：帧率可调（默认 30fps，可在总控左栏切换），窗口隐藏时暂停渲染。
- **GPU 建议**：Windows「设置 → 系统 → 显示 → 图形」把 `python.exe` 设为「高性能（NVIDIA）」，
  避免 Live2D 被分配到核显或虚拟显示器导致卡顿。

## 人格库与记忆

### 人格库（persona pack）

一个角色 = 一个目录 `personas/<name>/persona.yaml`，可覆盖：

```yaml
name: bink
greeting: "大家好呀，我是 bink～"
character: { bot_name: bink, persona: "...", max_history: 20 }
voice: { enable: true, voice: "zh-CN-XiaoxiaoNeural", rvc: {...} }
live2d: { model: "resources/models/ds/ds.model3.json" }
memory: { namespace: "bink" }
```

- `config.yaml` 里 `persona: bink` 选择当前人格（会覆盖 character / voice，并决定记忆命名空间）。
- 总控「对话 → 人格/记忆」可切换人格并自动重启内核。
- 复制 `personas/bink/` 为新目录即可新增人格。

### 记忆（SQLite，按人格隔离）

- 情节记忆：所有对话落库，可回放、可清空；默认 `memory/bink_memory.db`。
- 检索：FTS5 trigram（支持中文子串）+ LIKE 兜底；每轮取 `top_k` 条注入 prompt。
- 总控里可开关记忆、查看条数、一键清空；配置见 `config.yaml → memory`。

## 统一接口

所有管线都遵循相同的两个方法：

```python
from hub import load_config, PipelineHub

hub = PipelineHub(load_config("config.yaml"))
print(hub.available())          # 当前启用的管线

# 对话
prediction = hub.chat("你好，你叫什么名字？")
print(prediction.response)

# 流式对话（云端主模型逐字返回，response 为累计文本）
for chunk in hub.chat_stream("讲个笑话"):
    print(chunk.response)

# 语音合成（需启用 TTS）
audio = hub.say("你好呀", refer_wav_path="ref.wav", prompt_text="参考文本")

# 也可以直接用原始管线
hub.llm.predict(...)            # LLM
hub.asr.predict(...)            # ASR
hub.tts.predict(...)            # TTS
hub.ocr.predict(...)            # OCR
hub.img_cap.predict(...)        # 图像字幕
hub.vid_cap.predict(...)        # 视频字幕
hub.showui.predict(...)         # ShowUI
hub.vec_db.search(...)          # 向量库
```

## 让它说话（免费）

`voice.py` 用微软 Edge TTS，无需 API Key：

```powershell
python main.py --speak                       # 聊天并朗读回复
python main.py --speak --voice zh-CN-YunxiNeural
python main.py --once "你好" --speak         # 只问一句
```

也可单独调用：

```python
from voice import speak, synthesize
speak("你好，我是 bink")            # 合成并播放
path = synthesize("你好")           # 只合成，返回 mp3 路径
```

> 常用音色见 `voice.py` 里的 `VOICES`，或运行 `edge-tts --list-voices`。

## 完整机器人（对话 + 弹幕 + 主动交流）

`bot.py` 把 LLM、语音、B 站弹幕、主动交流串在一起：

```powershell
python bot.py                 # 读取 config.yaml
python bot.py my_config.yaml
```

它会同时做三件事：
- 监听 `live_stream.bilibili` 配置的直播间弹幕，自动回复
- 空闲 `proactive.interval` 秒后主动说话
- 控制台可手动输入文字聊天，输入 `q` 退出

对应配置（`config.yaml`）：

| 配置段 | 作用 |
| --- | --- |
| `character.persona` | 角色人设（系统提示词） |
| `character.max_history` | 保留的历史消息条数 |
| `voice.enable` / `voice.voice` | 是否朗读、音色 |
| `proactive.enable` / `interval` | 主动交流开关与间隔（秒） |
| `live_stream.bilibili.room_id` | 直播间房间号 |
| `live_stream.bilibili.credential` | B 站 Cookie（可选） |

> B 站弹幕**匿名即可连接并接收**；但房间列表等接口可能触发风控，正式使用建议填写 `credential`（SESSDATA / bili_jct / buvid3）。

## 用 RVC 换音色（变声）

RVC 是**变声**不是 TTS，所以链路是：

```
文字 → edge-tts → RVC 换成目标音色 → 播放
```

在 `config.yaml` 里打开：

```yaml
voice:
  enable: true
  voice: "zh-CN-XiaoxiaoNeural"    # 基础音色（音高会影响变声效果）
  rvc:
    enable: true
    model: "deng.pth"              # RVC 的 assets/weights 下的模型名
    f0_up: 0                       # 变调：男转女 +12，女转男 -12
    f0_method: "rmvpe"             # rmvpe 质量好；fcpe 更快
    index_rate: 0.75
```

- RVC 安装目录由环境变量 `RVC_ROOT` 指定（指向含 `runtime/python.exe` 的 RVC 目录）。不设置时自动退回 Edge-TTS 原声。
- bink 用 RVC 自带的 `runtime\python.exe` 通过**常驻子进程**调用，模型只加载一次。
- 速度参考（RTX 4070）：edge-tts ~1.8s + RVC 首次 ~6s、之后每次 ~2s。
- 也可单独转换：
  ```powershell
  <RVC>\runtime\python.exe rvc_convert.py in.mp3 out.wav --model deng.pth
  ```

## Live2D 形象

先按 `resources/models/README.md` 准备一个模型，然后：

```powershell
python viewer.py resources/models/你的模型/xxx.model3.json
```

窗口会自动眨眼、呼吸；加 `--wav` 让嘴型跟随音频。

## 主-从双模型（本地从模型 API 化）

LLM 采用**主-从非对称双模型**：云端主模型负责思考，本地从模型只做兜底。
从模型不再是本机 Ollama 进程，而是一个独立的 **OpenAI 兼容推理 API 服务**，
可以跑在本机，也可以跑在内网另一台 GPU 机器上。

```
上层（bot / main / hub）
        ↓   predict(query) -> LLMPrediction  （契约不变）
LLMSyncPipeline
        ↓
LLMDispatcher（路由 + 云端熔断 + 从模型兜底）
    ├─ CloudLLM     → HTTP → 外网 DeepSeek / Kimi / 豆包（主模型）
    └─ LocalAPILLM  → HTTP → 本地/内网推理 API（从模型，兜底）
```

适配层代码在 `pipeline/llm/adapters/`：

| 文件 | 作用 |
| --- | --- |
| `base.py` | `BaseLLM` 抽象契约：`async chat_completion(messages, ...) -> str` |
| `cloud_llm.py` | 云端主模型适配器（`AsyncOpenAI`） |
| `local_api_llm.py` | 本地从模型 API 适配器，`base_url` 可指向本机或内网 |
| `circuit_breaker.py` | 只保护云端主模型的熔断器 |
| `dispatcher.py` | 路由、熔断、从模型重试与安全兜底 |
| `runner.py` | 后台事件循环，把异步适配层桥接给同步上层 |

配置（`config.yaml` → `pipeline.llm.fallback`）：

```yaml
fallback:
  reply: "（网络有点问题，稍后再聊吧～）"   # 双模型都不可用时的兜底文本
  local:
    enable: true
    base_url: "http://127.0.0.1:8000/v1"  # 内网改成 http://192.168.x.x:8000/v1
    model_name: "qwen2.5-3b-instruct"
    timeout: 60.0                         # CPU 推理较慢，给足时间
    temperature: 0.1                      # 固定参数：从模型只做结构化任务
    max_tokens: 256
    retry: 1
  circuit_breaker:
    enable: true
    failure_threshold: 3
    recovery_timeout: 30.0
```

行为：

1. 云端主模型正常 → 直接用云端回复；
2. 云端超时/报错/熔断 → 自动转本地从模型 API 兜底；
3. 从模型 API 也失败（重试后）→ 返回 `fallback.reply`，保证下游不崩溃。

> 从模型后端可用 Ollama / llama.cpp / vLLM，只要对外暴露 `/v1/chat/completions`。
> 业务 Prompt、路由、熔断、JSON 校验全部留在内核，推理 API 只负责 token 生成。

### 本地从模型怎么起（llama.cpp）

本机已下好 GGUF 并编译好 `llama-cpp-python`（CPU 版），直接开一个 OpenAI 兼容服务：

```powershell
python local_model.py                 # 默认模型 + 127.0.0.1:8000
python local_model.py --port 8000 --n-ctx 2048
```

- 默认模型：环境变量 `LOCAL_MODEL_PATH`，或放在项目 `models/qwen2.5-3b-instruct-q4_k_m.gguf`
- 可用 `--model 路径` 或环境变量 `LOCAL_MODEL_PATH` 覆盖。
- 服务地址为 `http://127.0.0.1:8000/v1`，与上面的 `fallback.local.base_url` 对应。
- 纯 CPU 推理（3B Q4 约 2GB 内存）；有 CUDA 版 `llama-cpp-python` 时可加 `--n-gpu-layers -1` 走 GPU。

## 扩展框架（语义记忆 / 耳朵 / 游戏）

为后续「AI 打游戏直播」预留的骨架，**默认全部关闭**，不影响现有运行。接口已定好，
逐步替换空实现即可，无需改动上层。

| 模块 | 作用 | 默认实现 | 接真实能力需装 |
| --- | --- | --- | --- |
| `model_manager.py` | 重模型调度（懒加载 / 互斥驻留 / 显存内存守卫） | 可用 | — |
| `embedder.py` | 文本嵌入（语义记忆） | `null`（纯关键词） | `fastembed` |
| `memory.py` | 记忆库：关键词 + 向量混合检索 | SQLite | 同上 |
| `ears.py` | 麦克风 + VAD + ASR（耳朵） | `NullAudioSource` | `pyaudio`（+ `webrtcvad`） |
| `game/` | 游戏控制（见下） | 空状态 / 干跑 | `mss`（+ `pynput`/`ultralytics`） |

### 游戏模块（v2：状态驱动，不把图片喂给 LLM）

数据流：

```
状态提取器(插件/YOLO) → JSON状态 → 变化过滤 → 规划Agent(受限指令) → 指令执行器
                                       └→ 事件 → 吐槽(独立线程) → 现有 TTS-RVC
```

- `game/state.py`：`GameState` + 清洗压缩 `clean_state` + 插件/YOLO/Null 提取器 + 断连健康检测。
- `game/action_set.py`：受限动作白名单（8 个）+ 严格 JSON 解析，非法输出一律兜底 `wait`。
- `game/executor.py`：Plugin（优先）/ Pynput（兜底）/ DryRun，返回 `ActionResult`，配合状态里的 `ack` 形成执行闭环。
- `game/planner.py`：决策通道——冷却（硬下限 2s）、历史截断（≤4）、`max_tokens=256`、连续失败退避。
- `game/decision_tree.py`：数据驱动决策树引擎（条件/优先级/动作），游戏无关。
- `game/fsm.py`：通用有限状态机（宏观阶段），条件复用决策树表达式。
- `game/outcome.py`：对局结果记录 + 胜率统计（自动迭代的反馈入口）。
- `game/commentary.py` + `game/events.py`：事件触发吐槽——**独立线程**、冷却（硬下限 5s）、`max_tokens=512`。
- `game/game_memory.py`：游戏记忆（JSON）+ 目标池（纯代码，降 token、防原地打转）。
- `game/metrics.py`：决策/吐槽/ack 计数 + JSONL 落盘（供调参/后期素材）。
- `game/estop.py`：全局急停热键（默认 F12）。
- `game/controller.py`：主循环；状态没变化不调 LLM；插件断连自动暂停。
- `game/protocol.md`：插件协议；`plugins/BepInEx/BinkBridge/`：C# 插件骨架（补两处 TODO 即可）。

两条 LLM 通道互相独立（`game.decision` / `game.commentary`），各自模型、冷却、max_tokens；
留空回退主 LLM，本地可指向 Ollama `http://127.0.0.1:11434/v1`。

> 铁律：决策请求里**永远不放图片**，只有精简 JSON 状态；动作只能是白名单里的受限指令，
> 不输出原始鼠标坐标/按键名。

### 皇室战争（FSM + 决策树 + 轻量 LLM 兜底）

皇室战争是实时卡牌对战，动作空间是「在某位置放某张牌」。三层分工：

```
状态(JSON) → FSM(宏观阶段) → 决策树(战术) → [LLM兜底] → resolve_tactic(卡+位置) → 执行器(拖拽)
```

- **FSM 管宏观**：`game/fsm.py` + `clash_royale/phase_fsm.py` —— 开局 / 中期 / 双倍圣水 / 加时，
  每阶段带 `aggression` 参数，注入状态供树使用。
- **决策树管微观**：`game/decision_tree.py` + `clash_royale/default_tree.py`，只出战术
  `defend / counter_push / spell_value / cycle / wait`。
- **轻量 LLM 兜底**（可选 `llm_fallback: true`）：树给不出时才问 LLM 选一个战术，**不碰坐标/像素**。
- `schema.resolve_tactic` 按当前手牌与战场落成「放哪张、放哪位置」；卡牌按**角色**匹配，换卡组不改树。
- **对局结果**：`game/outcome.py` 记录胜负/塔数到 `memory/game_outcomes.jsonl`，供后续自动迭代。
- **手机端支持**（QtScrcpy/scrcpy）：
  - 采集优先 `state_source: window`：直接 GDI 抓投屏窗口（`window_title: "Phone-"`），实测 **~6ms/帧**；
    `adb exec-out screencap` 实测 **~1300ms/帧**，太慢不用。
  - 执行用 `executor: adb`（`adb shell input swipe` 拖牌），坐标用**设备像素**；adb 路径自动查找。
- **视觉识别**（`vision/`）：
  - `cards_ncc.py` 圣水用颜色、手牌用固定槽位模板匹配（纯 numpy）。
  - `crbot/` **移植自开源 ClashRoyaleBuildABot 的检测栈**：ONNX 单位检测（95 类）+ 阵营分类器 +
    感知哈希认手牌（139 卡图）+ 颜色边界算塔血/圣水。需 `onnxruntime`，并把设备渲染成 **720×1280**（见 `crbot/README.md`）。
  - 自检：`python -m game.games.clash_royale.vision.crbot_selftest --source window`。
- 吐槽仍走独立通道，接现有 TTS-RVC。

配置：`config.yaml → clash_royale`（阶段 FSM、LLM 兜底、状态来源、执行方式、竞技场比例、卡槽坐标、自定义树）。
先用 `state_source: manual` 往 `game/io/cr_state.json` 写状态跑通闭环；手机端设 `state_source: adb` + `executor: adb`；PC 端用 `vision` + `pynput`。

## 说明

- 本项目是**代码副本**，可放心修改。
- 全部支持 API 方案，无需显卡：LLM 用 DeepSeek/Kimi/豆包，ASR 用 Whisper/百度，TTS 用百度。
- 若要接本地模型，只需把对应管线的 `predict_url` 指向兼容的推理服务（OpenAI 兼容即可）。
