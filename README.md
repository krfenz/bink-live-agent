<div align="center">

# 🎮 bink-live-agent

### 会自己打游戏、边打边吐槽、还能和弹幕聊天的 AI 主播

**一个完整的直播级 Agent：LLM 对话 · Edge-TTS + RVC 变声 · Live2D 形象 · B 站弹幕 · SQLite 记忆 · 状态驱动的游戏操作**

最初为《皇室战争》直播打造，架构上可泛化到其他游戏 —— 思路参考 **Neuro-sama**。

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyQt5](https://img.shields.io/badge/GUI-PyQt5-41CD52?logo=qt&logoColor=white)](https://www.riverbankcomputing.com/software/pyqt/)
[![Live2D](https://img.shields.io/badge/Live2D-live2d--py-FF6B9D)](#-工程细节)
[![DeepSeek](https://img.shields.io/badge/LLM-DeepSeek%20%7C%20Kimi%20%7C%20%E8%B1%86%E5%8C%85-4D6BFE)](https://platform.deepseek.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Stars](https://img.shields.io/github/stars/krfenz/bink-live-agent?style=social)](https://github.com/krfenz/bink-live-agent/stargazers)

[快速开始](#-快速开始) · [游戏怎么打](#-游戏直播以皇室战争为例) · [换成别的游戏](#-换成别的游戏要改什么) · [架构](#-工程细节) · [FAQ](#-faq)

</div>

---

## 😩 先说清楚：为什么大多数「AI 打游戏直播」跑不起来

你大概见过两种方案，两种都会卡住：

**方案 A：把游戏画面截图喂给多模态大模型。**
一帧 1080p 截图 ≈ 上千 token，一次决策要 2–8 秒。皇室战争是实时对战，8 秒后这一波已经结束了。而且每分钟都在烧钱。

**方案 B：只做念弹幕 + 聊天，游戏靠人打。**
那它就不是「AI 主播」，只是一个会说话的 TTS。

bink-live-agent 走的是第三条路：**游戏状态变成结构化 JSON，决策走“规则优先、LLM 兜底”**。

- 视觉/插件把画面压成 `{手牌, 圣水, 塔血, 场上单位…}` 的 JSON（**图片永远不进 LLM**）
- 状态没变化就不决策（省 token、零延迟）
- 先走 **FSM + 决策树**（毫秒级、确定性），树给不出战术才问一次 LLM
- 动作只能是白名单里的受限指令，模型无法输出任意鼠标坐标

结果：单次决策 **毫秒级**，一次 LLM 调用 `max_tokens=256`，冷却硬下限 2 秒。能连续打几个小时。

---

## 🧠 两个大脑，一条状态线

```mermaid
flowchart LR
    subgraph 主播链路
        danmaku["B 站弹幕"] --> engine["bot_engine<br/>内核"]
        mic["麦克风 / ASR"] --> engine
        engine --> llm["LLM 主从双模型<br/>云端 + 本地兜底"]
        llm --> tts["edge-tts"] --> rvc["RVC 变声"] --> live2d["Live2D 表情口型"]
        engine --> mem[("SQLite 记忆<br/>FTS5 中文检索")]
    end

    subgraph 游戏链路
        screen["投屏 / 截图<br/>~6ms 一帧"] --> vision["视觉识别<br/>ONNX 单位 · 卡牌模板 · 圣水颜色"]
        plugin["BepInEx 插件<br/>（可选，最准）"] --> state["JSON 状态"]
        vision --> state
        state --> fsm["FSM 宏观阶段"] --> tree["决策树 战术"] --> fallback["LLM 兜底<br/>只在树给不出时"]
        tree --> exec["受限动作白名单<br/>拖牌 / 下单位"]
        fallback --> exec
        exec --> screen
    end

    state -.事件.-> comment["吐槽通道<br/>独立线程 · 冷却 5s"] --> tts
```

> 两条 LLM 通道（**决策** / **吐槽**）互相独立：各自模型、各自冷却、各自 `max_tokens`。
> 打游戏时思考不能占用聊天的话术预算，这也是它能「边打边解说」的原因。

---

## ✨ 能力矩阵

| 模块 | 现在能做到 | 依赖 |
|---|---|---|
| 💬 **对话** | 流式输出、人格设定、上下文裁剪 | DeepSeek / Kimi / 豆包（OpenAI 协议） |
| 🛡️ **主从双模型** | 云端主模型 + 本地推理 API 兜底，带熔断 | 任意 `/v1/chat/completions` |
| 🗣️ **语音合成** | Edge-TTS（免费、无需 Key），音色可换 | `edge-tts` |
| 🎭 **变声** | RVC 常驻进程，只加载一次模型；男转女/女转男调 `f0_up` | RVC 安装目录（`RVC_ROOT`） |
| 👀 **Live2D** | 眨眼、呼吸、说话口型同步，30fps 可调 | `live2d-py` + 模型 |
| 📺 **B 站弹幕** | 匿名可连，自动回复；填 Cookie 更稳 | `bilibili-api-python` |
| 🧠 **记忆** | SQLite + FTS5 trigram（中文子串检索），可选向量混合 | 内置 / `fastembed`（可选） |
| 🎭 **人格库** | 一个目录一套人设，切换人格即换声音/形象/记忆命名空间 | 内置 |
| 👂 **耳朵** | 麦克风 + VAD + ASR（Whisper / 百度） | `pyaudio`（可选） |
| 🕹️ **游戏控制** | 状态驱动：FSM → 决策树 → LLM 兜底 → 受限动作 | `mss` / `onnxruntime` / `pynput` |
| 🛠️ **总控台** | 一个 PyQt5 窗口管全部：形象、对话、服务、配置、日志 | `PyQt5` |

---

## 🚀 快速开始

> 纯 API 方案，**不需要显卡**也能跑起来（Live2D 和 RVC 则需要本机资源）。

```bash
git clone https://github.com/krfenz/bink-live-agent.git
cd bink-live-agent
```

```powershell
# 建议 Python 3.10 / 3.11
uv venv --python 3.11 .venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

```powershell
# 填配置：复制模板，至少填 LLM 的 api_key
Copy-Item config.example.yaml config.yaml
notepad config.yaml
```

```powershell
# 一个窗口启动全部（推荐）
python control.py

# 或者纯命令行
python main.py                 # 文字聊天
python bot.py                  # 弹幕 + 主动说话 + 语音
```

### 三步验证环境

```powershell
python check.py                # 自检：配置、管线、依赖、模型
python main.py --once "你好"   # 只问一句，看 LLM 通不通
python main.py --speak         # 加语音朗读（Edge-TTS，免费）
```

---

## 🕹️ 游戏直播：以皇室战争为例

### 三层分工：规则负责 90%，LLM 负责剩下 10%

```
JSON 状态 → FSM（宏观：开局/中期/双倍/加时）→ 决策树（战术）→ [LLM 兜底] → 落成「哪张牌 + 放哪」→ 执行器拖拽
```

- **FSM 管宏观**：`game/fsm.py` + `clash_royale/phase_fsm.py`，每个阶段带 `aggression` 参数注入状态。
- **决策树管微观**：只输出五种战术 `defend / counter_push / spell_value / cycle / wait`，数据驱动、可热改、零 token。
- **LLM 兜底**：树给不出才问一次，且**不碰坐标像素**，只选战术；`schema.resolve_tactic` 再按当前手牌落成具体操作。
- **卡牌按角色匹配**：换卡组不用改树，改数据即可。

### 两种接入方式（实测数据）

| 方式 | 采集延迟 | 适用 |
|---|---|---|
| **手机投屏 + GDI 抓窗** | **~6 ms/帧** | 手机玩皇室战争（QtScrcpy / scrcpy 窗口） |
| `adb exec-out screencap` | ~1300 ms/帧 | ❌ 太慢，仅作兜底 |
| **BepInEx 插件直出状态** | 0（毫秒级） | PC 端 Unity 游戏，最准 |

### 视觉栈（不依赖大模型）

- ONNX **95 类**单位检测 + 阵营分类器
- **139 张**卡牌模板匹配 + 感知哈希认手牌
- 颜色边界算法算塔血与圣水，纯 numpy

> 移植自开源项目 ClashRoyaleBuildABot 的检测栈，并在 `vision/crbot/` 做了本地适配（见 [第三方声明](THIRD_PARTY_NOTICES.md)）。

### 插件协议

`game/protocol.md` 定义了状态 JSON 与 `ack` 执行回执；`plugins/BepInEx/BinkBridge/` 是 C# 插件骨架（补两处 TODO 即可接入 Unity 游戏）。

---

## 🧩 换成别的游戏要改什么

内核、语音、Live2D、弹幕、记忆、总控台**一行都不用改**。只动三处：

| 要改的 | 位置 | 说明 |
|---|---|---|
| ① 状态提取器 | `game/games/<你的游戏>/` | 输出统一 `GameState` JSON（可视觉、可插件、可手写） |
| ② 战术层 | `decision_tree` + 可选 FSM | 数据驱动的条件/优先级/动作，不写死在代码里 |
| ③ 动作表 | `action_set.py` 白名单 | 只暴露「游戏内语义动作」，不给自由坐标 |

配好之后，吐槽通道、胜率统计、自动复盘（`game/outcome.py` → `memory/game_outcomes.jsonl`）全部自动复用。

> 这就是「参考 Neuro-sama」的工程含义：**主播能力和游戏能力解耦**，
> 换游戏不用重写主播，主播也不会因为换游戏而失忆。

---

## 🏗️ 工程细节

这些是长期直播跑出来的经验，不是纸面设计：

- **模型调度器**：懒加载 + 互斥驻留 + 显存/内存守卫，重模型不抢显存。
- **熔断**：云端连续失败 3 次进入熔断，30 秒后半开探测；期间自动切本地从模型，兜底文本保底。
- **统一事件循环**：`AsyncRunner` 一个循环驱动弹幕与语音，不再每个功能各起一个 `asyncio.run`。
- **临时目录迁移**：启动时把 `TEMP/TMP` 指到项目内 `.temp`，edge-tts / pydub / RVC 的中间文件不塞系统盘。
- **日志**：loguru 直达界面，`BINK_LOG_LEVEL` 控制级别，控件自动限行，长期运行不卡。
- **Live2D**：帧率可调（默认 30fps），窗口隐藏时暂停渲染。
- **急停**：全局热键 `F12`，游戏控制随时安全中断。

架构分层、文件导览、扩展约定见 **[ARCHITECTURE.md](ARCHITECTURE.md)**；
大白话版讲解见 **[docs/新手向-架构大白话.md](docs/新手向-架构大白话.md)**；
完整使用手册见 **[docs/GUIDE.md](docs/GUIDE.md)**；
这些数字背后的调试过程见 **[docs/DEVLOG.md](docs/DEVLOG.md)**（保留原始量测，不是估算）。

---

## 📁 目录结构

```
bink-live-agent/
├── control.py / bot.py / bot_engine.py   # 总控台 / 命令行机器人 / 与界面无关的内核
├── hub.py                                # 统一接口 PipelineHub
├── persona.py / personas/                # 人格库
├── memory.py / embedder.py               # 记忆（SQLite + 可选向量）
├── voice.py / rvc*.py                    # Edge-TTS 与 RVC 变声
├── viewer.py / services/live2d/          # Live2D 独立窗口（给 OBS 用）
├── model_manager.py                      # 重模型调度器
├── ears.py                               # 麦克风 VAD + ASR
├── pipeline/                             # llm / asr / tts / ocr / imgcap / vidcap / vla
├── game/                                 # 状态驱动游戏控制（FSM / 决策树 / 执行器 / 吐槽）
│   └── games/clash_royale/               # 皇室战争：视觉、战术、自学习
├── plugins/BepInEx/BinkBridge/           # Unity 游戏插件骨架（C#）
├── common/                               # sysinfo / async_runner / 资源守卫
├── vendor/bink_data/                     # 内置管线数据模型（离线可重建）
├── docs/                                 # 使用手册 / 大白话架构
├── scripts/fetch_assets.py               # 下载视觉模型权重
└── config.example.yaml / requirements.txt
```

---

## 🗺️ Roadmap

- [x] 对话 / TTS / RVC / Live2D / B 站弹幕 全链路
- [x] 主从双模型 + 熔断
- [x] 状态驱动游戏控制（决策/吐槽双通道）
- [x] 皇室战争：FSM + 决策树 + LLM 兜底 + 视觉识别
- [x] 胜率统计与对局复盘（自动迭代入口）
- [ ] 第二个游戏接入示例（证明「换游戏只改三处」）
- [ ] 网页端观众互动：盖楼投票决定下一手
- [ ] 一键 Docker/容器部署（无显卡 API 模式）

---

## ⚠️ 已知限制（先说清楚，省你两小时）

- **需要 Windows**：Live2D（`live2d-py`）、投屏抓窗、RVC 运行时都偏 Windows。
- **模型权重不随仓库分发**：视觉权重（ONNX）体积大，请跑 `python scripts/fetch_assets.py` 下载。
- **RVC 需要单独安装**：本仓库只调用，不打包 RVC 本体；用 `RVC_ROOT` 环境变量指向你的安装目录。
- **B 站部分接口有风控**：匿名能收弹幕，房间信息类接口建议填 Cookie。
- **打游戏是「规则为主、LLM 兜底」**：它不是通用游戏 AI，换游戏需要写状态提取器和战术数据。
- **仅供个人学习研究**：Supercell 的服务条款禁止用自动化参与正式对局/排位，
  游戏自动化功能请只在沙盒、练习或你自己的本地环境里跑。直播展示时请遵守平台规则。

---

## ❓ FAQ

**Q：一定要用 DeepSeek 吗？**
不用。走 OpenAI 协议，`model_id` + `predict_url` 换成 Kimi、豆包、OpenAI 或本地 vLLM 都行。

**Q：没有显卡能跑吗？**
能跑完整主播链路（对话/语音/Live2D/弹幕）。游戏视觉建议用 CPU 版 `onnxruntime`，或走插件直出状态。

**Q：声音是我自己训练的 RVC 吗？**
是。仓库不含任何音色模型，`config.yaml` 里指定 `model` 名即可。

**Q：能直播别的游戏吗？**
可以，见 [换成别的游戏](#-换成别的游戏要改什么)。目前只有皇室战争是完整实现，第二个游戏欢迎 PR。

**Q：会不会乱发弹幕/乱操作？**
不会。弹幕走只读 + 回复；游戏动作走白名单，另加全局急停热键。

---

## 📜 许可与三方声明

本项目使用 **MIT License**，见 [LICENSE](LICENSE)。

内置/借鉴的第三方组件（均 MIT 或同等级许可）：
- **zerolan-data**（AkagawaTsurunaki）→ `vendor/bink_data`，MIT，已保留原版权声明
- **KataCR**（wty）→ 视觉与战术架构参考，MIT
- **ClashRoyaleBuildABot** → `game/games/clash_royale/vision/crbot/` 检测栈来源

完整清单与原文见 **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**。
Live2D 模型、RVC 音色模型**不包含**在本仓库中。

---

## 🙏 致谢

- 灵感来源：[Neuro-sama](https://www.twitch.tv/vedal987) —— 证明了「AI 主播」可以是一个真正好看的东西
- 视觉与战术参考：[KataCR](https://github.com/wty-yy/KataCR)、[ClashRoyaleBuildABot](https://github.com/wty-yy/ClashRoyaleBuildABot)
- 管线数据模型：[zerolan-data](https://github.com/AkagawaTsurunaki/zerolan-data)
- 免费语音：[edge-tts](https://github.com/rany2/edge-tts)
- Live2D Python 绑定：[live2d-py](https://github.com/Arkueid/live2d-py)

---

<div align="center">

### ⭐ 如果它帮你省下了「从零搭一条直播链路」的两周，点个 Star

<sub>主播能力和游戏能力解耦：换游戏不用重写主播，主播也不会因为换游戏而失忆。</sub>

</div>

---

## 联系

- **邮箱**：3313033885@qq.com
- **Issue**：<https://github.com/krfenz/bink-live-agent/issues>

想接自己的游戏、调直播参数、或者只是聊聊 Neuro-sama 那条路该怎么走，都欢迎直接发信。