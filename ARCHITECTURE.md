# bink 架构说明

> 目标：一眼看清「谁负责什么、数据怎么流」。这份文档是**现状 + 目标分层 + 迁移映射**，
> 新功能按这里的约定落位，避免再散落。

> **环境约定**：仓库根目录即项目根目录（`bink-live-agent/`），运行时产物统一落在
> `.temp/`、`memory/`、`game/io/`、`logs/` 下，**不写系统盘的用户目录**。
> 这是为长时间直播准备的：临时文件、缓存、日志都能被 `.gitignore` 一次清掉。

---

## 1. 分层总览

```
┌─────────────────────────────────────────────────────────────────┐
│ app/        入口与编排   control.py · bot.py · main.py · bot_engine.py │
├─────────────────────────────────────────────────────────────────┤
│ core/       运行时内核   hub(管线装配) · config · persona · memory      │
│   comm/                 bus · command · inquiry · intent  (输入→意图→下发) │
│   sys/                  concurrent · io · utils · sysinfo · resource_guard │
├─────────────────────────────────────────────────────────────────┤
│ pipelines/  AI 能力      llm · asr · tts · ocr · imgcap · vidcap · vla  │
├─────────────────────────────────────────────────────────────────┤
│ io/         设备 IO      ears(麦克风/ASR) · voice/rvc(说话) · live2d/viewer │
├─────────────────────────────────────────────────────────────────┤
│ agent/      通用智能体   perception · elements · actions · graph ·       │
│                         navigator · observer · transitions  (原 ui/)     │
├─────────────────────────────────────────────────────────────────┤
│ games/      游戏领域     controller · executor · state · decision_tree   │
│   clash_royale/         geometry · state_schema · constants · perception/ │
│                         game_agent(行为模型) · belief · lessons · ops/    │
│                         card_registry · vision/(legacy 算法实现)          │
└─────────────────────────────────────────────────────────────────┘
```

依赖方向**单向向下**：`app → core → pipelines/io/agent → games`。
下层不反向 import 上层。

---

## 2. 各层职责（现状文件对照）

| 层 | 目录/文件（现状） | 职责 |
| --- | --- | --- |
| app | `control.py` `bot.py` `main.py` `bot_engine.py` | 总控界面、命令行、机器人内核（对话/弹幕/语音编排） |
| core | `hub.py` `bot_config.py` `persona.py` `memory.py` `embedder.py` | 管线装配、配置、人格、记忆、嵌入 |
| core.comm | `mind/bus.py` `mind/command.py` `mind/inquiry.py` `mind/intent.py` | 事件总线、实时指挥通道、通用提问、意图解析 |
| core.sys | `common/**` | 并发、文件、系统信息、资源守卫 |
| soul | `soul/model.py` + `personas/<name>/identity.yaml` + `memory/self_state.json` | **自我**：人格/记忆/游戏共享的「我」，`render_prompt(domain)` 现渲染提示词 |
| pipelines | `pipeline/**` | LLM/ASR/TTS/OCR/图字幕/视频字幕/VLA |
| io | `ears.py` `voice.py` `rvc*.py` `services/live2d` `viewer.py` | 麦克风与语音输出、Live2D |
| agent | `ui/**` | 通用界面感知/元素/动作/界面图/导航/观察/转移日志 |
| games | `game/**` | 游戏控制器、状态、执行、决策树；`game/games/clash_royale/**` 领域实现（几何/契约/感知/决策） |

> 目标命名：`ui/` → `agent/`；`mind/` → `core/comm/`；`common/` → `core/sys/`；
> `pipeline/` → `pipelines/`；`game/` → `games/`；`game/games/clash_royale/agent.py`
> （组装器）→ `games/clash_royale/build.py`（避免与 `GameAgent` 混淆）。

### 2.1 根目录文件导览（平铺文件逐个说明）

| 文件 | 角色 | 备注 |
| --- | --- | --- |
| `control.py` | **总控界面（推荐入口）** | PyQt5，一个窗口控制全部 |
| `bot.py` | 命令行完整机器人 | 对话 + 弹幕 + 主动交流 |
| `bot_engine.py` | **机器人内核 `BotEngine`** | 与界面无关，被 control/bot 共用 |
| `main.py` | 简易文字聊天入口 | 只聊天 |
| `hub.py` | **管线装配 `PipelineHub` / `load_config`** | 按配置构建 LLM/ASR/… |
| `bot_config.py` | **总配置 `BotConfig`** | 角色/语音/游戏/记忆/耳朵… |
| `persona.py` | 人格库 | `personas/<name>/persona.yaml` |
| `memory.py` | 记忆库 | SQLite + 关键词/向量检索 |
| `embedder.py` | 文本嵌入（可选） | 语义记忆用 |
| `ears.py` | **耳朵**：麦克风 + VAD + ASR | 语音输入 |
| `voice.py` | **嘴巴**：edge-tts 合成/播放 | 无需 Key |
| `rvc.py` / `rvc_server.py` / `rvc_convert.py` | RVC 变声 | 常驻进程 / 单次转换 |
| `model_manager.py` | 重模型调度器 | 懒加载/互斥/显存守卫 |
| `viewer.py` | 独立 Live2D 窗口 | OBS 用 |
| `local_model.py` | 本地兜底 LLM 服务 | llama.cpp，OpenAI 兼容 |
| `check.py` | 自检 | 配置/依赖体检 |
| `mic_test.py` / `_perf_probe.py` | 调试脚本 | 可忽略 |

**运行入口**：`python control.py`（推荐）或 `python bot.py`；只聊天用 `python main.py`。
**非代码目录**：`ui/ agent`、`game/ games`、`mind/ comm`、`common/ sys`、`pipeline/ pipelines`、
`services/ io`、`personas/`、`resources/`、`memory/`、`plugins/`、`vendor/`（内置 bink-data）、`.temp/`（临时）。

### 2.2 想读代码从哪里开始

1. `control.py` → `bot_engine.py`：看一次对话/语音/弹幕怎么串起来。
2. `mind/intent.py` + `mind/command.py`：看「一句话 → 指挥/教学」怎么分流。
3. `game/games/clash_royale/game_agent.py`：看对局决策（行为模型）。
4. `ui/observer.py` + `ui/navigator.py`：看通用界面感知与恢复。


---

## 3. 关键数据流

### 3.1 聊天 / 对话（文字或语音）
```
输入(打字/弹幕/语音ASR)
  → BotEngine.reply(source)
  → core.comm.intent 解析：
       实时指挥(parse_command) → CommandChannel.push → GameController._apply_directive
       教学(is_teaching_phrase / can_teach) → GameAgent.lessons
       等回答(inquiry.pending) → 交给提问方
       否则 → core.hub LLM（+记忆+人格）→ io.voice 朗读
```

### 3.2 对局决策
```
vision/detectors → Observation → (GameState.raw)
  → GameAgent._context：normalize + belief.update（牌序循环/对手卡组/圣水）
  → BehaviorModel.evaluate(patterns) → tactic
  → resolve_tactic(具体牌+位置，按 en_has_air 选牌)
  → Command → executor(adb/pynput/plugin)
```

### 3.3 通用界面导航（非对局）
```
帧 → agent.observer（屏幕聚类 + 元素检测 + 转移日志）
   → agent.navigator：按 agent.graph 寻路 / 安全探索(含滑动) / 卡住则 core.comm.inquiry 问人
```

---

## 4. 扩展约定（新东西往哪放）

| 要加的东西 | 放哪 | 怎么加 |
| --- | --- | --- |
| bink 的性格/立场/目标 | `personas/<name>/identity.yaml` | 改静态内核；动态状态在 `memory/self_state.json` 自动演化 |
| 一条打牌行为 | `games/clash_royale/game_agent.py` 的 `DEFAULT_PATTERNS` | 追加一个 `BehaviorPattern`（数据），或改 JSON 模型文件 |
| 一个新视觉识别 | `games/clash_royale/vision/detectors_cr.py` | 实现 `Detector.detect(frame)->[Observation]`，注册进 `default_pipeline()` |
| 一条实时口令 | `mind/intent.py` | 加关键词/规则，产出 `Directive` |
| 一个新提问场景 | 调用 `BotEngine.ask(...)` / `mind.inquiry` | 注册 `handler`，回答可来自语音/打字 |
| 一个新的界面动作 | `ui/actions.py` | 加动作类型 + adb 原语 |
| 一条玩家技能（看详情/配卡/领奖励…） | `games/clash_royale/skills.py` | 往 `DEFAULT_SKILLS` 加一条 `Skill`（步骤用按键名，坐标走 `resolve`） |
| 一个新界面按键/坐标 | `games/clash_royale/knowledge.py` | 往 `UI_MAP[screen]` 加 `key: (x, y)`（归一化 0~1） |
| 一条游戏常识/规则 | `games/clash_royale/knowledge.py` | 往 `RULES` 加 `key: 说明`（会注入 chat prompt） |
| 认一张新卡（模板） | `games/clash_royale/vision/card_grid.py` | 跑 `scan_library(adb)` 采集 → 模板落 `vision/assets/cards_deck/` |

---

## 5. 迁移映射（分步、非破坏）

1. **文档 + 包说明 + 规范导出**（本步，零风险）：本文件 + 各包 `__init__` 说明。
2. **新目录 + 旧路径 re-export 兼容壳**：如 `core/comm/bus.py` 转发 `mind/bus.py`，逐文件迁移。
3. **删旧壳**：确认无引用后再删。

> 迁移期间保持 `import` 兼容；每步都能运行。

---

## 6. 皇室战争游戏域（bink 当玩家）—— 现状

> 目标：让 bink 成为**真正的皇室战争玩家**——会看、会点、会配卡、会领奖励、会部落互动，
> 并「认识自己账号」。所有操作尽量是**声明式数据**，不散落特判；性格由自我模型渲染而非 prompt 写死。

### 6.1 文件职责

| 文件 | 职责 |
| --- | --- |
| `games/clash_royale/geometry.py` | **几何唯一真相**：比例桶 / 竞技场 / 手牌槽 / 圣水条 / `GRID(18×32)` / crbot 标定 / 坐标换算（含 y 轴修正） |
| `games/clash_royale/state_schema.py` | **StateV2 契约** + `normalize()` 兼容适配器（`units[]` 合并列表 → 旧 `my/en_units` 派生字段） |
| `games/clash_royale/constants.py` | 常量唯一数据源：`RULES` / `UI_MAP` / `CARD_ROLES` / `CARD_COSTS` / 特殊卡集合 |
| `games/clash_royale/perception/` | **感知层**：`frame_source`（最新帧单槽）/ `detectors/` / `fuse`（时序证据融合）/ `extractor` / `worker` |
| `games/clash_royale/knowledge.py` | 规则简报 `rules_brief` + 界面坐标解析 `resolve`（数据在 `constants.py`） |
| `games/clash_royale/skills.py` | **声明式玩家技能 `Skill` + `SkillRunner`**（open_deck / view_card_detail / upgrade_card / open_shop / claim_free_gift / open_clan …） |
| `games/clash_royale/game_agent.py` | 对局行为模型 `BehaviorModel` + `DEFAULT_PATTERNS`（声明式打牌行为）；`_TreeModel` 兼容自定义树 |
| `games/clash_royale/card_registry.py` · `belief.py` | 卡牌注册表 / 信念（牌序循环·对手卡组·圣水） |
| `games/clash_royale/battle_learner.py` · `card_learner.py` | **自学习**：对局里边打边认全卡组 / 配卡界面记卡面 |
| `games/clash_royale/vision/` | 视觉算法与自学习：`cards_ncc`（手牌模板 NCC）/ `deck_labeler`（OCR 自主认卡）/ `card_names_zh` / `crbot`（ONNX 单位栈）/ `screenrecord` / `buttons`。**旧直方图/感知哈希/颜色血条识别与旧 extractor 已删除** |
| `games/clash_royale/agent.py` | 组装器：感知 + 行为模型 + 执行 + `controller.skills` 装配 |
| `game/controller.py` | 控制器：FSM、指令、技能入口；可接 `perception` 后台线程读 mailbox |
| `ui/`（→ `agent/`） | 通用界面感知/元素/动作/界面图/导航/观察/转移 |
| `soul/` | 自我模型 `SelfModel`/`Identity`/`SelfState`（人格由自我模型渲染，不写死 prompt） |

### 6.2 「常识 + 肌肉记忆」= 数据

- 界面坐标：`knowledge.UI_MAP`（1080×2400 归一化）。`resolve(name, screen)` 先查指定界面再全局。
- 玩家例程：`skills.DEFAULT_SKILLS`，每条 = 前置界面 + Step 序列（`tap 按键名` / `swipe` / `wait` / `back`）+ 目标界面。
- 新增操作**只加一条 Skill**；新增按钮**只加一行坐标**。

### 6.3 卡牌识别与自学习

- 模板：`vision/assets/cards_deck/`（已学模板，实机累积）。
- 图库：`vision/crbot/assets/images/cards/`（139 张，颜色直方图特征）。
- 未知池：`game/io/cards_captured/`。
- 认全卡：`scan_library(adb)` 扫「我的牌库」4 列网格采集模板（训练循环）。
- **局限**：OCR 未启用 → 账号数值/卡名无法自动读；未知卡需人工/OCR 标注。

### 6.4 界面地图（实测，1080×2400）

- 底部导航 y=0.97：商店 `0.093` ｜ 收藏 `0.28` ｜ 对战 `0.5` ｜ 部落 `0.648` ｜ 活动 `0.833`。
- 牌库浮层底部「确定」(0.5, 0.97) 关闭；卡牌详情右上 X (0.89, 0.36)。
- 账号（`lobby_account.known`，会变动）：名字 `CR发明家 ✦ Decksage` ｜ 部落 `#QV022VG0` ｜ 奖杯 1763 ｜ 金币 234047 ｜ 宝石 4416。

### 6.5 规则结论（未联网，内置 + DeepSeek 交叉核对）

- **觉醒(Evolution) 与 精英(Elite) 是并列的卡牌机制**，由「卡牌收藏等级」解锁；卡详情「已强化 N级」疑似精英等级。
- 带主动技能的是**英雄(Champion)**。

### 6.6 感知层（P0–P4 重构后，借鉴 KataCR）

数据流（感知与决策**硬边界**，策略永远不碰像素）：

```
FrameSource(最新帧单槽)            # window(GDI) / adb(screencap) / stream(screenrecord)
  -> detectors/*.detect(frame)     # screen / elixir / crbot_units / crbot_towers / hand
  -> fuse.Tracker (IoU + track_id 阵营·类别多数投票去噪)
  -> fuse.Fusion.build_state()     # 汇总成 StateV2
  -> VisionExtractor.read()        # 不在对局返回 None
  -> PerceptionWorker(后台线程) -> StateMailbox(最新状态)
  -> GameController._loop 读 mailbox -> GameAgent 决策 -> executor
```

要点：

- **几何唯一真相** `geometry.py`：`ratio_name` / `GRID(18×32)` / `cell_to_norm` /
  `crbot_tile_to_norm`（**修正了旧 crbot y 轴反向**）/ `arena_norm_to_px`。
- **StateV2 契约** `state_schema.py`：`units` 是**合并列表**（`team` 区分敌我，对标 KataCR 的 `bel`），
  `normalize()` 负责展开成旧决策层字段，因此 `GameAgent` 无需改动。
- **时序融合** `fuse.py`：同一 `track_id` 的阵营/类别多数投票，抵消 crbot side 分类器抖动。
- **隔离丢帧** `worker.py`：感知在后台线程跑，主循环只取最新状态，慢帧自动覆盖丢弃。
- **内存控制**：采集缓冲复用；帧立即降采样到 `geometry.PERCEPTION_SIZE`（540×1200）；
  检测器懒加载、可 `release()`；日志/样本目录有上限。

#### 对战视觉（完全参照 KataCR）

- **part 比例几何**（`geometry.PART_BOXES` / `part_crop`）：part1=时间、part2=竞技场、
  part3=底部卡牌条；手牌用 KataCR 的 `PART3_CARD_BOXES` 标定（**修掉了旧槽位偏左的错位**，
  4 张手牌现在居中）。
- **手牌识别 = 门控分类器优先**（139 卡图库，承担 KataCR 里 ResNet 分类器的角色）+
  本地模板兜底；只有「够像」且「与次佳差距够大」才输出卡名（`recognize_gated`）。
- **单位/塔/圣水**：crbot ONNX（≈ KataCR 的 YOLOv8）+ 颜色读数。
- **时序融合**：`fuse.Tracker` 按 `track_id` 多数投票（≈ KataCR `StateBuilder`）。
- **对局自学（已修好闭环）**：
  - 对局中**即使手牌没认全也产出状态**，否则「认不出→不产状态→学不到→永远认不出」死循环；
  - `BattleLearner` 用**带门控的识别器自动打标** + 跨帧共识 + 默认**不覆盖已有模板**，
    边打边把当前卡组认全，杜绝污染。
- **本机限制**：KataCR 的 YOLOv8(ultralytics) / ResNet(JAX) / PaddleOCR 均依赖
  torch/jax/paddle/opencv，本项目装不上；故用 crbot ONNX + **OCR 自主认卡 + 模板 NCC** 等价替代。
- **自主认卡（OCR，对标 KataCR 的 OCR 读卡名）**：
  - 已装 **RapidOCR**（纯 onnxruntime，走清华镜像）；DeepSeek 生成 139 卡中文名映射
    `vision/card_names_zh.py`（ZH↔EN）。
  - `vision/deck_labeler.py::DeckLabeler`：进卡组界面 -> 点开每张卡 -> OCR 卡面上的中文名
    -> 反查英文 ID -> 按名保存模板（手牌/卡组两处），并把真实卡组写入 `memory/cr_deck.json`。
  - 手牌识别用 `cards_ncc` 模板 NCC（模板来自上面的 OCR 认卡）；旧的直方图/感知哈希/颜色血条识别**已删除**。

> `vision/` 现为 legacy 算法实现，仍被 `perception/detectors` 与自学习调用；新代码请走 `perception/`。

### 6.7 通用 UI 智能体（OCR 语义 + 声明式任务）

给 `ui/` 骨架补上**语义理解**，让 bink 能自主操作各种界面、并识别新界面：

- **OCR 语义** `ui/ocr.py`（RapidOCR）+ `ui/screens.py`（关键词→界面名）：
  - `UiObserver.observe()` 现在会 OCR 当前帧，把界面从无意义的 `s_0003` **命名为**
    `lobby / shop / deck / card_detail / replay / battle_result …`；
  - `UiObserver.tap_text([...])`：按界面文字（「领取/确定/表情/回放」）**定位并点击**，
    坐标不写死。
- **声明式任务** `games/clash_royale/tasks.py`：任务 = 入口关键词 + 步骤（每步一组候选文字）。
  已内置 `claim_rewards / view_replay / send_emote / card_detail`；`TaskRunner` 自动
  「关弹窗 → 回大厅 → 进目标界面 → 逐步点文字」。
  - **实测**：bink 自主关弹窗 → 进「皇室令牌」→ 点「领取」→ 领到奖励。
- **自主认卡** `vision/deck_labeler.py`：点开卡组卡 → OCR 卡名 → 反查英文 ID → 打标模板。
- **自主探索（OCR 驱动，`ui/explorer.py::OcrExplorer`）**：空闲时读当前界面文字 → 给界面命名 →
  挑一个**安全**候选按钮（排除购买/移除/退出等）试点 → 观察结果界面 → 把
  `(源界面, 动作文字) -> 结果界面` 记进**界面图**并落盘。于是 bink **自己慢慢摸索复杂 UI**，
  越用越熟；卡住则 `Navigator`/`inquiry` 兜底问人。

> 目标：`claim_rewards / send_emote / configure_deck / card_detail / view_replay` 等都能自主完成，
> 并随运行不断把新界面纳入界面图。

### 6.8 世界模型 / 情境意识（`games/clash_royale/model.py`）

把「游戏怎么运作」做成**数据**，让 bink 在对战 / 卡组 / 手牌 / UI **各处**都能推理，而不是写死在代码里
（KataCR 只有「对战」这一层意识，这里推广成通用一层）：

- **事实/关系（facts，声明式数据）**：`hand ⊆ deck`、`hand.order_differs_from_deck`
  （对局手牌顺序 ≠ 卡组排列）、`hand.cycle`、`elixir.rate`、`deck_screen.*`、`ui.learn_by_explore`…
  加一条常识只加一条数据。
- **目标（goals，声明式数据）**：`claim_rewards / view_replay / send_emote / card_detail /
  learn_deck / configure_deck / copy_deck` 等**存在世界模型里**（`model.DEFAULT_GOALS` +
  `add_goal`），`tasks.TaskRunner` 只是**通用执行器**（读目标 -> 用界面图/OCR 到达并点击）。
  **加/改任务 = 往世界模型加/改数据，不改执行器。**
- **手牌循环**：由观测维护（`observe_hand`/`note_played`），能推「下一张」、判断某张是否在卡组。
- **界面图**：`源界面 --动作--> 目标界面`，探索器累积、跨会话落盘。
- **消歧（意识落到识别上）**：`disambiguate_hand()` 用「手牌 ⊆ 卡组」剔除误识别，并用循环补全未知槽。
- **贯穿**：`controller.model` 供决策/界面读取；`bot_engine` 把 `context()` 注入对话系统提示词。

### 6.9 对战架构（严格对齐 KataCR）

对战走参考的骨架：**感知 → 特征(State/Action/Reward) → 策略 → 动作**。

- **感知**：`perception/`（**自训 YOLOv8** 单位/塔 + 手牌分类器/NCC + 颜色圣水 + **塔血检测**）
  ≈ 参考的 YOLOv8 + ResNet + OCR，统一融合成 StateV2；**对战感知/特征层**另见 `perceptron/`
  （对齐参考 `katacr/policy/perceptron/`：`utils`/`ocr`/`action_builder`/`reward_builder`/`sar_builder`）。
- **我方动作识别（看人打的关键）** `perceptron/action_builder.py`（对标参考 `ActionBuilder`）：
  由「手牌消失」+ 出牌处 **`elixir` 费用徽章**（`elixir.onnx` 读费用）+ 徽章上方**卡名 OCR**
  反推出牌（卡名/落点/槽位）；`watch_learn` 用它把**人的操作**录成逐帧 `(s,a,r)`。
- **奖励** `perceptron/reward_builder.py`（对齐参考）：逐帧 **OCR 塔血数字**（国王+公主）→
  满血基线归一化的塔血变化 + 破塔(±1)/国王塔(±3) + 开国王塔(±0.1) + 圣水满惩罚；
  读不到数字时回退亮度条比例（旧 `reward.py` 逻辑）。
- **特征契约** `sar.py::build_feature`（对齐参考 `dataset.py::build_feature`）：
  `arena(32,18,4)`（[0]=单位类别索引,[1]=阵营,[2]=**血量比**,[3]=护盾比）+ `arena_mask` +
  `cards(5)` + `elixir` + `towers(6)`（国王/公主塔血）；`encode_action/decode_action` 给出
  `{select(0..4 手牌槽+1), pos(gy,gx), delay}` 动作契约。策略/训练只认它，不碰像素。
  单位血量来自 `perception/bars.py`（取单位上方血条彩色填充比，对标参考的 bar 图像特征）。
- **数据** `katacr_data.py`（移植参考常量并规范化命名）：卡牌花费、单位→卡牌、地面/空中、
  法术/物件/塔集合。`card_registry` 用其补齐 crbot 缺的卡（进化卡 `_ev1` / `mini_pekka`），
  故 126 张卡的花费/角色/对空判断齐全（进化卡不再退化为「未知」）。
- **对手动作反推** `belief.py::OpponentTracker`（对标参考 `ActionBuilder`）：由「本帧新出现的
  敌方单位」反查卡牌（同帧数量/建筑/人海消歧），落成 `actions` 日志（卡名 + 落点 + 时刻）并扣
  估算圣水；`GameAgent` 把 `en_units` 喂进信念（修掉了此前「只传 `units` 导致对手永远不可见」）。
- **策略**：**统一走参考**——`policy.build_policy` 只返回 `RefTorchPolicy`
  （参考原版 StARformer，386 通道，`memory/train/policy_ref_torch.pt`）；模型未就绪/异常**不出牌**
  （**不退回规则**）。特征/动作契约（`sar.py`）不变，上层 `controller` 无感。
  规则策略 `RulePolicy` 仅用于**采集引导**（`collect_battles`，`collect_mode=True`），不参与对战决策；
  旧的 `BCPolicy`（sklearn 行为克隆）与 `policy --train` 已删除。
- **训练侧词表（重要，2026-09-17）**：参考权重的 `cls_emb` 是参考 `unit_list` 的 **155 序**、
  `card_g/card_l` 是 fast_hog 2.6 **牌组局部 11 序**，**都不是** bink 自己的
  `sar.unit_index()`（crbot 97 序）/ `sar.card_index()`（139 张全局序）。
  故 `sar.build_feature_ref` 一律走 `katacr_data.REF_UNIT_INDEX` / `REF_CARD_INDEX`
  （详见[开发日志](docs/DEVLOG.md) §2.4）。
- **运行时回路对齐参考 eval（2026-09-18）**：`RefTorchPolicy` 的 rtg（3.0 起随奖励递减）、
  timestep（本局秒数）、**delay 闸门**（预测 delay>8 则本步不出牌）、**圣水门控**（花费>圣水跳过、
  满 10 强制出）均对齐 `policy/offline/eval.py` + `env/interact_env.py`；接线见[开发日志](docs/DEVLOG.md) §2.7。

> 分工：**对战** = 参考架构（SAR+策略）；**世界模型/情境意识**（§6.8）用于 UI/卡组等非对战。

### 6.10 与 KataCR（参考）对照

| KataCR（参考） | bink（现状） | 关系 |
| --- | --- | --- |
| `split_bbox_params` / `part3_bbox_params` | `geometry.PART_BOXES` / `part_crop` / `PART3_CARD_BOXES` | ✅ 借鉴（含 y 轴修正） |
| `cell2pixel` / 18×32 网格 | `geometry.GRID` / `cell_to_norm` | ✅ 借鉴 |
| `ComboDetector`（YOLOv8，含 `bel`） | **自训 YOLOv8** `cr_det.onnx`（`prepare_part2`→`train_cr`，阵营折进类别）+ `fuse` 阵营投票；`CrbotUnitDetector`（ONNX）为备选 | ✅ 已用 KataCR part2 训练（60ep，mAP50 0.875 / mAP50-95 0.647） |
| `CardClassifier`（ResNet/JAX） | OCR 认卡 + 模板 NCC | 🟰 等价替换（无训练框架） |
| `PaddleOCR` | RapidOCR（onnxruntime） | 🟰 等价替换 |
| `StateBuilder`（时序证据/记忆） | `fuse.Tracker`（track_id 多数投票） | 🟰 同思想 |
| `card_list.py`/`label_list.py`/`state_list.py`（卡牌/单位常量数据） | `katacr_data.py`（规范化移植） | ✅ 已移植（补齐进化卡/单位→卡牌/对空） |
| `ActionBuilder`（对手动作反推） | `belief.OpponentTracker`（出牌反推日志 + 圣水估算） | ✅ 对齐（单位→卡牌消歧，落点/时刻入日志） |
| `ActionBuilder`（**我方/人出牌识别**） | `perceptron/action_builder.py`（费用徽章 + 卡名 OCR + 手牌记忆） | ✅ 已实现（`watch_learn` 看人打采集） |
| `RewardBuilder`（OCR 塔血数字） | `perceptron/reward_builder.py`（OCR 数字，回退亮度条） | ✅ 对齐（±伤害/破塔±1/国王±3/开塔∓0.1/圣水溢出） |
| `OfflineDatasetBuilder`（视频→SAR） | `watch_learn.py`（屏幕逐帧→`memory/train/episodes/*.jsonl`） | 🟰 等价替换（实时屏幕替代离线视频） |
| `RewardBuilder` | `reward.RewardBuilder` | ✅ 对齐（归一化塔血/破塔/开国王塔/圣水溢出） |
| `build_feature`（SAR 张量契约） | `sar.build_feature` | ✅ 对齐 |
| `StARformer` / `DT`（学习策略） | `offline/`（PyTorch 复现）+ `policy.TorchPolicy` | ✅ 已实现（GPU 可训） |
| `InteractEnv`+`SARDaemon`（多进程） | `PerceptionWorker`（线程 + 最新帧 mailbox） | 🟰 同思想（省内存用线程） |
| 离线数据集/生成器/训练 | `offline/data.py` + `offline/train.py` | ✅ 已训出 `policy_torch.pt`（DT；样本 114 条，过拟合，待采更多重训）；采集用 `collect_battles` |
| `delay` 预测 / bar 图像特征 | delay 头已接（bink 仅出牌帧→delay=0）；bar 用**血量比标量**替代图像 | 🟰 语义等价 |

**bink 超出参考的部分**：世界模型/情境意识（§6.8）、通用 UI 自主探索与任务（§6.7）、
OCR 自主认卡、对话/语音/弹幕与游戏打通。

#### 规则策略 → 学习策略（已接链路）

`policy.py` 提供**可插拔策略**：`RulePolicy`（包 `GameAgent`）/ `BCPolicy`（行为克隆，sklearn）/
`TorchPolicy`（DT / StARformer，PyTorch）；`build_policy()` 按优先级挑：torch 模型 > BC > 规则。

> **现状（重要）**：**链路就绪，但学习策略尚未训练** —— `memory/train/policy.pkl` /
> `policy_torch.pt` 均不存在，运行时 `build_policy` 自动退回 **规则策略**。
> 原因是缺数据：现有 `samples.jsonl` 仅 66 条**旧契约**样本（`av=1`，卡索引动作），
> 在新槽位契约下**可用标签为 0**。要训练必须先采集（连手机打 10~20 局，出牌即写 `av=2` 样本）。

1. **采集**：对局中每次出牌，`agent` 把 `(sar.build_feature, encode_action)` + 奖励 + 分集 id
   落盘到 `memory/train/samples.jsonl`（`:func:`policy.collect`）。
2. **训练（行为克隆）**：`python -m game.games.clash_royale.policy --train`
   （sklearn RandomForest），存 `memory/train/policy.pkl`。
3. **训练（DT / StARformer，推荐）**：
   ```shell
   python -m game.games.clash_royale.offline.train --arch dt --epochs 20 --n-step 16
   python -m game.games.clash_royale.offline.train --arch starformer --epochs 20
   ```
   数据 `offline/data.py`（按 `ep` 分集 → return-to-go / 目标动作 / 定长序列，对齐 `sar.py`），
   模型 `offline/model.py`（token `[reward, card+elixir, arena, action]`，因果注意力；
   预测取自 state token，**不看当步动作**，无泄漏），存 `memory/train/policy_torch.pt`。
4. **切换**：下次启动 `build_policy` 自动加载 → `TorchPolicy`（有 GPU 走 CUDA）；无则退 BC/规则。
   对局结束 `planner.reset()` 清上下文。

---

## 7. 会话恢复 / 继续训练指南

### 7.1 环境（重要约束）

- **项目根 = 仓库根**；所有产物（`.temp/`、`memory/`、`game/io/`、`logs/`）都在仓库内。
- 包管理：`uv pip install -r requirements.txt`（也支持 `pip`）。
- venv：仓库内 `.venv/`（解释器 `.venv\Scripts\python.exe` / `.venv/bin/python`）。
- 训练环境（可选）：`torch + CUDA`、`ultralytics`、`opencv-python`；无 GPU 时用 CPU 版
  `onnxruntime` 跑推理即可。训练脚本见 `game/games/clash_royale/vision/yolo/`。
  > 训练用 PyTorch（有 GPU 最好）；运行时识别仍优先 ONNX/零依赖路径。
- 外网：模型下载与 LLM API 需要外网；其余链路可离线跑。

### 7.2 设备

- adb：用你本机 QtScrcpy / scrcpy 自带的 `adb.exe`（或加入 PATH 的 `adb`）。
- 手机：建议渲染分辨率对齐 **720×1280**（检测器按这个口径标定），见 `vision/crbot/README.md`。

### 7.3 自检命令

- `python check.py`（配置/依赖体检）。
- 编译：`python -m compileall <目录>`；导入关键模块。
- 卡采集：`from game.games.clash_royale.vision.card_grid import scan_library`。

### 7.4 已完成 / 待办

- **已完成**：
  - 知识库/技能层/卡采集/自我模型接入；底部导航 + 账号标定。
  - **感知重构 P0–P4**（借鉴 KataCR）：`geometry`/`state_schema`/`constants` 基础层；
    `perception/`（帧采集最新帧单槽 → 检测器 → 时序融合 → StateV2 → 后台线程 mailbox）；
    `controller` 改读 mailbox；删除决策双入口（`planner.py`/`default_tree.py`）。
  - 实机验证：窗口(GDI)/adb/流三种采集可用；感知正确判定「不在对局」；
    全包导入 + `check.py` 通过。
  - **对战 AI 对齐 KataCR**：移植 `katacr_data.py`（卡牌花费/单位→卡牌/对空等，命名规范化），
    `card_registry` 补齐进化卡（126 张）；`belief` 增加对手出牌反推日志并修复 `en_units`
    未入信念的接线 bug；`reward` 对齐参考的归一化塔血/破塔/开国王塔/圣水溢出。
  - **离线策略训练（PyTorch）**：`offline/`（`data.py` 序列/rtg/分集 + `model.py` DT/StARformer +
    `train.py` 训练），`policy.TorchPolicy` 推理并接入 `build_policy`（torch > BC > 规则）；
    环境含 `torch 2.14+cu126`，GPU 可训。冒烟测试（合成样本）DT/StARformer 训练 + 推理通过。
  - **模型/后端互通（单一契约）**：单位名统一经 `katacr_data.norm_unit`（连字符→下划线、
    进化单位归一、`hungry_dragon`→`baby_dragon`），crbot ONNX 与自训 YOLO 两套单位后端产出
    **同一套名字**（96/97 共有，`sar.unit_index` 一致），可互换；`hand.pkl` 已重训到与
    `hand.onnx` 同为 **22 类**（标签集一致）；策略三档（规则 / BC / DT·StARformer）共用同一
    SAR 契约（`arena(32,18,4)`+`towers(6)` / `{select 槽位,pos,delay}`），可热切换、失效自动回退。
  - **对战单位检测器（自训 YOLOv8）**：`prepare_part2.py` 改为**自动解析工作区内的 KataCR part2
    数据集**（优先 `referrence/KataCR-master/Clash-Royale-Detection-Dataset-master/images/part2`，
    可用 `CR_PART2_DIR` 覆盖）→ `cr_yolo`（train 5551 / val 1388，117026 框，nc=310）；
    `train_cr.py` 60 epoch（yolov8s，CUDA）得 P 0.878 / R 0.811 / **mAP50 0.875 / mAP50-95 0.647**，
    自动导出 `vision/assets/cr_det.onnx`（1×3×640×640 → 1×314×8400，DirectML 可用）。
  - **对战统一走参考**：`policy.build_policy` 只返回 `TorchPolicy`（DT/StARformer），模型未就绪
    **不出牌**、不再退回规则；删除 `BCPolicy` 与 `policy --train`；`learning.consolidate` 不再重训
    策略（只重训手牌分类器）；规则策略降级为**采集引导**（`collect_battles`，`collect_mode=True`）。
    另：手牌模板按「卡面区域」裁剪 + 阈值/搜索调优，实机手牌识别已无 `unknown`。
  - **对战感知/特征层对齐 KataCR**（2026-09-16）：新增 `perceptron/`（`utils`/`ocr`/
    `action_builder`/`reward_builder`/`sar_builder`/`elixir_classifier`）；`ocr.py` 支持**区域内
    读数字**（塔血）与卡名容错匹配；`reward_builder` 逐帧 **OCR 塔血数字**；`action_builder`
    识别**我方/人出牌**；`sar.build_feature` 加 `PositionFinder` 同格唯一化；`elixir.onnx` 接线。
  - **看人打采集**：`watch_learn.py`（只读）逐帧落盘 `memory/train/episodes/*.jsonl`（`av=3`）；
    `offline/data.py` 改为**逐帧 rtg + 未来最近出牌(target action)+delay + 过采样**，
    `offline/train.py` 默认 `n_step=50 / max_delay=20`。
  - **参考 StARformer 本地接入（PyTorch 移植，2026-09-16）**：`offline/model_ref.py` 忠实移植
    参考 `policy/offline/starformer.py`——**参数 14,931,040 与参考逐位一致**（bar1/bar2 **各一个**
    CNNBlock、arena CNN、local/global 双 token、StARBlock 组内全连 mask、q/k/v 独立 Dense）；
    `sar.build_feature_ref` 产出**参考 386 通道** arena（`cls+bel+bar1(192)+bar2(192)`），
    `perception/bars.read_unit_bar_images` 从画面裁 **24×8 灰度血条**（`fuse` 挂 `state.units.bar1/bar2`）；
    `policy_ref.RefTorchPolicy` + `policy.build_policy` **只**加载 `memory/train/policy_ref_torch.pt`
    （参考模型；bink 简化 `TorchPolicy`/`policy_torch.pt` 拟合差，**不再用于对战**）。训练走**服务器**（参考原版 JAX + 速猪 replay），
    权重用 `offline/convert_flax.py`（flax→PyTorch）转换。
    消费级显卡（8GB）：**推理够用、训练装不下**（参考 bs32/step50 需 ~14GB）。
- **已完成（2026-09-17，对齐训练侧）**：按服务器 ckpt 真实参数树核对，修掉 4 个阻断问题——
  ① `convert_flax._load_params` 读不到 `CheckpointManager` 布局（丢零填充 + 错 handler）；
  ② 106 个 Dense/LayerNorm **bias 未映射**（会静默保留随机初始化）；③ `policy_ref._tensors`
  读 `st["arena"]`（实际挂在 `"s"` 下）→ `KeyError` 被吞 → **策略永远 wait**；④ arena `int16`
  进 `nn.Embedding` → `RuntimeError`。并新增训练侧词表 `katacr_data.REF_UNIT_LIST(155)` /
  `REF_CARD_LIST(11)`，`sar.build_feature_ref` 改走它。验证脚本
  `bink/.temp/verify_ref_policy.py` **全绿**（244/244 权重载入、bias 非默认、真实 replay 帧
  特征、前向无 NaN、`plan()` 出 `deploy`）。详见[开发日志](docs/DEVLOG.md) §2.4。
- **已完成（参考策略训练，2026-09-18）**：服务器 `screen` 会话跑参考 `train.py`
  （`bink_train_pack_ref`，速猪 replay 221 局 / 266k 帧；原 20 epoch 计划在 epoch 5 改为 10 epoch，
  续训到 **`ckpt/010`，2026-09-18 10:27 完成**）。`post` 自动 `convert_flax`（244/244、missing 0、
  leftover 0）产出 `convert/policy_ref_torch.pt` → 已取回 `memory/train/policy_ref_torch.pt`
  （MD5 `f72fe3996c44df4080e654253940ff5a`）→ `build_policy` 自动启用。详见[开发日志](docs/DEVLOG.md) §2.3/§2.4。
- **已完成（总控启动提速，2026-09-18）**：`openai` 延迟导入 + 麦克风枚举/自学习计数延后到窗口
  显示后；到窗口可交互 **3.7s → ~1.3s**。量测脚本 `.temp/profile_startup.py`，详见[开发日志](docs/DEVLOG.md) §2.6。
- **待办**：
  - **参考策略实战验证**：`memory/train/policy_ref_torch.pt` 已是 epoch-10 最终版（见上），
    连手机进对局确认「加载成功 + 正常出牌」，并观察表现。
  - **bink 简化 DT 策略（2026-09-15，历史遗留）**：`policy_torch.pt`（DT，11 集/180 步/114 标签）
    因样本少而**过拟合**（train acc 1.0），**已不再用于对战**（`build_policy` 只走参考 StARformer）。
    如需再训：`collect_battles` 采样本后 `offline.train`；KataCR 检测数据集只有检测标签、无出牌动作。
  - `watch_replay` / `clan_reply` / `clan_emote` 坐标 TBD；`nav_clan`(0.648) 与
    `free_gift`(0.5,0.85) 为首版估计待校；账号数值接 OCR。
  - 配卡组拖拽（`configure_deck` 目前只到「进牌库」）；对局内飘字 OCR 持续自学习。
  - 清理 legacy：`vision/` 旧识别已删；`crbot_selftest` 等调试入口按需保留。
- **已完成（自主能力）**：
  - **自主认卡组 8/8**：`DeckLabeler` 切「卡组」页 -> 点开每卡 -> OCR 卡名 -> 反查英文 ID，
    写入 `memory/cr_deck.json` + 模板。
  - **自主探索 UI**：`OcrExplorer` 读文字 -> 命名界面 -> 安全试点 -> 记录界面转移（落盘）。
  - **任务**：领奖励（实测通过）、看回放、发表情、卡详情、认卡组、配卡组（进牌库）。
- **已完成（总控接线修复，2026-09-18）**：见[开发日志](docs/DEVLOG.md) §2.9——修好训练按钮崩溃/训错模型、
  自学习状态显示、指挥栏接 LLM 自然语言指挥、主动提问开关、语音教学 hold/落点进参考策略、
  Commander 放牌槽位、麦克风设备回退默认、`enemy_push` 事件（感知→事件→吐槽）等。
- **已完成（识别修复 + 战况播报，2026-09-18）**：见[开发日志](docs/DEVLOG.md) §2.10——单位检测加**竞技场范围
  裁剪**（去掉手牌条 UI 误检）；`locate_cards` 卡框对齐修复（`DeckLabeler` 能点中卡）；
  卡组识别根因=**游戏实际卡组 ≠ 速猪 2.6**（已把 `cr_deck.json` 更新为实际卡组、重建模板、
  卡组超出 `hand_battle` 类别时改用通用 `hand.onnx`）；新增**对局战况播报**
  （`agent.situation_text`，每 8s 口播圣水/手牌/威胁/塔血）。
  **未解决**：非速猪卡组的卡面模型未重训，手牌 NCC 仅 ~2/4~3/4；参考策略词表仅速猪 11 张，
  非速猪卡组无法被策略正确出牌。
- **已完成（实机：塔/播报/界面，2026-09-18）**：见[开发日志](docs/DEVLOG.md) §2.10——`PhoneTowerDetector`
  改 **OCR 读塔血数字**（实测 1527≈50%，旧亮度法误报 0.88）；新增 `agent.play_reason`
  **下牌思路播报**（由真实决策+状态生成，实时口播，非 LLM 自说自话）；`OpsFSM.dismiss_popup`
  OCR 点掉弹窗/结算（待命模式也生效）。**单位检测未解决**：YOLO 漏检常见单位（mega_minion/
  musketeer），需采实机帧重训 `vision.yolo.train_cr`。

---

## 8. 架构现状（重构后总览）

```
入口    control.py / bot.py ── BotEngine(对话内核) ── game.factory.build_controller
                                                       └─ games/clash_royale/agent
                                                            └─ GameController（主循环线程）
                                                                 └─ PerceptionWorker（感知线程）
```

**四个域，各司其职：**

| 域 | 模块 | 数据/模型 |
| --- | --- | --- |
| **感知** | `perception/`（FrameSource→detectors→fuse→StateV2） | crbot ONNX（单位/阵营）、RapidOCR、手牌分类器/NCC、颜色（圣水/塔血） |
| **知识/意识** | `model.py`（WorldModel）+ `constants.py`+`knowledge_data.json` | facts（机制）、goals（任务）、手牌循环、界面图；卡牌属性来自数据 |
| **对战** | `sar.py`（特征契约）+ `reward.py` + `policy.py`（策略） | SAR 张量；策略=**参考 StARformer（唯一）**；对局结束 `learning.py` 巩固（仅手牌分类器） |
| **UI** | `ui/`（observer/explorer/navigator）+ `tasks.py` + `vision/deck_labeler.py` | OCR 语义命名 + 界面图寻路 + 声明式目标 |

**关键数据流**
```
对局：FrameSource→detectors→fuse→StateV2→(世界模型修正手牌)→SAR特征→策略→Command→Executor
空闲：OcrExplorer 读文字→命名→试点→记界面图 / TaskRunner 读世界模型目标→寻路→点
学习：对局采样本(手牌/策略)→对局结束 consolidate→重训→热重载策略
```

**已删除的死板/重复代码**：旧直方图/哈希/颜色血条识别、旧 extractor、`planner.py`/`default_tree.py`、
CR 版 `explorer.py`（写死候选，已被 OCR 探索取代）、写死的卡名表/问题模板/角色花费表（改数据）。

## 9. bink 的「判断意识」现状评估

| 意识 | 现状 | 说明 |
| --- | --- | --- |
| **感知（看见）** | ✅ 有 | 靠**模型/OCR** 认识单位、卡牌、界面文字——不是截图比对 |
| **推理（想到）** | ✅ 有 | `belief`：牌序循环、对手已暴露卡、圣水估算；世界模型：手牌⊆卡组、界面转移 |
| **决策（拿主意）** | ✅ 学习策略（参考 StARformer） | 对战走 `RefTorchPolicy`（参考原版 StARformer，386 通道 SAR 特征，速猪 replay 训练）；模型未就绪/异常不出牌，不退回规则 |
| **自我** | ✅ 有 | `soul`：身份/情绪/技能/目标，随对局演化；人格由自我模型渲染 |
| **好奇（主动）** | ✅ 有 | 主动提问由 **LLM 现场生成**（非写死）；界面探索自主学习 |

**结论**：bink 已有「**看见 + 推理 + 自我 + 好奇**」的意识；**对战决策已是学习策略**
（参考原版 StARformer，速猪 replay 训练，`memory/train/policy_ref_torch.pt`），不再退回规则。

---

## 10. 接线总览 + 自主学习闭环（收尾）

### 10.1 核心链路（全部接线）

| 链路 | 接线 |
| --- | --- |
| 感知 | `agent → perception.VisionExtractor → PerceptionWorker → controller` |
| 状态/意识 | `controller → agent._on_state_wrap → model.WorldModel(observe_hand/disambiguate)` |
| 对战特征/奖励 | `agent → sar.build_feature / reward.RewardBuilder → controller.reward` |
| 决策 | `controller → policy.build_policy → RefTorchPolicy(参考 StARformer) → executor`（无规则兜底） |
| 对局巩固 | `controller._on_match_end → learning.consolidate_async → 重训 + 热重载策略` |
| 自主学习 | `controller(空闲) → learning.SelfStudy → deck_labeler.scan_collection → consolidate` |
| 统一识别 | `vision.card_recognizer`（locate_cards 定位 + HandClassifier 分类）← `HandDetector` 共用 |
| UI 探索 | `controller(空闲) → ui.explorer.OcrExplorer → ui.graph/世界模型` |
| 连麦教学 | `bot_engine → controller.teach → lessons / ui_lessons(UiSkills)`；探索优先复用 |
| 任务 | `controller.tasks → 世界模型 goals → goto_screen/seek → 执行` |

### 10.2 自主学习闭环（bink 自己来）

```
空闲(大厅) ──SelfStudy(节流)──► scan_collection（点开卡 → OCR 读名 → 存真实卡面）
      └─► consolidate（样本够自动重训分类器）→ 热重载
识别：locate_cards(OCR 等级文字定位) + 分类器(真实卡面训练) → 手牌/收藏/任意卡共用
对局：感知→SAR→策略→执行；对局结束 consolidate（重训 + 热重载策略）
连麦：你说怎么点/教知识 → ui_lessons/lessons 学成技能与经验 → 迭代
```

> 记忆点：**参考（KataCR）的「检测+分类」在本机落地** —— 定位用 OCR（拿不到其 YOLO），
> 分类用真实卡面训练的模型（其 ResNet 角色），采集用 OCR 打标（拿不到其数据集），**三者接成闭环**。

### 10.3 数据文件（改知识只改数据）

| 文件 | 内容 |
| --- | --- |
| `games/clash_royale/knowledge_data.json` | 机制 + 139 卡属性（cost/type/target/rarity/role） |
| `games/clash_royale/ui_data.json` | 界面坐标 `ui_map` + 命名关键词 + 探索危险/优先词 |
| `games/clash_royale/vision/card_names_zh.py` | 139 卡中文名 ↔ 英文 ID |
| `memory/cr_deck.json` | 认到的真实卡组 |
| `memory/cr_world.json` | 世界模型（facts / goals / 手牌循环） |
| `memory/train/{hand,hand_battle}.onnx` | 手牌 / 对战手牌分类器（CNN，ONNX） |
| `memory/train/policy_ref_torch.pt` | **对战策略（唯一）**：参考原版 StARformer（386 通道），服务器训练 + `convert_flax` 转换 |

### 10.4 未接线（仅手动工具，不影响运行）

`vision/learn_ops.py`（按钮标定）。
（`card_detector_train.py` / `crbot_selftest.py` / `ui/selftest.py` / `yolo/gen_synth.py`
已于 2026-09-18 清理删除；`policy_torch.pt` / `hand.pkl` 等弃用模型同批删除。）
