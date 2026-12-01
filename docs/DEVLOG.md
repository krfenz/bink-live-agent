# 开发日志（Devlog）

> 这份日志来自项目作者的原始工作记录（2026-09），保留它是为了说明：
> 里面的数字（mAP、启动耗时、训练耗时）都是**实际量出来的**，不是估算。
> 原文档里的本机路径与设备型号已替换为通用表述。

---

## 2. 自检 / 常用命令

- `python check.py`（配置 / 依赖体检）。
- 编译：`python -m compileall <目录>`；导入关键模块验证。
- 卡采集：`from game.games.clash_royale.vision.card_grid import scan_library`。
- **对战单位检测器训练（YOLOv8，PyTorch/GPU）**：
  1. `python -m game.games.clash_royale.vision.yolo.prepare_part2 --overwrite`
     （源优先取 `referrence/KataCR-master/Clash-Royale-Detection-Dataset-master/images/part2`，
     也可用环境变量 `CR_PART2_DIR` 指定；产出 `game/io/datasets/cr_yolo/`，阵营折进类别 `cls*2+bel`）
  2. `python -m game.games.clash_royale.vision.yolo.train_cr --epochs 60 --imgsz 640 --batch 16 --device 0 --workers 4`
     （产出 `cr_yolo/runs/cr_units/weights/best.pt` 并自动导出 `vision/assets/cr_det.onnx`，运行时
     `perception/detectors/yolo_units.py` 直接加载）
  - **现状（2026-09-15）**：已用 KataCR part2 重训 60 epoch（train 5551 / val 1388，nc=310）：
    P 0.878 / R 0.811 / **mAP50 0.875 / mAP50-95 0.647**；`cr_det.onnx`（输入 1×3×640×640，
    输出 1×314×8400，DirectML 可用）。
- **对战 = 统一走参考那一套**（感知 → SAR 特征 → 学习策略 → 动作）：
  - 决策：`policy.build_policy` **只返回 `TorchPolicy`**（DT/StARformer）；模型缺失/异常**不出牌**，
    **不退回规则**。旧的 `BCPolicy`（sklearn 行为克隆）与 `policy --train` 已删除。
  - 训练：`python -m game.games.clash_royale.offline.train --arch dt --epochs 40 --n-step 16`
    （数据 `memory/train/samples.jsonl`，产出 `memory/train/policy_torch.pt`）。
    **按 episode 切 train/val + 早停选最优 + `select` 逆频率类别权重**（小样本防过拟合）；
    `--min-labeled`（默认 50）低于则拒训。
  - 采集（唯一使用规则的地方，**不参与对战决策**）：
    `python -m game.games.clash_royale.collect_battles --target 300 --max-minutes 90`
    （内部 `collect_mode=True` → `RulePolicy` 引导出牌产 `av=2` 样本）。
  - **现状（2026-09-15）**：`policy_torch.pt` **已训练并接入**（DT，11 集 / 180 步 / 114 标签）；
    早停选到 **best epoch=1**（val_loss 3.40，val_sel 0.455 / val_pos 0.545）——**数据太少，
    泛化很差**，实战水平≈规则。**要练好只能多采样本**（目标 500~1000 条）再重训。
    KataCR 检测数据集无出牌动作标签，不能替代采集。

## 2.1 KataCR 检测数据集 → bink 训练对照（2026-09-15）

数据源：`referrence/KataCR-master/Clash-Royale-Detection-Dataset-master/images/`

| 子集 | 用来训 | 命令 | 产出 / 结果 |
| --- | --- | --- | --- |
| `part2`（真实对局帧 + 框） | 单位/塔检测器 YOLOv8 | `vision.yolo.prepare_part2 --overwrite` → `vision.yolo.train_cr --epochs 60` | `vision/assets/cr_det.onnx`；**mAP50 0.875 / mAP50-95 0.647**（保留此版） |
| `card_classification`（2.6 速猪卡图） | 手牌分类器 CNN | 拷进 `game/io/card_samples/<id>/` → `vision.hand_cnn --train --epochs 60` | `memory/train/hand.onnx` + `hand_labels.json`；**30 类，val_acc 0.811** |
| `elixir_classification`（圣水数字 -4..1） | 圣水数字分类器 CNN | `vision.elixir_cnn --import --train` | `memory/train/elixir.onnx` + `elixir_labels.json`；**6 类，val_acc 0.981**（**未接进感知**，现用颜色读数） |
| `segment`（154 类切片） | 生成式合成检测图 | `vision.yolo.gen_synth --n 1500` → 并入 `cr_yolo` 重训 | 合成 1500 张 / 6676 单位框；**试训未增益**（34ep mAP50 0.853 < 真实 0.875），**未采用** |

- 备份：`runs/cr_units/weights/best_real.pt`（真实帧版）；`vision/assets/cr_det.real.onnx` 已于 2026-09-18 清理删除。
- 注意：YOLO 重训要用 `--workers 0` 并在**前台**跑；后台 `Start-Process` 曾出现 `torch.save` I/O 崩溃。

## 2.2 对战感知/特征层（对齐 KataCR `perceptron/`，2026-09-16）

新增包 `game/games/clash_royale/perceptron/`，逐项对齐参考：

| 模块 | 作用 | 对齐来源 |
| --- | --- | --- |
| `utils.py` | 几何 / 编辑距离 / `PositionFinder` 同格唯一化 | `perceptron/utils.py` |
| `ocr.py` | 整帧文字 + **区域内读数字**（塔血）+ 卡名容错匹配 | `perceptron/{utils,action_builder,reward_builder}.py` |
| `elixir_classifier.py` | 圣水/费用数字分类器（`memory/train/elixir.onnx`，负值=费用） | `classification/elixir` |
| `action_builder.py` | **识别我方/人的出牌**：费用徽章 + 徽章上方卡名 OCR + 手牌记忆 | `perceptron/action_builder.py` |
| `reward_builder.py` | 逐帧 **OCR 塔血数字**（国王+公主）→ ±伤害/破塔/开国王塔/圣水溢出 | `perceptron/reward_builder.py` |
| `sar_builder.py` | 串成每帧 `(s, a, r)` | `perceptron/sar_builder.py` |

- **看人打（离线RL数据）**：`python -m game.games.clash_royale.watch_learn --minutes 30 --interval 0.3`
  （**只读**、不操作手机）→ 逐帧 episode 落盘 `memory/train/episodes/<ep>.jsonl`（`av=3`）。
- **离线数据对齐**：`offline/data.py` 逐帧 **rtg** + **未来最近出牌（target action）+ delay** +
  出牌帧 `WeightedRandomSampler` 过采样；`offline/train.py` 默认 `n_step=50 / max_delay=20`。
- **已知偏差（显存所限）**：arena 仍用 **4 通道标量**（类别/阵营/血量/护盾），未用参考的
  **386 通道血条图像**（参考 bs32/step50 需 ~28GB 显存，本机 8GB 跑不动）；`PositionFinder`
  唯一格已对齐。需要严格对齐时可缩小 `n_step/batch` 或降血条分辨率。

## 2.3 参考 StARformer 本地接入（PyTorch 移植，2026-09-16）

目标：让 bink（Windows+PyTorch）能用**参考原版**的离线强化学习策略（速猪）。

- **模型移植** `offline/model_ref.py`：参考 `policy/offline/starformer.py` 的 PyTorch 忠实版。
  参数 **14,931,040** 与参考注释**逐位一致**（关键：参考对 bar1/bar2 **各建一个** CNNBlock；
  arena CNN；local/global 双 token；StARBlock 组内 3 token 全连 + 因果 mask；q/k/v 三个独立 Dense）。
- **386 通道特征** `sar.build_feature_ref`：`arena(32,18,386)=cls(1)+bel(1)+bar1(192)+bar2(192)`；
  血条由 `perception/bars.read_unit_bar_images` 从画面裁 **24×8 灰度**（`fuse` 挂到 `state.units.bar1/bar2`）。
- **运行时** `policy_ref.RefTorchPolicy`：`policy.build_policy` **只**加载
  `memory/train/policy_ref_torch.pt`（参考模型，386 通道）；bink 简化版 `TorchPolicy`
  （4 通道，`policy_torch.pt`，拟合差）**不再用于对战**（历史遗留）。
- **训练（服务器）**：参考原版 JAX 代码 + 速猪 replay 打包在
  `仓库根_train_pack_ref.zip`（`KataCR/` 代码 + `replay/fast_hog_2.6`，221 局）。
  命令见包内 `README_TRAIN.md`（`train.py --cnn-mode cnn_blocks --pred-card-idx --n-step 50`）。
- **权重转换** `offline/convert_flax.py`（包内 `convert/`）：flax orbax checkpoint →
  PyTorch `policy_ref_torch.pt`；先 `--dump` 核对 flax 命名，再 `--out`。
- **8GB 显存**：**推理够用**（模型 ~60MB，决策几十~百 ms）；**训练装不下**
  （参考 bs32/step50 需 ~14GB），故训练放服务器。
- **进展（2026-09-16）**：已在 **AutoDL RTX 4090** 启动训练（`--name StARformer_3L_fast_hog`，
  20 epoch，~4.7 h/epoch，约 94 h；`screen` 会话 `train`，关本地电脑不影响）。环境：conda `katacr`
  （python 3.11）+ `jax[cuda12-local]==0.4.26`（用系统 cuDNN 8.9，省掉 3GB nvidia 轮子）+ torch CPU。
  踩坑与修复（已改进包内 `bink_train_pack_ref/KataCR/katacr/policy/offline/dataset.py`）：
  ① `unit_infos` 有 4 处 `xy=None` → 会 IndexError，已跳过；
  ② **53 帧 `time` 为负（最小 -2989）→ 时间嵌入越界产生 NaN（训 ~40 步即崩）**，已
  `np.clip(..., 0, None)`；③ 原 `requirements.txt` 的 `jaxlib==...+cuda12.cudnn89` 在 PyPI 上不存在，
  须用 `-f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html` 装。
  训完由服务器 `screen` 会话 `post` 自动跑 `convert_flax` 产出 `convert/policy_ref_torch.pt`
  （参数 `--n-unit 155 --n-cards 11 --n-block 6 --max-timestep 299 --max-delay 20`）。
- **进度（2026-09-18 完成）**：原 20 epoch 计划跑到 **epoch 5（ckpt/005）即改为 10 epoch 预算**：
  用服务器 `resume_train.py`（`run_resume.sh`）从 `ckpt/005` 续训 epoch 6–10（LR 按 10 epoch 的
  cosine 退火到 0.1×，`step=19286` 起算，`nan count = 0`；3.95 it/s、约 2.10 h/epoch）。
  **训练已跑完（2026-09-18 10:27），产物 `ckpt/001`…`010`，最终 `ckpt/010`。**
- **训练提速（2026-09-18，2.27×，数学等价）**：见 §2.5。原 4.76 h/epoch → 2.10 h/epoch。
- **权重已取回并接入（2026-09-18）**：服务器 `post` 自动 `convert_flax`（244/244、missing 0、
  leftover 0）→ `convert/policy_ref_torch.pt`（09-18 10:27）→ 已取回
  `bink/memory/train/policy_ref_torch.pt`（MD5 `f72fe3996c44df4080e654253940ff5a`，59,840,194 B）。
  `build_policy` 启动即加载该文件，**无需改代码**；剩余：实机对战验证。

## 2.4 对齐训练侧（2026-09-17，**一切以训练为准**）

按服务器 ckpt 的**真实参数树**逐项核对，修掉 4 个「权重加载即错/即崩」的问题，并补上两张
**训练侧索引表**（bink 自己的 `unit_index()` / `card_index()` 与训练用的编码**不是同一套**）。

### 权重转换 `offline/convert_flax.py`（与包内 `bink_train_pack_ref/convert/` 同步）

- **读 checkpoint 修好**：参考用 `CheckpointManager`（`step_format_fixed_length=3`），布局是
  `<ckpt>/<step>/variables`。旧代码 `int(p.name)` 再 `str()` 会丢零填充（`002` → `2`）且用错
  handler，实测 `FileNotFoundError`。现按目录名原样排序 + 从 `<step>/variables` 用**绝对路径**
  `PyTreeCheckpointer` 读。
- **补齐 106 个 bias**：torch 侧 `nn.Linear`/`nn.LayerNorm` 默认带 bias，旧 `_mapping()` 只映
  kernel/scale，导致**所有 Dense/LayerNorm 的 bias 保持随机初始化**（模型能加载、结果是错的）。
  现全部映射，实测 **244/244，missing 0，leftover 0**。
- **硬校验**：`missing` 非空直接 `SystemExit`，不再静默存出「随机 bias 的坏模型」。

### 训练侧词表 `katacr_data.REF_UNIT_LIST` / `REF_CARD_LIST`

- **单位 155 序**（参考 `label_list.unit_list`）：`king_tower`=0, `skeleton`=15, `musketeer`=71,
  `hog_rider`=80 …；与 bink 的 crbot **97 序**完全不同。
- **卡 11 序**（fast_hog 2.6 **牌组局部**）：`0=cannon, 1=empty, 2=fireball, 3=hog_rider,
  4=ice_golem, 5=ice_spirit, 6=ice_spirit_ev1, 7=musketeer, 8=skeletons, 9=skeletons_ev1,
  10=the_log`，`REF_EMPTY_CARD_INDEX=1`；与 bink 的 **139 张全局序**完全不同。
- `sar.build_feature_ref` **一律走这两张表**（`ref_unit_index` / `ref_card_index`）；
  不在训练词表里的单位**直接跳过**（不伪装成 `king_tower`）。
- 索引表来源与校验：单位 = 参考 `label_list`（与移植的 `vision/katacr_gen/label_list` 逐项一致）；
  卡 = 参考 `card_classification` 目录序 + `EMPTY_CARD_INDEX=1`（并用圣水消耗实测交叉验证）。

### `policy_ref` 运行时崩溃修复

- 特征挂在 `_hist` 条目的 `"s"` 下，旧代码读 `st["arena"]` → `KeyError`，被 `plan()` 静默吞掉
  → **策略永远 `wait`**；
- arena 旧用 `int16`，而 `cls` 要进 `nn.Embedding`（只收 Long/Int）→ `RuntimeError`。
  现 arena 用 `int32`，`model_ref._arena_feat` 再 `.long()` 兜底。
- 推理失败日志从 `debug` 提到 `warning`（静默失败会让「永远不出牌」看起来像正常行为）。

### 验证

- `bink/.temp/verify_ref_policy.py`（可重跑）：词表一致性 → 权重 244/244 载入且 bias 非默认 →
  真实 replay 帧特征 → 前向无 NaN → `plan()` 能出 `deploy`。
- **现状（2026-09-18，最终版）**：`bink/memory/train/policy_ref_torch.pt` = **epoch-10 权重**（`ckpt/010`
  转出；服务器 09-18 10:27 转换 244/244、missing 0、leftover 0，本地 12:08 取回；MD5
  `f72fe3996c44df4080e654253940ff5a`，59,840,194 B）。`verify_ref_policy.py` 通过：244 张量全载入、
  bias 非零、`RefConfig(n_unit=155,n_cards=11,n_step=50,max_timestep=299,max_delay=20,n_block=6,
  cnn_mode=cnn_blocks)`、真实 replay 帧 arena(32,18,386) 索引合法、前向有限、以 `torch_ref` 在 cuda 加载。
  旧 epoch-2 版留在 `policy_ref_torch.ep2.pt`（服务器 `convert/policy_ref_torch.ep2.pt`）。
  `policy.py` / `offline/{__init__,train}.py` 里「`build_policy` 加载 `policy_torch.pt`」的
  过时 docstring 已同步为「只走参考 StARformer」，并删掉 `policy_ref.py` 未用的 `card_index` import。
- **注意**：`verify_ref_policy.py` 最后一项 `历史里已回填模型预测的动作` 是**脚本自身的旧 bug**
  （单次 `plan()` 读到的必然是预测前的占位 `select=0`，epoch-2 权重同样 FAIL），与权重无关。
- 服务器 `post_convert.sh` 已加固：转换前先删旧产物，失败则记日志并退出，
  **不会留下陈旧权重冒充最终版**。

## 2.5 训练提速（2026-09-18，**数学等价**，2.27×）

目标：把 4.76 h/epoch 压下来。先量后改（`Stage 0`）：**DataLoader 只要 0.306 s/batch**，而实际
1.11 s/it → 瓶颈在 GPU/model_step（~0.8 s），**不是取数**；GPU SM 占空比实测仅 ~45%、功耗
160–190 W（4090 满载 ~300–450 W）。再查数据：**arena 单位占用率只有 1.65%**（576 格里平均
9.53 格，全量 266032 帧最大 36 单位）→ 模型 ~98% 的算力在算空格子。

| 改动 | 位置 | 效果 |
| --- | --- | --- |
| `arena` `int32`→`int16`（值域只需 [-1,255]） | `offline/dataset.py`（两处 `np.zeros/np.empty`） | 每 batch 的 arena 从 1.4 GB → 0.7 GB，减少 host↔device 搬运 |
| **bar CNN 只算有单位的格子** | `offline/starformer.py`（`StARformer.__call__`） | 卷积 batch 维 576 → `BAR_CNN_MAX_UNITS=64`，约 9× |
| micro-batch 32→16（`accumulate` 4→8） | `resume_train.py --batch-size 16` | 峰值显存减半；**有效 batch 仍 128，LR 调度不变** |

- **bar CNN 稀疏化为什么无损**：`starformer.py` 里 `arena = arena * arena_mask[..., None]`，空格子
  的 15 通道特征**恒为 0**。所以只对前 K 个有单位的格跑 bar CNN、其余填 0，与稠密计算**逐位一致**
  （已用 `.cache/sparse_barcnn_check.py` 验证：全空 / 典型 / 接近 K 三种情形 `max|dense-sparse| = 0`）。
  参数树不变（244 张量、`CNNBlock_0/1/2` 命名不变），所以 `convert_flax.py` 与 bink 的
  `offline/model_ref.py` **都不用改**（bink 推理仍走稠密路径）。
- **结果**：4.76 h/epoch → **2.10 h/epoch**（3.95 it/s，每 epoch 30859 步）。
- **踩坑：续训 OOM**。`resume_train.py` 首次用 bs32 启动即 `RESOURCE_EXHAUSTED`（要一次分配
  9.44 GiB）。看 `BufferAssignment` 峰值是 **local self-attention `f32[1600,4,153,153]` × 6 个
  StARBlock**（各 571 MB），与本次改动无关——原 20-epoch 跑得下去是因为它的 BFC 池在编译前
  已经长大，编译期内存预算更大。修法：`run_resume.sh` 里 `XLA_PYTHON_CLIENT_MEM_FRACTION=.90`
  + `--batch-size 16`。
- **续训机制**：`resume_train.py` 复刻 `train.py` 的训练循环，差别是 ①`--total-epochs 10` 决定
  LR 退火跨度（`lr_fn` 的 `second_steps = total_epochs*steps_per_epoch//accumulate`）；②
  `args.path_logs` 指回**原 run 目录**，让 `ckpt/006..010` 与 `001..005` 同目录，`post_convert.sh`
  的 `steps[-1]` 才能取到 010；③ 用 `PyTreeCheckpointer` 读 `<ckpt>/<step>/variables` +
  `<ckpt>/<step>/config/metadata` 的 `_step`（**不要**用 `CheckpointManager.restore`，它要求
  sharding 与当前设备一致，CPU 上会 `SingleDeviceSharding with Device=cuda:0 was not found`）。
  ckpt **不含 Adam 动量**，续训前几十步 loss 会抖，属正常。

## 2.6 总控启动提速（2026-09-18）

用 `.temp/profile_startup.py`（分段计时）+ `.temp/profile_ui.py`（cProfile）+ `python -X importtime`
量出瓶颈后做了两处低风险改动，**到窗口可交互 3.7s → ~1.3s**（`import control` 2.27s → 0.54s）：

| 改动 | 位置 | 效果 |
| --- | --- | --- |
| `openai` 延迟导入（移入 `__init__`） | `pipeline/llm/adapters/{cloud_llm,local_api_llm}.py` | 启动不再导入 `openai`(+aiohttp)，省 ~0.76s；`PipelineHub` 本就延迟实例化 |
| 麦克风枚举 / 自学习计数延后到显示后 | `control.py`（`__init__` 里 `QTimer.singleShot`；去掉建窗期调用） | 建窗 1.03s → 0.42s（PyAudio 48 设备 ~0.2s、导入 clash_royale 包 ~0.35s 不再挡首帧） |

- 说明：`torch` / `onnxruntime` / `pyaudio` 本就未在启动导入；`_learn_counts` 仍需 `import
  game.games.clash_royale.policy`（触发整包 `__init__`），故移到显示后。
- 复测：`python -X importtime -c "import control"` 中 `openai`/`aiohttp` 已**不在**启动导入列表。

## 2.7 运行时回路对齐参考 eval（2026-09-18）

对照 `referrence/KataCR-master/.../policy/offline/eval.py` + `policy/env/interact_env.py`，
把 `RefTorchPolicy` 的**运行时回路**补齐（此前只对齐了「结构」，回路 4 项没对齐）：

| 项 | 参考 | bink 改前 | 改后 |
| --- | --- | --- | --- |
| rtg | `base_rtg=3`，每步 `max(rtg-r, 1)` | 恒 `0` | 同参考 |
| timestep | `s['time']`（本局秒数） | 自增计数器 | 秒数（无 `time` 则回退计数） |
| delay | `delay<=8` 才出牌（`env.step(max_delay=8)`） | 忽略 delay | `delay>8` 本步不出牌 |
| 圣水 | 花费>圣水跳过；满 10 强制出牌 | 无门控 | 同参考 |

- **接线**：`agent.py::_on_state_wrap` 每帧把 `reward.update()` 结果挂到 `base_agent.frame_reward`，
  `RefTorchPolicy.plan` 读它算 rtg——两者是**同一个 `GameAgent` 实例**（`build_policy(base_agent)`）；
  `reset()` 复位 `_rtg`/`_t0`（对局结束 `_on_match_end` 会调）。
- `_card_cost` 优先 `katacr_data.cost`，查不到则**跳过**圣水门控（避免对未知/进化卡误判）。
- 动作 token 仍配**上一帧**动作（`_add_sart(s_t, a_{t-1})`），且记录的是「意图动作」（参考语义）。
- 验证：`.temp/verify_ref_policy.py` 全绿；实机一局存活 ~150s（改前 ~76s），`delay=0/1/2/3/4` 生效。

## 2.8 放牌/识别对齐参考 + 训练数据清理（2026-09-18）

### 放牌架构对齐参考（`InteractEnv._act`）
- `executor.py::AdbClashRoyaleExecutor.execute` 由「adb swipe 拖拽」改为 **两次 tap**：
  先点手牌槽中心（选卡）→ `sleep(0.05)` → 点竞技场格（放牌），对齐参考
  `tap_screen(part3槽) → tap_screen(part2格)`（`policy/env/interact_env.py::_act`）。

### 卡牌识别一律走图像（**关掉 OCR 认卡组**）
- `agent.py`：不再起 `DeckLabeler` 的 OCR 认卡组线程，`self_study=None`（OCR 读中文卡名不稳）。
- 卡组/手牌识别统一用**图像**：`cards_ncc.CardMatcher`（16×22 灰度 NCC，**尺度无关**，
  卡组大卡图 ↔ 对局小手牌通吃）+ `hand_classifier` CNN。卡面模板 `vision/assets/cards{,_deck}/`。
- 用配卡界面卡面重建了 8 张速猪模板（`cards_deck`）；旧卡组 `hand_battle.onnx` 已改名 `.old` 停用。
- `memory/cr_deck.json` = 速猪 2.6：`ice_golem/fireball/skeletons/hog_rider/cannon/musketeer/ice_spirit/the_log`。

### 训练数据清理（2026-09-18，用户确认）
- **删除**（脏训练截图/中间产物，约 3.2G）：`game/io/{card_detect,card_detect_runs,card_capture,
  hand_capture,hand_capture2,card_sprites,cards_captured,detect_bg,card_classification,unknown_units}`、
  `.temp/card_yolo{,2,3}`、`.temp/**/*.{jpg,png,txt,mp3,wav}`。
- **保留**（干净/正确）：`game/io/card_samples`（单张卡训练）、`game/io/elixir_samples`、
  `game/io/datasets/Clash-Royale-Replay-Dataset`（官方 replay，评估用）、
  `memory/train/*`（在用模型）、`vision/assets/*`、KataCR `images/card_classification`（用户要求保留）。

### 死代码/冗余清理（2026-09-18，用户确认「安全删」）
- **删调试/未用脚本**：`_perf_probe.py`、`mic_test.py`、`ui/selftest.py`、
  `vision/{crbot_selftest,card_detector_train}.py`、`vision/yolo/gen_synth.py`（未采用）。
- **删弃用模型/备份**：`memory/train/{policy_torch.pt,hand.pkl,hand.pkl.bak,hand.onnx.bak*,
  policy_ref_torch.ep2.pt,hand_battle.onnx.old,hand_battle_labels.json.old}`、
  `vision/assets/cr_det.real.onnx`、`.temp/{art_clf,card_lib}.onnx`。
- **删冗余数据副本**：`game/io/datasets/Clash-Royale-Detection-Dataset`（用 referrence 里的）、
  `game/io/datasets/cr_yolo`（可由 `vision.yolo.prepare_part2` 从 part2 重建）。
- **保留**：`learning.py`、`model_manager.py`、`mind/bus.py`、`viewer.py`（重规划可能要用/是入口）。

## 2.9 总控接线修复（2026-09-18）

针对「总控很多地方没连起来」做的一轮接线/修 bug（不改对战「纯参考」原则）：

| 问题 | 位置 | 修复 |
| --- | --- | --- |
| 训练按钮一点就 `AttributeError`（`self.log` 不存在） | `control.py` `_train_learning` | 改用 `self._append_log` |
| 「训练手牌分类器」训的是**没人用**的 `hand.pkl`；「训练对战策略」导入不存在的 `policy.train` | `control.py` | 手牌 → `hand_cnn.train_battle()`（产出实战用的 `hand_battle.onnx`）；策略 → `offline.train.train(args)`（产出 `policy_torch.pt`，采集/离线用） |
| 自学习状态永远显示「未训练」（检查的是已删的 `.pkl`） | `control.py` `_learn_counts` | 改查 `hand_battle.onnx` / `policy_ref_torch.pt` |
| 指挥栏/快捷按钮绕过 LLM，只走写死关键词 | `control.py` `_quick_command` | 改走 `engine.submit(text, source="command")`，由后台线程跑 `command_nl`（LLM 结合当前界面），不阻塞界面 |
| 「让它提问」点了永远没反应（`in_match=True` 直接 return） | `control.py` `_ask_game` | 改 `in_match=False`；`controller.maybe_ask` 不再受 `autonomy` 限制（由总控「允许主动提问」开关控制） |
| 语音教的「留着 / 落点」不影响实战（参考策略不读 `lessons`） | `policy_ref.py` `plan` | 出牌前查 `lessons.is_hold()`（按住则不出）、`lessons.position()` 覆盖落点；实时指挥 `is_held()` 同样生效 |
| LLM 指挥官 deploy 永远点 0 号槽 | `commander.py` `execute` | 按当前手牌解析 `slot`（`hand.index(card)`） |
| 麦克风设备名写错/被拔掉 → 耳朵整个不启动 | `ears.py` `PyAudioSource._resolve_device` | 找不到就**退回系统默认输入**并告警（不再抛异常关掉耳朵） |
| `enemy_push` 事件永不触发（读 `raw["en_units"]`，感知只给合并 `units`） | `events.py` `detect_cr_events` | 从 `units` 按 `team` 数敌方单位 |
| 系统提示谎称「决策树 + LLM 兜底」 | `bot_engine.build_system_prompt` | 改为「参考 StARformer 策略」；`llm_fallback` 开启时才提 LLM 兜底 |

- 未改（有意）：`clash_royale.llm_fallback` 仍默认关（且只对旧 `GameAgent` 生效，参考策略不用它）；
  `force_tactic`（防守/进攻）在参考策略下仍是 no-op——参考策略没有「战术」概念，只有选牌+落点。
- 验证：`.temp/diag_engine.py`（起内核 10s）耳朵启动、弹幕连上、语音提问+合成+口播、参考策略加载；
  `.temp/verify_fixes.py`（模型路径、离线训练入口、Commander 槽位、lessons hold/落点、系统提示）。

## 2.10 识别修复 + 战况播报（2026-09-18，实机 1080×2400）

实机排查「单位 / 塔 / 卡牌识别有问题」，结论与修复：

### 单位识别
- **竞技场外误检**：YOLO 把手牌条/底部导航等 UI 误检成单位（如 `unknown @ y≈0.81`），
  污染敌我单位计数。`yolo_units.py` 加 **竞技场范围裁剪** `ARENA_X=(0.02,0.98)`、
  `ARENA_Y=(0.06,0.79)`，框中心在范围外的直接丢弃。实测 f00 单位从 6 → 5（去掉 1 个 UI 误检）。
- 塔：`PhoneTowerDetector` 亮度法实测正常（满血 ~0.95、随掉血下降）；塔的 OCR 数字路径
  （`reward_builder`）仍走亮度兜底，未动。

### 卡牌识别（**根因：卡组/模型不匹配，不是代码 bug**）
- 实机 `memory/cr_deck.json` 记的是**速猪 2.6**，但游戏里**当前卡组是另一副**：
  `goblin_cage / barbarian_barrel / electro_spirit / rascals / royal_recruits / zappies /
  royal_hogs / flying_machine`（平均 4.0）。卡组池过滤把真卡排除 → 手牌全错。
- 已把 `cr_deck.json` 更新为**实际卡组**，并用卡组界面卡面重建 `cards_deck/` 模板（含新增 `rascals`）。
- `hand.py`：`hand_battle.onnx` 只认速猪 8 类；**当前卡组超出它类别时改用通用 `hand.onnx`（38 类）**。
- `cards_ncc.py`：匹配只比**卡面插画**（裁掉边框/等级条/费用徽章）——进化卡紫边 vs 普通金边
  曾把同一张卡认成别的；`cards_deck` 模板优先于通用 `cards`。
- `card_grid_detect.locate_cards`：卡框高度改由**宽高比**推算（原来用行距，被下方收藏预览行
  拉大 → 卡框整体上移 → `DeckLabeler` 点不中卡、认 0 张）。修复后卡框与 8 张卡对齐。
- **现状（仍未解决）**：手牌 NCC 准确率约 **2/4~3/4**（`goblin_cage`、`flying_machine` 常认错），
  因为**当前卡组的卡面/模型没重新训练**。要可靠识别，二选一：
  ① 把游戏卡组换回**速猪 2.6**（整套模型/策略都是为它标定的）；② 采集样本 + 重训手牌分类器
  （`BattleLearner` 采样 → `hand_cnn.train_battle`）。参考策略 `policy_ref_torch.pt` 的词表也
  只有速猪 11 张，**非速猪卡组无法被策略正确出牌**。

### 战况播报（新）
- `agent.situation_text(raw)`：把当前 StateV2 说成一句中文（圣水/手牌/敌我威胁/我塔血量）。
- `agent._on_state_wrap` 里**对局中每 8 秒**调一次 `on_comment`（→ `speak_text` → TTS/RVC + 口播），
  节流在 `_narrate`。示例：`圣水10，手里是野蛮人滚桶，场上暂时没威胁，我右塔还剩95%血。`
- 验证：`.temp/diag_perception.py`（实机抓帧跑感知）、`.temp/capture_match.py`（进对局采帧）、
  `.temp/enter_battle.py`（进对局采帧）、`.temp/run_engine_match.py`（起内核打一局看播报）。

### 塔识别：改 OCR 读真实血量（2026-09-18 实机）
- `PhoneTowerDetector` 增加 **OCR 读塔血数字**（`TOWER_HP_REGIONS`，节流 1s）：
  `ratio = 当前 / 满血基线（本局最大值）`；亮度条降级为兜底（保证四座塔都有值）。
- 实测 m11：我方右塔 OCR=**1527**（≈50%），旧亮度法却报 0.88 —— 修复后塔血**准确**。

### 下牌思路播报（新，**实时 + 贴合真实决策**）
- `agent.play_reason(raw, params)`：由**实际要下的牌 + 当前状态**生成「为什么下这张牌」，
  不是 LLM 自由发挥；`agent._on_command_wrap` 在下牌命令落地时立即调 `on_comment`（节流 2s）。
- 实机日志示例：`先下野蛮人滚桶到左路对面半场稳一下场面。` /
  `对面中路有2个单位，我下哥布林牢笼防守，放右路对面半场。` / `圣水快满了，我下电击精灵过一张。`

### 界面识别（新）
- `OpsFSM.dismiss_popup`：OCR 找「确定/领取/继续/好的/关闭/知道了」点掉弹窗/结算；
  `GameController` 在**待命模式**也会调用它（否则卡在奖励/结算页连指挥都下不了）。

### 单位识别（**未解决，需重训模型**）
- 实测 YOLO `cr_det.onnx` **漏检常见单位**（mega_minion / musketeer，conf 降到 0.02 也无框），
  却在手牌条/UI 处误检（已用竞技场裁剪滤掉）。ONNX 输入固定 640，放大/裁剪都无改善。
- 结论：**要准只能重训**——采实机帧 → 标注 → `vision.yolo.train_cr`（KataCR part2 与当前
  游戏版本/美术有域差）。
