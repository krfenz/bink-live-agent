# YOLO 自学习（皇室战争单位识别）

目标：单位识别不靠过时的第三方模型，而是在 bink 内**自己采集、自动打标、持续训练**。

## 目录

```
game/io/yolo/           # 数据与产出（都在 G 盘）
├── images/             # 采集的对局帧
├── labels/             # YOLO 标签（自动打标，可人工修正）
├── dataset.yaml        # train.py 自动生成
└── runs/               # 训练输出（best.pt 等）
```

## 闭环

```
1. 采集   python -m game.games.clash_royale.vision.yolo.collect --n 200
          （抓对局帧 → 用 crbot 单位模型当“老师”自动出框 → 存 images/labels）
2. 修正   抽查 labels，人工改错（可选，但推荐）
3. 训练   pip install ultralytics
          python -m game.games.clash_royale.vision.yolo.train
4. 替换   把训练好的 best.pt 导出 onnx，替换 vision/crbot/assets/models 里的老师模型
```

## 说明

- 「老师」是 crbot 的旧模型（弱监督），标签不完美；**人工抽查**能显著提升质量。
- 采集分辨率按 crbot 的 368×652（当前单位模型口径）。若以后改原生比例，需同步改
  `SCREENSHOT_SIZE` 和模型输入。
- 训练建议在 GPU（你的 4070）上跑，YOLOv8n 几十分钟~几小时。
- 全流程不写 C 盘；数据都在 `bink/game/io/yolo/`。

## 用 KataCR part2 真实帧训练（推荐，已跑通）

自采闭环依赖手机与弱监督老师；更稳的是直接用 **KataCR 的 part2 真实对局数据集**（人工标注）：

```
1. 转换  python -m game.games.clash_royale.vision.yolo.prepare_part2 --overwrite
         （源优先取 referrence/KataCR-master/Clash-Royale-Detection-Dataset-master/images/part2，
           可用环境变量 CR_PART2_DIR 覆盖；产出 game/io/datasets/cr_yolo/，阵营折进类别 cls*2+bel）
2. 训练  python -m game.games.clash_royale.vision.yolo.train_cr \
           --epochs 60 --imgsz 640 --batch 16 --device 0 --workers 4
         （产出 cr_yolo/runs/cr_units/weights/best.pt，并自动导出 vision/assets/cr_det.onnx）
```

- **现状（2026-09-15）**：train 5551 / val 1388、nc=310（155 单位 ×2 阵营）、117026 框；
  yolov8s 60 epoch（CUDA）：P 0.878 / R 0.811 / **mAP50 0.875 / mAP50-95 0.647**。
- `cr_det.onnx`（输入 1×3×640×640，输出 1×314×8400）由 `perception/detectors/yolo_units.py`
  在运行时加载（DirectML/CPU），单位名经 `katacr_data.norm_unit` 与 crbot 后端统一。
- 资源：训练在 GPU 跑（RTX 4070 Laptop 8G，batch 16 可容纳），约 1 小时；缓存/临时文件全在
  工作区（见 `.gitignore`）。
