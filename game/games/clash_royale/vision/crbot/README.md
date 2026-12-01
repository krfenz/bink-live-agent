# crbot（移植自 ClashRoyaleBuildABot）

本目录是从开源项目 **ClashRoyaleBuildABot**（作者 Pbatch 及贡献者，见其 LICENSE）
移植/裁剪的检测栈，用于皇室战争的视觉识别。

## 来源与归属

- 上游：`github.com/Pbatch/ClashRoyaleBuildABot`
- 移植内容：`constants.py`、`namespaces/`、`detectors/`（`constants`/`namespaces`/`detectors`）。
- 改动：把绝对 import 改成包内相对 import；资源路径指向本目录 `assets/`；去掉 GUI/emulator 依赖。
- 用途：**仅供个人学习研究**。Supercell 禁止用自动化参与正式对局。

## 检测器

| 文件 | 作用 | 依赖 |
| --- | --- | --- |
| `detectors/unit_detector.py` | 场上单位（YOLO→ONNX，95 类）+ 阵营判定 | `onnxruntime` |
| `detectors/side_detector.py` | 单位阵营（我方/敌方） | `onnxruntime` |
| `detectors/card_detector.py` | 手牌（感知哈希 + 匈牙利匹配，139 卡图） | `PIL`, `scipy` |
| `detectors/number_detector.py` | 塔血 + 圣水（颜色边界，不用 OCR） | `numpy`, `PIL` |
| `detectors/screen_detector.py` | 屏幕状态（大厅/对局/结算） | `PIL` |

## 关键：分辨率必须对齐 720×1280

上游所有坐标（卡槽、塔血框、圣水框、tile 网格）都按 **显示 720×1280 / 截图 368×652** 标定，
单位模型也是这个取景训练的。所以使用前先把设备渲染成 720×1280：

```powershell
adb shell wm size 720x1280
adb shell wm density 320
# 还原：
adb shell wm size reset
adb shell wm density reset
```

抓到的帧缩放到 **368×652** 再送进检测器。

## 资源

```
assets/
├── models/  units_M_480x352.onnx（单位，29.5MB）+ side.onnx（阵营）
└── images/  cards/*.jpg（139 张卡图）+ screen/*.jpg（4 张屏幕模板）
```
