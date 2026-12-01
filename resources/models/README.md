# resources/models

这个目录放**可选的**本地模型（默认被 `.gitignore` 忽略，不会进仓库）。

常见内容：

| 文件 | 用途 | 来源 |
|---|---|---|
| `qwen2.5-3b-instruct-q4_k_m.gguf` | 本地从模型（`local_model.py`） | Hugging Face，自行下载 |
| RVC 音色权重 `*.pth` / `*.index` | 变声用的音色 | 你自己训练的，或放在 RVC 安装目录 |
| Live2D 模型 `*.model3.json` | 形象 | Live2D 官方/自制，注意授权 |

视觉权重（YOLO/ONNX）不在这里，用脚本放到对应位置：

```bash
python scripts/fetch_assets.py --check     # 看缺什么
python scripts/fetch_assets.py --from "D:\你的工程\bink"   # 从本地已有工程拷贝
```

> 所有模型文件都不要提交到 git：体积大，且授权各不相同。