"""
启动 Live2D 形象窗口（独立运行）。

用法：
    python viewer.py resources/models/你的模型/xxx.model3.json
    python viewer.py <model3.json> --wav 音频.wav    # 顺便播放并做口型同步

模型从哪来：见 resources/models/README.md
"""

import argparse
import threading
from pathlib import Path

from services.live2d.config import Live2DViewerConfig
from services.live2d.live2d_viewer import Live2DViewer


def main():
    parser = argparse.ArgumentParser(description="bink Live2D 查看器")
    parser.add_argument("model", help="xxx.model3.json 的路径")
    parser.add_argument("--wav", default=None, help="要播放并做口型同步的音频文件（可选）")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=960)
    args = parser.parse_args()

    if not Path(args.model).exists():
        print(f"模型文件不存在：{args.model}\n请先看 resources/models/README.md 准备模型。")
        return

    config = Live2DViewerConfig(
        model3_json_file=args.model,
        win_width=args.width,
        win_height=args.height,
    )
    viewer = Live2DViewer(config)

    # 可选：播放音频并做口型同步
    if args.wav:
        wav = Path(args.wav)
        if not wav.exists():
            print(f"音频文件不存在：{wav}")
            return
        from voice import play

        viewer.sync_lip(wav)
        threading.Thread(target=play, args=(wav,), daemon=True).start()

    print("正在打开 Live2D 窗口...")
    viewer.start()


if __name__ == "__main__":
    main()
