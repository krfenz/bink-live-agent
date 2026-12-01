"""
bink 入口示例：加载配置 -> 构建管线 -> 文字聊天（可选语音朗读）。

运行：
    python main.py                      # 默认读取 config.yaml，纯文字聊天
    python main.py --speak              # 聊天并朗读回复（免费 edge-tts）
    python main.py --once "你好"        # 只问一句就退出
    python main.py --voice zh-CN-YunxiNeural --speak
    python main.py my_config.yaml       # 指定配置文件
"""

import argparse
import sys

from common.sysinfo import setup_temp_dir
from hub import PipelineHub, load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="bink 文字聊天示例")
    parser.add_argument("config", nargs="?", default="config.yaml", help="配置文件路径")
    parser.add_argument("--speak", action="store_true", help="用 edge-tts 朗读回复")
    parser.add_argument("--voice", default=None, help="edge-tts 音色，如 zh-CN-YunxiNeural")
    parser.add_argument("--once", default=None, help="只发送一句话后退出")
    return parser


def main():
    setup_temp_dir()
    args = build_parser().parse_args()

    try:
        config = load_config(args.config)
    except FileNotFoundError as e:
        print(e)
        return

    hub = PipelineHub(config)
    print("已启用管线:", ", ".join(hub.available()) or "(无)")

    if hub.llm is None:
        print("LLM 管线未启用，无法聊天。请编辑 config.yaml。")
        return

    # 语音模块（按需导入，避免没装 edge-tts 时影响纯文字聊天）
    speak = None
    if args.speak:
        try:
            from voice import DEFAULT_VOICE, speak as _speak
            voice = args.voice or DEFAULT_VOICE
            speak = lambda text: _speak(text, voice=voice)
            print(f"语音朗读已开启，音色：{voice}")
        except Exception as e:
            print(f"[警告] 语音功能不可用：{e}")

    history = []

    def reply(text: str):
        nonlocal history
        try:
            prediction = hub.chat(text, history)
        except Exception as e:
            print(f"[出错] {type(e).__name__}: {e}")
            return
        if prediction is None:
            print("机器人> (无响应)")
            return
        history = prediction.history
        print("机器人>", prediction.response)
        if speak is not None and prediction.response:
            speak(prediction.response)

    # 单次问答模式
    if args.once is not None:
        print("你>", args.once)
        reply(args.once)
        return

    # 交互模式
    print("输入内容开始聊天，输入 q 退出。")
    while True:
        try:
            text = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in ("q", "quit", "exit"):
            break
        if not text:
            continue
        reply(text)


if __name__ == "__main__":
    main()
