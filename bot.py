"""
bink 机器人主程序：对话 + 语音 + B 站弹幕 + 主动交流（命令行版）。

运行：
    python bot.py                 # 默认读取 config.yaml
    python bot.py my_config.yaml

功能：
    - 手动输入文字聊天（控制台）
    - 监听 B 站直播间弹幕并自动回复（config.yaml -> live_stream.bilibili）
    - 空闲一段时间后主动说话（config.yaml -> proactive）
    - 用 edge-tts（可选 RVC）朗读回复（config.yaml -> voice）

内核在 bot_engine.BotEngine 里，和可视化总控 control.py 共用同一份实现。
"""

import sys

from loguru import logger

from bot_config import load_bot_config
from bot_engine import BotEngine
from common.sysinfo import setup_temp_dir

logger.add("bink.log", rotation="5 MB", encoding="utf-8", enqueue=True,
           format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}")


def main():
    setup_temp_dir()
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    try:
        config = load_bot_config(config_path)
    except FileNotFoundError as e:
        print(e)
        return

    def on_reply(response, source, username):
        print(f"{config.character.bot_name}> {response}")
        logger.info(f"{config.character.bot_name}> {response}")

    def on_event(kind, message):
        if kind == "danmaku":
            print(f"[弹幕] {message}")
        elif kind == "danmaku_connect":
            print(f"[弹幕] 已连接 B 站直播间：{message}")
        elif kind == "danmaku_disconnect":
            print("[弹幕] 与 B 站服务器断开连接。")

    engine = BotEngine(config, on_reply=on_reply, on_event=on_event)
    engine.start()

    print(f"bink 机器人已启动（{config.character.bot_name}）。输入文字可手动聊天，输入 q 退出。")
    try:
        while engine.running:
            try:
                text = input()
            except (EOFError, KeyboardInterrupt):
                break
            text = text.strip()
            if text.lower() in ("q", "quit", "exit"):
                break
            if text:
                engine.submit(text)
    finally:
        engine.stop()
        print("再见！")


if __name__ == "__main__":
    main()
