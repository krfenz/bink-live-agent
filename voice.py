"""
bink.voice —— 免费语音合成与播放（无需 API Key）

使用微软 Edge TTS（edge-tts），支持多种中/日/英音色。
适合快速让机器人“开口说话”；想要专属角色音色可后续换成 GPT-SoVITS。

用法：
    from voice import speak, synthesize
    speak("你好，我是 bink")                 # 合成并播放
    path = synthesize("你好")                # 只合成，返回音频文件路径
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import edge_tts

from common.concurrent.async_runner import AsyncRunner
from common.sysinfo import setup_temp_dir

# 常用音色（更多可用 `edge-tts --list-voices` 查看）
VOICES = {
    "晓晓-女-温柔": "zh-CN-XiaoxiaoNeural",
    "云希-男-阳光": "zh-CN-YunxiNeural",
    "云健-男-沉稳": "zh-CN-YunjianNeural",
    "晓伊-女-活泼": "zh-CN-XiaoyiNeural",
    "七海-日-女": "ja-JP-NanamiNeural",
    "Aria-英-女": "en-US-AriaNeural",
}

DEFAULT_VOICE = "zh-CN-XiaoxiaoNeural"


async def _synthesize(text: str, voice: str, out_path: Path) -> None:
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(str(out_path))


def synthesize(text: str, voice: str = DEFAULT_VOICE, out_path: str | Path | None = None,
               timeout: float = 30.0) -> Path:
    """把文字合成为音频文件，返回文件路径（默认 mp3）。**命中缓存则直接复用**。"""
    setup_temp_dir()
    if out_path is None:
        # 稳定文件名（含音色），避免 hash() 每进程随机化导致撞名/复用。
        digest = hashlib.md5(f"{voice}|{text}".encode("utf-8")).hexdigest()[:12]
        out_path = Path(tempfile.gettempdir()) / f"bink-tts-{digest}.mp3"
    out_path = Path(out_path)
    # 缓存命中（同一句同音色已合成过）：直接用，省一次网络合成（常见话术零延迟）。
    try:
        if out_path.exists() and out_path.stat().st_size > 0:
            return out_path
    except Exception:
        pass
    AsyncRunner.instance().run(_synthesize(text, voice, out_path), timeout=timeout)
    return out_path


def play(path: str | Path) -> None:
    """用 pygame 播放音频文件（阻塞直到播放结束）。"""
    import pygame

    pygame.mixer.init()
    pygame.mixer.music.load(str(path))
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)
    pygame.mixer.music.unload()


def speak(text: str, voice: str = DEFAULT_VOICE) -> Path:
    """合成并立即播放。"""
    path = synthesize(text, voice=voice)
    play(path)
    return path
