"""bink 耳朵：麦克风采集 + 静音检测（VAD）+ 语音识别（ASR）。

只负责「把一段人声交给 ASR，再回调文字」；具体用哪家 ASR 由调用方
通过 ``transcribe`` 可调用注入（例如包一层 ``hub.asr.predict``）。

默认 ``NullAudioSource``（无麦克风依赖，框架可安全构建）；
要用真实麦克风时换成 ``PyAudioSource``（需自行安装 ``pyaudio``）。

用法::

    from ears import Ears, PyAudioSource, EnergyVAD

    ears = Ears(
        source=PyAudioSource(),
        vad=EnergyVAD(),
        transcribe=lambda audio: asr_pipeline.predict(...),
        on_transcript=lambda text: print("听到：", text),
    )
    ears.start()
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from typing import Callable

import numpy as np
from loguru import logger


# ====================================================================== 音频源
class BaseAudioSource(ABC):
    sample_rate: int = 16000
    channels: int = 1

    def open(self) -> None:
        return None

    @abstractmethod
    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        """读取一小段单声道 float32（-1~1）音频；无数据返回 None。"""
        raise NotImplementedError

    def close(self) -> None:
        return None


class NullAudioSource(BaseAudioSource):
    """占位音频源：永不产生数据（用于框架/测试）。"""

    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        time.sleep(0.05)
        return None


class PyAudioSource(BaseAudioSource):
    """基于 PyAudio 的麦克风源（懒加载，未安装时抛错）。

    ``device`` 支持：留空=系统默认；纯数字=设备索引；其它=按名称片段匹配。
    """

    def __init__(self, sample_rate: int = 16000, channels: int = 1, chunk_ms: int = 30,
                 device: str = ""):
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_ms = chunk_ms
        self.device = device
        self._pa = None
        self._stream = None

    def _resolve_device(self, pa) -> int | None:
        if self.device == "" or self.device is None:
            return None
        if str(self.device).isdigit():
            idx = int(self.device)
            try:
                if idx < pa.get_device_count():
                    return idx
            except Exception:
                pass
            logger.warning(f"[耳朵] 设备索引 {idx} 无效，改用系统默认录音设备。")
            return None
        needle = str(self.device).lower()
        for i in range(pa.get_device_count()):
            d = pa.get_device_info_by_index(i)
            if d.get("maxInputChannels", 0) > 0 and needle in d.get("name", "").lower():
                return i
        # 配置里的设备名可能已拔掉/改名：不要因此把「耳朵」整个关掉，退回系统默认输入。
        logger.warning(f"[耳朵] 找不到名称包含「{self.device}」的录音设备，改用系统默认录音设备。")
        return None

    def open(self) -> None:
        try:
            import pyaudio  # type: ignore
        except Exception as e:  # noqa: BLE001
            raise RuntimeError("未安装 pyaudio，无法使用麦克风。请先 `pip install pyaudio`。") from e
        self._pa = pyaudio.PyAudio()
        idx = self._resolve_device(self._pa)
        # 用设备**原生采样率**打开：很多声卡在 16000 下会返回静音。
        try:
            info = (self._pa.get_device_info_by_index(idx) if idx is not None
                    else self._pa.get_default_input_device_info())
        except Exception:  # noqa: BLE001
            info = None
        self._rate = int(info["defaultSampleRate"]) if info else self.sample_rate
        if self._rate <= 0:
            self._rate = self.sample_rate
        self._channels = self.channels
        if info:
            self._channels = max(1, min(int(info.get("maxInputChannels", 1)), self.channels))
        self._frames = max(1, int(self._rate * self.chunk_ms / 1000))
        kwargs = dict(
            format=pyaudio.paFloat32, channels=self._channels, rate=self._rate,
            input=True, frames_per_buffer=self._frames,
        )
        if idx is not None:
            kwargs["input_device_index"] = idx
        self._stream = self._pa.open(**kwargs)

    def _resample(self, audio: np.ndarray) -> np.ndarray:
        """线性插值把原生率音频重采样到目标采样率。"""
        n_out = int(len(audio) * self.sample_rate / self._rate)
        if n_out <= 1:
            return audio
        x = np.linspace(0, len(audio) - 1, n_out)
        return np.interp(x, np.arange(len(audio)), audio).astype(np.float32)

    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        if self._stream is None:
            return None
        try:
            data = self._stream.read(self._frames, exception_on_overflow=False)
        except Exception:  # noqa: BLE001
            return None
        audio = np.frombuffer(data, dtype=np.float32)
        if self._channels > 1:
            audio = audio.reshape(-1, self._channels).mean(axis=1)
        if self._rate != self.sample_rate:
            audio = self._resample(audio)
        return audio

    def close(self) -> None:
        try:
            if self._stream is not None:
                self._stream.stop_stream()
                self._stream.close()
        except Exception:
            pass
        try:
            if self._pa is not None:
                self._pa.terminate()
        except Exception:
            pass
        self._stream = None
        self._pa = None


# ====================================================================== VAD
class BaseVAD(ABC):
    @abstractmethod
    def is_speech(self, chunk: np.ndarray) -> bool:
        raise NotImplementedError


class EnergyVAD(BaseVAD):
    """简单能量阈值 VAD（零依赖，够框架用）。"""

    def __init__(self, threshold: float = 0.01):
        self.threshold = threshold

    def is_speech(self, chunk: np.ndarray) -> bool:
        if chunk is None or chunk.size == 0:
            return False
        return float(np.sqrt(np.mean(chunk ** 2))) >= self.threshold


class WebRTCVAD(BaseVAD):
    """webrtcvad 包装（懒加载，未安装时退化为能量 VAD）。"""

    def __init__(self, sample_rate: int = 16000, aggressiveness: int = 2):
        self.sample_rate = sample_rate
        self.aggressiveness = aggressiveness
        self._vad = None
        self._fallback = EnergyVAD()

    def _load(self):
        if self._vad is None:
            try:
                import webrtcvad  # type: ignore

                self._vad = webrtcvad.Vad(self.aggressiveness)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[耳朵] webrtcvad 不可用，退化为能量 VAD：{e}")
                self._vad = False
        return self._vad

    def is_speech(self, chunk: np.ndarray) -> bool:
        vad = self._load()
        if not vad:
            return self._fallback.is_speech(chunk)
        pcm = (np.clip(chunk, -1, 1) * 32767).astype(np.int16).tobytes()
        try:
            return vad.is_speech(pcm, self.sample_rate)
        except Exception:  # noqa: BLE001
            return self._fallback.is_speech(chunk)


# ====================================================================== 引擎
class Ears:
    """采集 -> VAD 切句 -> ASR 转写 -> 回调。"""

    def __init__(
        self,
        source: BaseAudioSource,
        vad: BaseVAD,
        transcribe: Callable[[np.ndarray], str],
        on_transcript: Callable[[str], None],
        silence_ms: int = 700,
        max_utterance_s: float = 15.0,
        min_speech_ms: int = 250,
    ):
        self.source = source
        self.vad = vad
        self.transcribe = transcribe
        self.on_transcript = on_transcript
        self.silence_ms = silence_ms
        self.max_utterance_s = max_utterance_s
        self.min_speech_ms = min_speech_ms

        self._stop = threading.Event()
        self._stop.set()
        self._thread: threading.Thread | None = None
        self.status = "未启动"

    @property
    def running(self) -> bool:
        return not self._stop.is_set()

    def start(self) -> None:
        if not self._stop.is_set():
            return
        self._stop.clear()
        self.source.open()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="EarsThread")
        self._thread.start()
        self.status = "监听中"
        logger.info("[耳朵] 已开始监听麦克风。")

    def stop(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        try:
            self.source.close()
        except Exception:
            pass
        self.status = "已停止"
        logger.info("[耳朵] 已停止。")

    def _loop(self) -> None:
        sr = self.source.sample_rate
        chunk_ms = 30
        frames_per_silence = max(1, int(self.silence_ms / chunk_ms))
        min_speech_chunks = max(1, int(self.min_speech_ms / chunk_ms))
        max_chunks = max(1, int(self.max_utterance_s * 1000 / chunk_ms))

        buffer: list[np.ndarray] = []
        speech_chunks = 0
        silence_chunks = 0
        in_speech = False

        while not self._stop.is_set():
            chunk = self.source.read()
            if chunk is None:
                continue
            speaking = self.vad.is_speech(chunk)

            if speaking:
                if not in_speech:
                    in_speech = True
                    buffer = []
                    speech_chunks = 0
                buffer.append(chunk)
                speech_chunks += 1
                silence_chunks = 0
                # 连续说话/噪音时也要按最长时长切句，否则 buffer 无限增长。
                if len(buffer) >= max_chunks:
                    self._finalize(buffer, speech_chunks, min_speech_chunks)
                    in_speech = False
                    buffer = []
                    speech_chunks = 0
                    silence_chunks = 0
            elif in_speech:
                buffer.append(chunk)
                silence_chunks += 1
                if silence_chunks >= frames_per_silence or len(buffer) >= max_chunks:
                    self._finalize(buffer, speech_chunks, min_speech_chunks)
                    in_speech = False
                    buffer = []
                    speech_chunks = 0
                    silence_chunks = 0

    def _finalize(self, buffer: list[np.ndarray], speech_chunks: int, min_speech_chunks: int) -> None:
        if speech_chunks < min_speech_chunks or not buffer:
            return
        try:
            audio = np.concatenate(buffer)
            text = (self.transcribe(audio) or "").strip()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[耳朵] 识别失败：{e}")
            return
        if text:
            logger.info(f"[耳朵] 听到：{text}")
            try:
                self.on_transcript(text)
            except Exception:
                pass


def build_ears(config, hub, on_transcript: Callable[[str], None]) -> "Ears":
    """按配置组装耳朵：PyAudio 麦克风 + VAD + hub.asr 转写。"""
    source = PyAudioSource(sample_rate=config.sample_rate, device=getattr(config, "device", ""))
    vad: BaseVAD = WebRTCVAD(sample_rate=config.sample_rate) if config.vad == "webrtc" else EnergyVAD()

    def transcribe(audio: np.ndarray) -> str:
        asr = getattr(hub, "asr", None)
        if asr is None:
            return ""
        import tempfile
        import time as _time

        import soundfile as sf

        from bink.data.pipeline.asr import ASRQuery

        path = f"{tempfile.gettempdir()}/bink-ears-{int(_time.time() * 1000)}.wav"
        sf.write(path, audio, config.sample_rate)
        try:
            pred = asr.predict(ASRQuery(audio_path=path, sample_rate=config.sample_rate, channels=1))
            return getattr(pred, "transcript", "") or ""
        finally:
            # 识别完即删临时 WAV，避免 .temp 越积越多。
            import os

            try:
                os.remove(path)
            except Exception:
                pass

    return Ears(
        source=source,
        vad=vad,
        transcribe=transcribe,
        on_transcript=on_transcript,
        silence_ms=config.silence_ms,
        max_utterance_s=config.max_utterance_s,
    )
