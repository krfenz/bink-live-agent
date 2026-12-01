import io
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.io import wavfile as wavfile
from typeguard import typechecked

from common.io.file_type import AudioFileType


@typechecked
def get_audio_info(file: Path | str | bytes | BytesIO, type: str | None = None) -> (int, int, float):
    """读音频信息 (sample_rate, num_channels, duration)。

    用 **soundfile** 解码（wav/ogg/mp3/flac 都支持，**不需要 ffmpeg**）；
    soundfile 解不了的（flv/raw）退回 PyAV（自带 ffmpeg 库，同样不需要外部 ffmpeg）。
    """
    if isinstance(file, bytes):
        file = BytesIO(file)
    try:
        info = sf.info(file)
        return info.samplerate, info.channels, float(info.duration)
    except Exception:
        pass
    # 退回 PyAV（av 包内置 ffmpeg 库）
    import av

    if hasattr(file, "read"):
        data = file.read()
    elif isinstance(file, (str, Path)):
        data = Path(file).read_bytes()
    else:
        raise NotImplementedError()
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.audio[0]
        sr = stream.rate or 0
        ch = stream.channels or 0
        duration = float(stream.duration * stream.time_base) if stream.duration else 0.0
        if not duration and container.duration:
            duration = container.duration / av.time_base
    return int(sr), int(ch), float(duration)


@typechecked
def get_audio_real_format(audio: bytes | str | Path) -> str:
    """
    Get real format of the audio.
    :param audio: Bytes data of the audio or the path of the audio file.
    :return: Real format of the audio.
    """
    if isinstance(audio, bytes):
        audio_bytes = audio
    elif isinstance(audio, str) or isinstance(audio, Path):
        with open(audio, "rb") as f:
            audio_bytes = f.read()
    else:
        raise TypeError("audio must be bytes or str type.")

    if audio_bytes.startswith(b'RIFF') and audio_bytes.find(b'WAVE') != -1:
        return AudioFileType.WAV
    elif audio_bytes.startswith(b'OggS'):
        return AudioFileType.OGG
    elif audio_bytes.startswith(b'FLV'):
        return AudioFileType.FLV
    elif audio_bytes.startswith(b'\xFF\xFB') or audio_bytes.startswith(b'\xFF\xF3'):
        return AudioFileType.MP3
    elif len(audio_bytes) > 0:
        return AudioFileType.RAW
    else:
        raise NotImplementedError("Unknown audio format.")


@typechecked
def from_ndarray_to_bytes(speech_chunk, sample_rate):
    """
    Convert numpy.ndarray data to bytes.
    :param speech_chunk: numpy.array.
    :param sample_rate: Sample rate of the speech chunk.
    :return:
    """
    wave_file = io.BytesIO()
    wavfile.write(filename=wave_file, rate=sample_rate, data=speech_chunk)
    return wave_file.getvalue()


@typechecked
def from_bytes_to_np_ndarray(bytes_data: bytes, dtype: str = "float32") -> (np.ndarray, int):
    """
    Convert byte data to numpy.ndarray format.
    :param bytes_data: Audio bytes of data.
    :param dtype: Default is float32.
    :return: The converted np.ndarray format data, sample rate.
    """
    wave_bytes_buf = io.BytesIO(bytes_data)
    data, samplerate = sf.read(wave_bytes_buf, dtype=dtype)
    return data, samplerate
