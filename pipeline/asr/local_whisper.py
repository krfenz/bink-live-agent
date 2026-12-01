"""本地 faster-whisper：离线语音识别，不需要任何服务 / Key。

对应 config 里 ``asr.model_id: LocalWhisper``。首次使用会从 HuggingFace 下模型
（用 ``local_whisper_config.download_root`` 指定下载目录，避免塞 C 盘）。
"""

from __future__ import annotations

import os
import os.path
from typing import Generator

# 国内直连 HuggingFace 常超时，默认走镜像（已缓存则不再下载）。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from typeguard import typechecked
from bink.data.pipeline.asr import ASRQuery, ASRPrediction, ASRStreamQuery

#: 同一进程内复用已加载的模型
_MODEL_CACHE: dict = {}


class LocalWhisperPipeline:
    def __init__(self, model: str = "small", device: str = "auto",
                 compute_type: str = "auto", language: str | None = "zh",
                 download_root: str = "", cpu_threads: int = 0, beam_size: int = 5):
        self._model_name = model
        self._device = device
        self._compute_type = compute_type
        self._language = language
        self._download_root = download_root or None
        self._cpu_threads = int(cpu_threads or 0)
        self._beam_size = max(1, int(beam_size or 1))
        self._model = None

    def _ensure(self):
        if self._model is not None:
            return self._model
        # 让 ctranslate2 能找到 pip 装的 CUDA 12 / cuDNN 9 DLL（找不到则回退 CPU）。
        try:
            from common.ct2_runtime import setup_cuda_dlls

            setup_cuda_dlls()
        except Exception:  # noqa: BLE001
            pass
        from faster_whisper import WhisperModel

        key = (self._model_name, self._device, self._compute_type,
               self._download_root, self._cpu_threads)
        model = _MODEL_CACHE.get(key)
        if model is None:
            # 线程数：显式指定则用，否则交给 OMP_NUM_THREADS（由 limit_math_threads 设定）。
            extra = {"cpu_threads": self._cpu_threads} if self._cpu_threads > 0 else {}
            try:
                model = WhisperModel(
                    self._model_name, device=self._device,
                    compute_type=self._compute_type, download_root=self._download_root, **extra,
                )
            except Exception:  # noqa: BLE001
                # GPU 库缺失 / compute_type 不支持 -> 退回 CPU int8。
                model = WhisperModel(
                    self._model_name, device="cpu",
                    compute_type="int8", download_root=self._download_root, **extra,
                )
            _MODEL_CACHE[key] = model
        self._model = model
        return model

    @typechecked
    def predict(self, query: ASRQuery) -> ASRPrediction:
        assert os.path.exists(query.audio_path), f"{query.audio_path} does not exist!"
        model = self._ensure()
        segments, _info = model.transcribe(
            query.audio_path, language=self._language, beam_size=self._beam_size,
            vad_filter=True, condition_on_previous_text=False,
            no_speech_threshold=0.6, log_prob_threshold=-1.0,
        )
        text = "".join(seg.text for seg in segments).strip()
        return ASRPrediction(transcript=text)

    def stream_predict(self, query: ASRStreamQuery, chunk_size: int | None = None
                       ) -> Generator[ASRPrediction, None, None]:
        from common.io.api import save_audio
        from common.io.file_type import AudioFileType

        path = save_audio(query.audio_data, AudioFileType.WAV, prefix="asr")
        yield self.predict(ASRQuery(
            audio_path=str(path), media_type=query.media_type,
            sample_rate=query.sample_rate, channels=query.channels,
        ))
