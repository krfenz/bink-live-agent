"""
bink.hub —— 统一管线接口

把 bink 的各类 AI 管线（LLM / ASR / TTS / OCR / ImgCap / VidCap / VLA / 向量库）
按同一套接口封装起来，通过一份 YAML 配置统一构建。

用法：
    from hub import load_config, PipelineHub
    hub = PipelineHub(load_config("config.yaml"))
    hub.llm.predict(...)   # 所有管线都有 predict / stream_predict
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from pipeline.base.config import PipelineConfig
from pipeline.llm.llm_sync import LLMSyncPipeline
from pipeline.asr.asr_sync import ASRSyncPipeline
from pipeline.tts.tts_sync import TTSSyncPipeline
from pipeline.ocr.ocr_sync import OCRSyncPipeline
from pipeline.imgcap.imgcap_sync import ImgCapSyncPipeline
from pipeline.vidcap.vidcap_sync import VidCapSyncPipeline
from pipeline.vla.showui.showui_sync import ShowUISyncPipeline


class BinkConfig(BaseModel):
    """bink 的总配置，目前只包含管线部分。"""

    pipeline: PipelineConfig = Field(default_factory=PipelineConfig,
                                     description="所有 AI 管线的配置。")


def load_config(path: str | Path = "config.yaml") -> BinkConfig:
    """从 YAML 文件读取配置。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"配置文件不存在：{path.resolve()}\n"
            f"请复制 config.example.yaml 为 config.yaml 后再运行。"
        )
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return BinkConfig.model_validate(raw)


class PipelineHub:
    """按配置构建所有启用的管线，统一暴露为属性；未启用的为 None。"""

    def __init__(self, config: BinkConfig):
        self.config = config
        p = config.pipeline

        self.llm: LLMSyncPipeline | None = LLMSyncPipeline(p.llm) if p.llm.enable else None
        self.asr: ASRSyncPipeline | None = ASRSyncPipeline(p.asr) if p.asr.enable else None
        self.tts: TTSSyncPipeline | None = TTSSyncPipeline(p.tts) if p.tts.enable else None
        self.ocr: OCRSyncPipeline | None = OCRSyncPipeline(p.ocr) if p.ocr.enable else None
        self.img_cap: ImgCapSyncPipeline | None = ImgCapSyncPipeline(p.img_cap) if p.img_cap.enable else None
        self.vid_cap: VidCapSyncPipeline | None = VidCapSyncPipeline(p.vid_cap) if p.vid_cap.enable else None
        self.showui: ShowUISyncPipeline | None = (
            ShowUISyncPipeline(p.vla.showui) if (p.vla.enable and p.vla.showui.enable) else None
        )

    def available(self) -> list[str]:
        """返回当前已启用的管线名列表。"""
        names = ["llm", "asr", "tts", "ocr", "img_cap", "vid_cap", "showui"]
        return [name for name in names if getattr(self, name) is not None]

    def chat(self, text: str, history: list | None = None):
        """用 LLM 管线对话。返回 LLMPrediction（含 response 和更新后的 history）。"""
        from bink.data.pipeline.llm import LLMQuery

        assert self.llm is not None, "LLM 管线未启用，请在 config.yaml 中设置 pipeline.llm.enable=true"
        return self.llm.predict(LLMQuery(text=text, history=history or []))

    def chat_stream(self, text: str, history: list | None = None):
        """流式对话。逐段返回 LLMPrediction（response 为累计文本）。"""
        from bink.data.pipeline.llm import LLMQuery

        assert self.llm is not None, "LLM 管线未启用，请在 config.yaml 中设置 pipeline.llm.enable=true"
        return self.llm.stream_predict(LLMQuery(text=text, history=history or []))

    def say(self, text: str, refer_wav_path: str, prompt_text: str, prompt_language: str = "zh",
            text_language: str = "auto", audio_type: str = "wav"):
        """用 TTS 管线合成语音。返回 TTSPrediction（wave_data 为音频字节）。"""
        from bink.data.pipeline.tts import TTSQuery

        assert self.tts is not None, "TTS 管线未启用，请在 config.yaml 中设置 pipeline.tts.enable=true"
        query = TTSQuery(
            text=text,
            text_language=text_language,
            refer_wav_path=refer_wav_path,
            prompt_text=prompt_text,
            prompt_language=prompt_language,
            audio_type=audio_type,
        )
        return self.tts.predict(query=query)

    def __repr__(self) -> str:
        return f"PipelineHub(available={self.available()})"
