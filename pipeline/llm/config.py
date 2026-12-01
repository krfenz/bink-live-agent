from pydantic import BaseModel, Field

from common.enumerator import BaseEnum
from common.utils.enum_util import enum_to_markdown
from pipeline.base.base_sync import AbstractPipelineConfig


#######
# LLM #
#######

class LLMModelIdEnum(BaseEnum):
    DeepSeekAPI: str = "deepseek-chat"
    KimiAPI: str = "moonshot-v1-8k"
    DoubaoAPI: str = "doubao-seed-1-6-flash-250715"

    ChatGLM3_6B: str = "THUDM/chatglm3-6b"
    GLM4: str = "THUDM/GLM-4"
    Qwen_7B_Chat: str = "Qwen/Qwen-7B-Chat"
    Shisa_7b_V1: str = "augmxnt/shisa-7b-v1"
    Yi_6B_Chat: str = "01-ai/Yi-6B-Chat"
    DeepSeek_R1_Distill: str = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"


class LocalAPIConfig(BaseModel):
    """本地从模型 API 配置（OpenAI 兼容 /v1/chat/completions）。

    从模型不再是本机 Ollama 进程，而是一个独立的推理 API 服务，
    可跑在本机，也可跑在内网另一台 GPU 机器上。
    """

    enable: bool = Field(default=False, description="是否启用本地从模型 API 作为云端失败时的兜底。")
    base_url: str = Field(default="http://127.0.0.1:8000/v1",
                          description="OpenAI 兼容推理服务地址。本机：http://127.0.0.1:8000/v1；"
                                      "内网：http://192.168.x.x:8000/v1。")
    api_key: str = Field(default="dummy", description="API Key，本地推理服务通常填 dummy 即可。")
    model_name: str = Field(default="qwen2-7b-instruct", description="从模型名称。")
    timeout: float = Field(default=5.0, description="请求超时（秒）。从模型 API 挂掉时要能快速失败。")
    temperature: float = Field(default=0.1, description="固定采样温度，从模型只做结构化任务。")
    max_tokens: int = Field(default=256, description="固定最大生成 token 数。")
    retry: int = Field(default=1, description="从模型 API 调用失败后的重试次数。")


class CircuitBreakerConfig(BaseModel):
    """云端主模型熔断器配置。"""

    enable: bool = Field(default=True, description="是否启用云端熔断器。")
    failure_threshold: int = Field(default=3, description="连续失败多少次后熔断。")
    recovery_timeout: float = Field(default=30.0, description="熔断多少秒后进入半开探测。")


class FallbackConfig(BaseModel):
    """云端不可用时的降级配置。"""

    reply: str = Field(default="（网络有点问题，稍后再聊吧～）",
                       description="云端与从模型都不可用时返回的安全兜底文本。")
    local: LocalAPIConfig = Field(default_factory=LocalAPIConfig,
                                  description="本地从模型 API（兜底）。")
    circuit_breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig,
                                                  description="云端主模型熔断器。")


class LLMPipelineConfig(AbstractPipelineConfig):
    api_key: str | None = Field(default=None, description="The API key for accessing the LLM service.　\n"
                                                          "Kimi API supported: \n"
                                                          "Reference: https://platform.moonshot.cn/docs/guide/start-using-kimi-api \n"
                                                          "Deepseek API supported: \n"
                                                          "Reference: https://api-docs.deepseek.com/zh-cn/")
    openai_format: bool = Field(default=False, description="Whether the output format is compatible with OpenAI. \n"
                                                           f"Note: When you use `{LLMModelIdEnum.DeepSeekAPI}` or {LLMModelIdEnum.KimiAPI}, please set it `true`.")
    model_id: LLMModelIdEnum = Field(default=LLMModelIdEnum.GLM4,
                                     description=f"The ID of the model used for LLM. \n{enum_to_markdown(LLMModelIdEnum)}")
    predict_url: str = Field(default="http://127.0.0.1:11000/llm/predict",
                             description="The URL for LLM prediction requests.")
    stream_predict_url: str = Field(default="http://127.0.0.1:11000/llm/stream-predict",
                                    description="The URL for streaming LLM prediction requests.")
    fallback: FallbackConfig = Field(default_factory=FallbackConfig,
                                     description="云端主模型失败时的降级设置（本地从模型 API + 兜底文本）。")
