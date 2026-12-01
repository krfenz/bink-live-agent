"""
bink LLM 适配层（主-从非对称双模型）。

对外只暴露 BaseLLM 抽象契约，上层调度器/业务内核不关心从模型
是本机 GPU 进程还是内网 API 服务。

    BaseLLM
      ├─ CloudLLM      → HTTP → 外网 DeepSeek / Kimi / 豆包（主模型）
      └─ LocalAPILLM   → HTTP → 本地/内网 OpenAI 兼容 API（从模型，兜底）

调度：
    LLMDispatcher 负责路由、云端熔断、从模型兜底。
"""

from common.concurrent.async_runner import AsyncRunner
from pipeline.llm.adapters.base import BaseLLM
from pipeline.llm.adapters.circuit_breaker import CircuitBreaker, CircuitState
from pipeline.llm.adapters.cloud_llm import CloudLLM
from pipeline.llm.adapters.dispatcher import LLMDispatcher
from pipeline.llm.adapters.local_api_llm import LocalAPILLM

__all__ = [
    "BaseLLM",
    "CloudLLM",
    "LocalAPILLM",
    "CircuitBreaker",
    "CircuitState",
    "LLMDispatcher",
    "AsyncRunner",
]
