"""本地从模型适配器（API 化，OpenAI 兼容）。

从模型只做压缩 / 格式化 / 情绪映射 / 降级兜底，因此推理参数
（temperature / max_tokens）在这里固化，保证输出稳定、可预测。

``base_url`` 可指向本机或内网另一台机器：

* 本机：``http://127.0.0.1:8000/v1``
* 内网：``http://192.168.x.x:8000/v1``

后端推理服务可以是 Ollama / llama.cpp / vLLM，只要对外暴露标准的
``/v1/chat/completions`` 接口即可。业务 Prompt、任务逻辑全部保留在
内核调度器侧，推理 API 只负责 token 生成。
"""

from typing import Any, Sequence

from loguru import logger

from pipeline.llm.adapters.base import BaseLLM


class LocalAPILLM(BaseLLM):
    """本地/内网从模型 API 适配器。"""

    name = "local"

    def __init__(
        self,
        base_url: str,
        api_key: str = "dummy",
        model_name: str = "qwen2-7b-instruct",
        timeout: float = 5.0,
        temperature: float = 0.1,
        max_tokens: int = 256,
    ):
        # 延迟导入 openai（约 0.8s）：只有真正构建从模型时才需要，避免启动白等。
        from openai import AsyncOpenAI

        self.base_url = base_url
        self.model_name = model_name
        # 业务参数固化：从模型只做结构化任务，不允许上层随意改动。
        self.fixed_temperature = temperature
        self.fixed_max_tokens = max_tokens
        self.client = AsyncOpenAI(
            api_key=api_key or "dummy",
            base_url=base_url,
            timeout=timeout,
        )

    async def chat_completion(
        self,
        messages: Sequence[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: str | list[str] | None = None,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": list(messages),
            "stream": False,
            "temperature": self.fixed_temperature,
            "max_tokens": self.fixed_max_tokens,
        }
        if stop is not None:
            kwargs["stop"] = stop

        logger.debug(f"LocalAPILLM 请求：base_url={self.base_url} model={self.model_name}")
        response = await self.client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content
        return (content or "").strip()

    async def chat_completion_stream(
        self,
        messages: Sequence[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: str | list[str] | None = None,
    ):
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": list(messages),
            "stream": True,
            "temperature": self.fixed_temperature,
            "max_tokens": self.fixed_max_tokens,
        }
        if stop is not None:
            kwargs["stop"] = stop

        logger.debug(f"LocalAPILLM 流式请求：base_url={self.base_url} model={self.model_name}")
        stream = await self.client.chat.completions.create(**kwargs)
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            text = getattr(delta, "content", None)
            if text:
                yield text

    async def aclose(self) -> None:
        await self.client.close()
