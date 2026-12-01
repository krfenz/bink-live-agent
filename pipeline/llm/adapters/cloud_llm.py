"""云端主模型适配器（外网 HTTP，OpenAI 兼容）。

对应 DeepSeek / Kimi / 豆包等，负责“心智思考”。
异常不做任何吞并，直接抛给 :class:`~pipeline.llm.adapters.dispatcher.LLMDispatcher`
由熔断器记录并触发从模型兜底。
"""

from typing import Any, Sequence

from loguru import logger

from pipeline.llm.adapters.base import BaseLLM


class CloudLLM(BaseLLM):
    """云端主模型适配器。"""

    name = "cloud"

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model_name: str,
        timeout: float = 60.0,
        temperature: float | None = None,
    ):
        # 延迟导入 openai（约 0.8s）：只有真正构建云端模型时才需要，
        # 避免总控启动时白等。见 control.py 启动性能优化。
        from openai import AsyncOpenAI

        self.model_name = model_name
        self.default_temperature = temperature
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
        }
        temp = temperature if temperature is not None else self.default_temperature
        if temp is not None:
            kwargs["temperature"] = temp
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if stop is not None:
            kwargs["stop"] = stop

        logger.debug(f"CloudLLM 请求：model={self.model_name}")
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
        }
        temp = temperature if temperature is not None else self.default_temperature
        if temp is not None:
            kwargs["temperature"] = temp
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if stop is not None:
            kwargs["stop"] = stop

        logger.debug(f"CloudLLM 流式请求：model={self.model_name}")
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
