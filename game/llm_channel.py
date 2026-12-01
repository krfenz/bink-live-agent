"""独立的 LLM 通道（OpenAI 兼容）。

决策与吐槽各自一条通道，**互不影响**：各自模型、各自 max_tokens、各自冷却。
本地可用 Ollama（``http://127.0.0.1:11434/v1``），云端可用 DeepSeek 等。

同步接口 ``complete(system, user)`` 通过 :class:`AsyncRunner` 桥接异步客户端。
"""

from __future__ import annotations

from typing import Any

from loguru import logger

from common.concurrent.async_runner import AsyncRunner


class LLMChannel:
    def __init__(self, base_url: str, api_key: str = "dummy", model: str = "",
                 max_tokens: int = 256, temperature: float = 0.2, timeout: float = 60.0):
        self.base_url = base_url
        self.api_key = api_key or "dummy"
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self._client = None

    @property
    def available(self) -> bool:
        return bool(self.base_url and self.model)

    def _ensure_client(self):
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
            )
        return self._client

    def complete(self, system: str, user: str) -> str:
        if not self.available:
            return ""
        try:
            return AsyncRunner.instance().run(self._acomplete(system, user),
                                              timeout=self.timeout + 10)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[LLM通道] 调用失败：{type(e).__name__}: {e}")
            return ""

    async def _acomplete(self, system: str, user: str) -> str:
        client = self._ensure_client()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        resp = await client.chat.completions.create(**kwargs)
        return (resp.choices[0].message.content or "").strip()

    def close(self) -> None:
        if self._client is not None:
            try:
                AsyncRunner.instance().run(self._client.close(), timeout=5)
            except Exception:
                pass
            self._client = None


class NullChannel(LLMChannel):
    """占位通道：永远返回空串（未配置时使用）。"""

    def __init__(self):
        super().__init__(base_url="", model="")

    def complete(self, system: str, user: str) -> str:
        return ""
