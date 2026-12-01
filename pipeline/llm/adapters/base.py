"""LLM 适配层抽象基类。

所有 LLM（云端主模型 / 本地从模型）都实现同一契约，调度器只依赖
``BaseLLM``，不关心底层是本机进程还是内网 API。

契约::

    async def chat_completion(messages, temperature, max_tokens, stop) -> str

注意：输入输出刻意与 ``bink-data`` 解耦，只用纯 OpenAI messages / str，
这样更换从模型（vLLM / llama.cpp / Ollama）不需要改动内核代码。
"""

from abc import ABC, abstractmethod
from typing import Any, Sequence


class BaseLLM(ABC):
    """LLM 适配器抽象基类。"""

    #: 便于日志与调试的适配器名称，子类可覆盖。
    name: str = "base"

    @abstractmethod
    async def chat_completion(
        self,
        messages: Sequence[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: str | list[str] | None = None,
    ) -> str:
        """执行一次非流式对话补全。

        Args:
            messages: OpenAI 格式的消息列表，如
                ``[{"role": "system", "content": "..."}, ...]``。
            temperature: 采样温度；为 ``None`` 时使用适配器默认值。
            max_tokens: 最大生成 token 数；为 ``None`` 时使用适配器默认值。
            stop: 停止词。

        Returns:
            模型回复的纯文本（已去除首尾空白）。

        Raises:
            Exception: 任何网络 / 服务异常都直接抛出，交由调度器捕获与降级。
        """
        raise NotImplementedError

    async def chat_completion_stream(
        self,
        messages: Sequence[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: str | list[str] | None = None,
    ):
        """流式对话补全，逐段 ``yield`` 增量文本（非累计）。

        默认不支持；支持流式的适配器请覆盖本方法。
        未覆盖时调度器会捕获 ``NotImplementedError`` 并退化为整段输出。
        """
        raise NotImplementedError(f"{type(self).__name__} 不支持流式输出")
        yield ""  # pragma: no cover - 使其成为异步生成器

    async def aclose(self) -> None:
        """释放底层 HTTP 连接。默认无操作。"""
        return None
