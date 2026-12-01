"""LLM 调度中枢：主-从非对称双模型路由。

职责（对应原方案里的 LLMDispatcher）：

* 正常任务 -> 云端主模型（心智思考）
* 云端异常或熔断 -> 本地从模型 API 兜底
* 从模型 API 也异常 -> 返回项目预设的安全兜底文本，保证下游不崩溃

上层只调用 :meth:`chat_completion`，完全不知道从模型跑在本机还是内网。
从模型的网络故障会被捕获并重试，绝不把异常抛给业务内核。
"""

from typing import Any, Sequence

from loguru import logger

from pipeline.llm.adapters.base import BaseLLM
from pipeline.llm.adapters.circuit_breaker import CircuitBreaker

DEFAULT_FALLBACK_REPLY = "（网络有点问题，稍后再聊吧～）"


class LLMDispatcher:
    """主-从双模型调度器。"""

    def __init__(
        self,
        cloud_llm: BaseLLM | None,
        local_llm: BaseLLM | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        fallback_reply: str = DEFAULT_FALLBACK_REPLY,
        local_retry: int = 1,
    ):
        self.cloud = cloud_llm
        self.local = local_llm
        self.breaker = circuit_breaker
        self.fallback_reply = fallback_reply or DEFAULT_FALLBACK_REPLY
        self.local_retry = max(0, int(local_retry))

    async def chat_completion(
        self,
        messages: Sequence[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: str | list[str] | None = None,
    ) -> str:
        """执行一次对话补全，永不向上层抛异常。"""
        if self.cloud is not None and (self.breaker is None or self.breaker.allow_request()):
            try:
                text = await self.cloud.chat_completion(
                    messages, temperature=temperature, max_tokens=max_tokens, stop=stop
                )
                if self.breaker is not None:
                    self.breaker.record_success()
                return text
            except Exception as e:  # noqa: BLE001 - 云端任何异常都要降级
                if self.breaker is not None:
                    self.breaker.record_failure()
                logger.warning(f"云端主模型调用失败，转本地从模型兜底：{type(e).__name__}: {e}")

        return await self._local_fallback(messages, temperature, max_tokens, stop)

    async def chat_completion_stream(
        self,
        messages: Sequence[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: str | list[str] | None = None,
    ):
        """流式对话补全：优先云端，失败则从模型兜底，永不向上层抛异常。

        与 :meth:`chat_completion` 的区别：
        * 云端适配器未实现流式时，自动退化为整段输出；
        * 云端「首块之前」失败 -> 转本地从模型；
        * 云端「已吐出部分内容后」失败 -> 直接结束（不重复输出）。
        """
        cloud_allowed = self.cloud is not None and (
            self.breaker is None or self.breaker.allow_request()
        )
        if cloud_allowed:
            got_any = False
            try:
                async for delta in self.cloud.chat_completion_stream(
                    messages, temperature=temperature, max_tokens=max_tokens, stop=stop
                ):
                    got_any = True
                    yield delta
                if self.breaker is not None:
                    self.breaker.record_success()
                return
            except NotImplementedError:
                try:
                    text = await self.cloud.chat_completion(
                        messages, temperature=temperature, max_tokens=max_tokens, stop=stop
                    )
                    if self.breaker is not None:
                        self.breaker.record_success()
                    if text:
                        yield text
                    return
                except Exception as e:  # noqa: BLE001
                    if self.breaker is not None:
                        self.breaker.record_failure()
                    logger.warning(f"云端主模型调用失败，转本地从模型兜底：{type(e).__name__}: {e}")
            except Exception as e:  # noqa: BLE001
                if self.breaker is not None:
                    self.breaker.record_failure()
                if got_any:
                    logger.warning(f"云端流式中断（已输出部分内容），直接结束：{type(e).__name__}: {e}")
                    return
                logger.warning(f"云端主模型流式失败，转本地从模型兜底：{type(e).__name__}: {e}")

        async for delta in self._local_fallback_stream(messages, temperature, max_tokens, stop):
            yield delta

    async def _local_fallback_stream(
        self,
        messages: Sequence[dict[str, Any]],
        temperature: float | None,
        max_tokens: int | None,
        stop: str | list[str] | None,
    ):
        if self.local is None:
            logger.error("未配置本地从模型 API，返回预设兜底文本。")
            yield self.fallback_reply
            return

        last_error: Exception | None = None
        for attempt in range(self.local_retry + 1):
            got_any = False
            try:
                async for delta in self.local.chat_completion_stream(
                    messages, temperature=temperature, max_tokens=max_tokens, stop=stop
                ):
                    got_any = True
                    yield delta
                return
            except NotImplementedError:
                try:
                    text = await self.local.chat_completion(
                        messages, temperature=temperature, max_tokens=max_tokens, stop=stop
                    )
                    if text:
                        yield text
                    return
                except Exception as e:  # noqa: BLE001
                    last_error = e
            except Exception as e:  # noqa: BLE001
                last_error = e
                if got_any:
                    # 本地流式已吐出部分内容：不能再重试，否则会重复输出。
                    logger.warning(
                        f"本地从模型流式中断（已输出部分内容），直接结束："
                        f"{type(e).__name__}: {e}"
                    )
                    return
            logger.warning(
                f"本地从模型 API 流式失败（第 {attempt + 1}/{self.local_retry + 1} 次）："
                f"{type(last_error).__name__}: {last_error}"
            )

        logger.error(f"本地从模型 API 不可用，返回预设兜底文本。最后错误：{last_error}")
        yield self.fallback_reply

    async def _local_fallback(
        self,
        messages: Sequence[dict[str, Any]],
        temperature: float | None,
        max_tokens: int | None,
        stop: str | list[str] | None,
    ) -> str:
        if self.local is None:
            logger.error("未配置本地从模型 API，返回预设兜底文本。")
            return self.fallback_reply

        last_error: Exception | None = None
        for attempt in range(self.local_retry + 1):
            try:
                return await self.local.chat_completion(
                    messages, temperature=temperature, max_tokens=max_tokens, stop=stop
                )
            except Exception as e:  # noqa: BLE001 - 从模型网络故障同样降级
                last_error = e
                logger.warning(
                    f"本地从模型 API 调用失败（第 {attempt + 1}/{self.local_retry + 1} 次）："
                    f"{type(e).__name__}: {e}"
                )

        logger.error(f"本地从模型 API 不可用，返回预设兜底文本。最后错误：{last_error}")
        return self.fallback_reply

    async def aclose(self) -> None:
        for llm in (self.cloud, self.local):
            if llm is None:
                continue
            try:
                await llm.aclose()
            except Exception as e:  # noqa: BLE001
                logger.debug(f"关闭 LLM 适配器失败：{e}")
