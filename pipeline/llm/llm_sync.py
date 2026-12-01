"""LLM 同步管线：上层业务唯一入口。

对上层保持原契约不变：``predict(query) -> LLMPrediction``。
内部只改了【LLM 适配层】：

* 云端主模型：DeepSeek / Kimi / 豆包（外网 HTTP，OpenAI 兼容）
* 本地从模型：独立推理 API 服务（本机或内网，OpenAI 兼容），仅作兜底

路由、熔断、降级都在 :class:`~pipeline.llm.adapters.dispatcher.LLMDispatcher`
里完成，hub / bot / main 等上层代码无需改动。
"""

from typing import Generator

from requests import Response
from typeguard import typechecked
from bink.data.pipeline.llm import LLMQuery, LLMPrediction, RoleEnum, Conversation

from pipeline.base.base_sync import CommonModelPipeline
from pipeline.llm.adapters import (
    AsyncRunner,
    CircuitBreaker,
    CloudLLM,
    LLMDispatcher,
    LocalAPILLM,
)
from pipeline.llm.config import LLMPipelineConfig

# 云端各模型的历史默认温度，保持与改造前一致。
_CLOUD_TEMPERATURE = {
    "moonshot-v1-8k": 0.3,
}


def _role_to_str(role) -> str:
    return role.value if hasattr(role, "value") else str(role)


def _to_openai_format(query: LLMQuery):
    messages = []
    for chat in query.history:
        messages.append({
            "role": _role_to_str(chat.role),
            "content": chat.content,
        })
    messages.append({
        "role": "user",
        "content": query.text,
    })
    return messages


class LLMSyncPipeline(CommonModelPipeline):

    def __init__(self, config: LLMPipelineConfig):
        super().__init__(config)
        # Kimi API supported
        # Reference: https://platform.moonshot.cn/docs/guide/start-using-kimi-api
        # Deepseek API supported
        # Reference: https://api-docs.deepseek.com/zh-cn/
        self._is_openai_format = config.openai_format
        self._dispatcher: LLMDispatcher | None = None
        self._runner: AsyncRunner | None = None
        # 同步等待异步适配层的安全上限，避免云端/从模型卡住时永久阻塞。
        self._run_timeout = 180.0

        if self._is_openai_format:
            assert config.predict_url and config.stream_predict_url, "Please provide `predict_url` or `stream_predict_url`"
            base_url = config.predict_url if config.predict_url else config.stream_predict_url

            # 主模型：外网 API
            cloud = CloudLLM(
                api_key=config.api_key,
                base_url=base_url,
                model_name=self.model_id,
                temperature=_CLOUD_TEMPERATURE.get(self.model_id),
            )

            # 从模型：API 服务（本机 / 内网），仅作兜底
            fallback_cfg = config.fallback
            local_cfg = fallback_cfg.local
            local = None
            if local_cfg.enable:
                local = LocalAPILLM(
                    base_url=local_cfg.base_url,
                    api_key=local_cfg.api_key,
                    model_name=local_cfg.model_name,
                    timeout=local_cfg.timeout,
                    temperature=local_cfg.temperature,
                    max_tokens=local_cfg.max_tokens,
                )

            # 熔断器：只保护云端主模型
            breaker_cfg = fallback_cfg.circuit_breaker
            breaker = None
            if breaker_cfg.enable:
                breaker = CircuitBreaker(
                    failure_threshold=breaker_cfg.failure_threshold,
                    recovery_timeout=breaker_cfg.recovery_timeout,
                )

            self._dispatcher = LLMDispatcher(
                cloud_llm=cloud,
                local_llm=local,
                circuit_breaker=breaker,
                fallback_reply=fallback_cfg.reply,
                local_retry=local_cfg.retry,
            )
            self._runner = AsyncRunner.instance()
            # 云端 60s + 从模型 timeout*(retry+1) + 余量。
            self._run_timeout = 60.0 + (local_cfg.timeout * (local_cfg.retry + 1) if local else 0.0) + 15.0
        # else: 兼容旧的 HTTP 推理服务方式，predict() 走父类实现。

    @typechecked
    def predict(self, query: LLMQuery) -> LLMPrediction | None:
        assert isinstance(query, LLMQuery)
        if self._dispatcher is None:
            return super().predict(query)

        messages = _to_openai_format(query)
        response = self._runner.run(self._dispatcher.chat_completion(messages),
                                    timeout=self._run_timeout)
        query.history.append(Conversation(role=RoleEnum.user, content=query.text))
        query.history.append(Conversation(role=RoleEnum.assistant, content=response))
        return LLMPrediction(response=response, history=query.history)

    @typechecked
    def stream_predict(self, query: LLMQuery, chunk_size: int | None = None):
        assert isinstance(query, LLMQuery)
        if self._dispatcher is None or self._runner is None:
            # 非 OpenAI 兼容（旧 HTTP 推理服务方式）走父类 HTTP 流式。
            yield from super().stream_predict(query, chunk_size)
            return

        messages = _to_openai_format(query)
        base_history = list(query.history)
        base_history.append(Conversation(role=RoleEnum.user, content=query.text))

        full = ""
        for delta in self._runner.iter(self._dispatcher.chat_completion_stream(messages)):
            full += delta
            yield LLMPrediction(
                response=full,
                history=base_history + [Conversation(role=RoleEnum.assistant, content=full)],
            )

    def supports_stream(self) -> bool:
        """是否支持真正的流式输出。"""
        return self._dispatcher is not None

    def parse_prediction(self, response: Response) -> LLMPrediction:
        json_val = response.content
        return LLMPrediction.model_validate_json(json_val)

    def close(self) -> None:
        """释放调度器底层连接（可选）。"""
        if self._dispatcher is not None and self._runner is not None:
            try:
                self._runner.run(self._dispatcher.aclose())
            except Exception:
                pass
