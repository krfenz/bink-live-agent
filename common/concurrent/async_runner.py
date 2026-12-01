"""常驻后台事件循环，把协程桥接给同步代码。

bink 上层（bot / main / hub / GUI）是同步线程模型，而适配层用
``AsyncOpenAI`` 异步实现。这里用一个常驻后台事件循环线程统一驱动，
避免每次调用都 ``asyncio.run`` 创建/销毁事件循环。

用法::

    from common.concurrent.async_runner import AsyncRunner

    result = AsyncRunner.instance().run(some_coro(), timeout=30)   # 同步等待
    AsyncRunner.instance().submit(long_running_coro())             # 后台跑，不等
"""

from __future__ import annotations

import asyncio
import queue
import threading
from typing import Any, AsyncIterator, Coroutine, Iterator


class AsyncRunner:
    """常驻后台事件循环，供同步代码提交协程。"""

    _instance: "AsyncRunner | None" = None
    _instance_lock = threading.Lock()

    def __init__(self):
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_forever, daemon=True, name="bink-async-runner"
        )
        self._thread.start()

    def _run_forever(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        return self._loop

    def run(self, coro: Coroutine[Any, Any, Any], timeout: float | None = None) -> Any:
        """同步执行协程并返回结果（阻塞当前线程）。

        :param timeout: 超时秒数；超时会取消该协程并抛 ``TimeoutError``。
        """
        if self._loop.is_closed():
            raise RuntimeError("AsyncRunner 的事件循环已关闭。")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            future.cancel()
            raise

    def submit(self, coro: Coroutine[Any, Any, Any]):
        """把协程丢到后台事件循环执行，不等待结果，返回 concurrent Future。"""
        if self._loop.is_closed():
            raise RuntimeError("AsyncRunner 的事件循环已关闭。")
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def iter(self, async_iterable: AsyncIterator[Any]) -> Iterator[Any]:
        """把异步可迭代对象桥接成同步迭代器（边生成边消费，适合流式）。

        后台协程把每个元素放进线程安全队列，同步侧逐个 ``yield``；
        异步侧抛出的异常会在这里重新抛出。
        """
        q: queue.Queue = queue.Queue()
        sentinel = object()

        async def consume():
            try:
                async for item in async_iterable:
                    q.put(("data", item))
            except BaseException as e:  # noqa: BLE001
                q.put(("error", e))
            finally:
                q.put(("end", sentinel))

        self.submit(consume())
        while True:
            kind, value = q.get()
            if kind == "end":
                return
            if kind == "error":
                raise value
            yield value

    @classmethod
    def instance(cls) -> "AsyncRunner":
        with cls._instance_lock:
            if cls._instance is None or cls._instance._loop.is_closed():
                cls._instance = cls()
            return cls._instance

    def shutdown(self) -> None:
        """停止后台事件循环（进程退出时可选调用）。"""
        if not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._loop.stop)
