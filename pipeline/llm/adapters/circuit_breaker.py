"""云端主模型熔断器。

只保护云端主模型（外网 API）；从模型 API 是兜底路径，不经过熔断，
避免“云端熔断 -> 从模型也被熔断”导致彻底不可用。

状态机::

    CLOSED --(连续失败达阈值)--> OPEN
    OPEN   --(冷却时间到)------> HALF_OPEN
    HALF_OPEN --(成功)---------> CLOSED
    HALF_OPEN --(失败)---------> OPEN

线程安全：调度器在后台事件循环线程里调用，但状态可能被多线程读取，
因此所有状态变更都在锁内完成。
"""

import threading
import time
from enum import Enum


class CircuitState(str, Enum):
    """熔断器状态。"""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """简单的失败计数熔断器。"""

    def __init__(self, failure_threshold: int = 3, recovery_timeout: float = 30.0,
                 probe_timeout: float = 30.0):
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_timeout = max(0.0, float(recovery_timeout))
        # 半开探测的最长等待：探测请求若一直不回报结果，超时后允许再放一个。
        self.probe_timeout = max(1.0, float(probe_timeout))
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at = 0.0
        self._half_open_probe = False
        self._half_open_at = 0.0
        self._lock = threading.Lock()

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._refresh()
            return self._state

    def _refresh(self) -> None:
        """OPEN 冷却结束后进入 HALF_OPEN（需在锁内调用）。"""
        now = time.monotonic()
        if (
            self._state == CircuitState.OPEN
            and (now - self._opened_at) >= self.recovery_timeout
        ):
            self._state = CircuitState.HALF_OPEN
            self._half_open_probe = False
        elif (
            self._state == CircuitState.HALF_OPEN
            and self._half_open_probe
            and (now - self._half_open_at) >= self.probe_timeout
        ):
            # 探测请求一直没回报结果：过期，允许重放一个探测，避免永久拒绝。
            self._half_open_probe = False

    def allow_request(self) -> bool:
        """是否允许发起云端请求（OPEN 时拒绝；HALF_OPEN 只放一个探测请求）。"""
        with self._lock:
            self._refresh()
            if self._state == CircuitState.OPEN:
                return False
            if self._state == CircuitState.HALF_OPEN:
                if self._half_open_probe:
                    return False
                self._half_open_probe = True
                self._half_open_at = time.monotonic()
            return True

    def record_success(self) -> None:
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._half_open_probe = False

    def record_failure(self) -> None:
        with self._lock:
            self._refresh()
            if self._state == CircuitState.HALF_OPEN:
                # 半开状态探测失败，立即重新熔断。
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()
                self._half_open_probe = False
                return
            self._failure_count += 1
            if self._failure_count >= self.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()
                self._half_open_probe = False
