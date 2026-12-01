"""检测器协议：``detect(frame) -> list[Observation]``。"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..types import Observation


@runtime_checkable
class Detector(Protocol):
    name: str

    def detect(self, frame) -> list[Observation]:
        ...


class BaseDetector:
    """检测器基类：懒加载 + 可释放。子类实现 ``detect``（可选 ``load``/``release``）。"""

    name = "base"

    def load(self) -> None:
        return None

    def detect(self, frame) -> list[Observation]:  # pragma: no cover - 抽象
        raise NotImplementedError

    def release(self) -> None:
        return None

    def close(self) -> None:
        self.release()


__all__ = ["Detector", "BaseDetector"]
