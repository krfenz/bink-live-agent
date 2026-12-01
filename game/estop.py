"""全局急停：按热键立刻停止游戏控制。

用 pynput 的全局热键监听（懒加载，未安装则退化为无操作）。
默认热键 ``f12``；可在 config 里改。
"""

from __future__ import annotations

from typing import Callable

from loguru import logger


class EmergencyStop:
    def __init__(self, hotkey: str = "f12", on_stop: Callable[[], None] | None = None):
        self.hotkey = (hotkey or "f12").strip().lower()
        self._on_stop = on_stop or (lambda: None)
        self._listener = None

    def _spec(self) -> str:
        key = self.hotkey.strip("<>")
        return f"<{key}>"

    def start(self) -> bool:
        try:
            from pynput.keyboard import GlobalHotKeys  # type: ignore

            self._listener = GlobalHotKeys({self._spec(): self._fire})
            self._listener.start()
            logger.info(f"[急停] 已启用，按 {self.hotkey.upper()} 立即停止游戏控制。")
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[急停] 不可用（未安装 pynput 或热键注册失败）：{e}")
            self._listener = None
            return False

    def _fire(self) -> None:
        logger.warning("[急停] 触发热键，停止游戏控制！")
        try:
            self._on_stop()
        except Exception:
            pass

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
