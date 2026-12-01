"""指令执行层：把受限指令翻译成游戏动作，并回传执行结果（ack 闭环）。

优先级：插件 API > pynput 模拟按键（最后选项）。
**不接收原始鼠标坐标**，只接收 :class:`game.action_set.Command`。

* :class:`PluginCommandExecutor`（首选）：把指令 JSON（含 `cmd_id`）发给插件；
  真实执行结果由插件在下一次状态里的 `ack` 字段回传，控制器负责对账。
* :class:`PynputExecutor`（兜底）：没有插件时用 pynput 模拟按键。
* :class:`DryRunExecutor`：只记录不执行（安全默认）。
"""

from __future__ import annotations

import json
import socket
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from game.action_set import Command


@dataclass
class ActionResult:
    cmd_id: str = ""
    ok: bool = True
    detail: str = ""


class CommandExecutor(ABC):
    @abstractmethod
    def execute(self, command: Command) -> ActionResult:
        raise NotImplementedError

    def stop(self) -> None:
        return None

    def close(self) -> None:
        self.stop()


class DryRunExecutor(CommandExecutor):
    """干跑：只记录/打印指令。"""

    def __init__(self):
        self.history: list[Command] = []

    def execute(self, command: Command) -> ActionResult:
        self.history.append(command)
        logger.info(f"[干跑] {command.describe()}")
        return ActionResult(cmd_id=command.cmd_id, ok=True, detail="dry-run")


class PynputExecutor(CommandExecutor):
    """pynput 按键兜底（仅方向/跳跃/攻击；复杂动作交给插件）。"""

    KEYMAP = {
        "move_left": "a",
        "move_right": "d",
        "move_up": "w",
        "move_down": "s",
        "jump": "space",
        "attack": "j",
    }

    def __init__(self):
        self._kb = None

    def _load(self):
        if self._kb is None:
            try:
                from pynput.keyboard import Controller  # type: ignore

                self._kb = Controller()
            except Exception as e:  # noqa: BLE001
                raise RuntimeError("未安装 pynput，无法模拟按键。") from e
        return self._kb

    def _resolve_key(self, name: str):
        if name == "space":
            from pynput.keyboard import Key

            return Key.space
        return name

    def execute(self, command: Command) -> ActionResult:
        try:
            kb = self._load()
            if command.action in ("move_left", "move_right", "move_up", "move_down"):
                key = self._resolve_key(self.KEYMAP[command.action])
                duration = min(command.duration or 1.0, 5.0)
                kb.press(key)
                time.sleep(duration)
                kb.release(key)
            elif command.action in ("jump", "attack"):
                key = self._resolve_key(self.KEYMAP[command.action])
                kb.press(key)
                kb.release(key)
            elif command.action == "move_towards":
                # 无目标坐标信息时退化为攻击。
                key = self._resolve_key(self.KEYMAP["attack"])
                kb.press(key)
                kb.release(key)
            elif command.action == "wait":
                time.sleep(min(command.duration or 1.0, 5.0))
            return ActionResult(cmd_id=command.cmd_id, ok=True, detail="pynput")
        except Exception as e:  # noqa: BLE001
            return ActionResult(cmd_id=command.cmd_id, ok=False, detail=str(e))


class PluginCommandExecutor(CommandExecutor):
    """把指令 JSON 发给游戏插件（首选，最稳）。

    * ``mode="file"``：写命令到 ``path``，插件轮询读取。
    * ``mode="socket"``：把命令按行发到 ``host:port``（插件作为服务端）。
    """

    def __init__(self, mode: str = "file", path: str = "", host: str = "127.0.0.1",
                 port: int = 0, timeout: float = 0.5):
        self.mode = mode
        self.path = Path(path) if path else None
        self.host = host
        self.port = port
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()

    def _ensure_socket(self) -> socket.socket:
        if self._sock is None:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(self.timeout)
            s.connect((self.host, self.port))
            self._sock = s
        return self._sock

    def execute(self, command: Command) -> ActionResult:
        line = json.dumps(command.to_dict(), ensure_ascii=False)
        with self._lock:
            try:
                if self.mode == "file":
                    if self.path is None:
                        return ActionResult(cmd_id=command.cmd_id, ok=False, detail="no path")
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    self.path.write_text(line + "\n", encoding="utf-8")
                else:
                    self._ensure_socket().sendall((line + "\n").encode("utf-8"))
                return ActionResult(cmd_id=command.cmd_id, ok=True, detail="sent")
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[执行] 发送指令失败：{e}")
                try:
                    if self._sock is not None:
                        self._sock.close()
                except Exception:
                    pass
                self._sock = None
                return ActionResult(cmd_id=command.cmd_id, ok=False, detail=str(e))

    def stop(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
