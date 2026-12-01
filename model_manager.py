"""bink 重模型调度器。

8G 显存一次只能驻留一个大模型（RVC / VLM / 本地 LLM / 嵌入模型）。
本模块统一管理「按需加载、用完卸载、互斥驻留」，并在加载前做
显存/内存守卫，避免把机器压垮。

用法::

    from model_manager import ModelManager

    mm = ModelManager.instance()
    mm.register("vlm", loader=lambda: load_vlm(), vram_gb=4.0)
    model = mm.acquire("vlm")          # 需要时加载；会先卸载互斥模型
    ...
    mm.release("vlm")                   # 可选，交给 LRU 也行

设计：只负责调度，不关心模型是什么；loader 是任意返回模型对象的可调用。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from loguru import logger

from common.sysinfo import available_ram_gb, free_vram_gb


@dataclass
class _Entry:
    name: str
    loader: Callable[[], Any]
    vram_gb: float = 0.0
    ram_gb: float = 0.0
    model: Any = None
    last_used: float = 0.0
    loaded: bool = False


class ModelManager:
    """重模型调度器（进程内单例）。"""

    _instance: "ModelManager | None" = None
    _instance_lock = threading.Lock()

    def __init__(self, min_free_ram_gb: float = 2.0, min_free_vram_gb: float = 1.0,
                 max_loaded: int = 1):
        self.min_free_ram_gb = min_free_ram_gb
        self.min_free_vram_gb = min_free_vram_gb
        self.max_loaded = max(1, max_loaded)
        self._entries: dict[str, _Entry] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ 注册
    def register(self, name: str, loader: Callable[[], Any],
                 vram_gb: float = 0.0, ram_gb: float = 0.0) -> None:
        with self._lock:
            self._entries[name] = _Entry(name=name, loader=loader, vram_gb=vram_gb, ram_gb=ram_gb)

    def unregister(self, name: str) -> None:
        with self._lock:
            self.release(name)
            self._entries.pop(name, None)

    # ------------------------------------------------------------------ 获取
    def acquire(self, name: str) -> Any:
        """获取模型：已加载则直接用，否则（卸载互斥模型后）加载。"""
        with self._lock:
            entry = self._entries.get(name)
            if entry is None:
                raise KeyError(f"未注册的模型：{name}")
            if entry.loaded and entry.model is not None:
                entry.last_used = time.time()
                return entry.model

            self._ensure_capacity(entry)
            logger.info(f"[模型调度] 加载 {name}（显存~{entry.vram_gb}G / 内存~{entry.ram_gb}G）")
            model = entry.loader()
            entry.model = model
            entry.loaded = True
            entry.last_used = time.time()
            return model

    def release(self, name: str) -> None:
        """显式卸载（调用模型的 close()，如果存在）。"""
        with self._lock:
            entry = self._entries.get(name)
            if entry is None or not entry.loaded:
                return
            self._do_unload(entry)

    def unload_all(self) -> None:
        with self._lock:
            for entry in self._entries.values():
                if entry.loaded:
                    self._do_unload(entry)

    def loaded(self) -> list[str]:
        with self._lock:
            return [e.name for e in self._entries.values() if e.loaded]

    def status(self) -> dict:
        return {
            "loaded": self.loaded(),
            "ram_free_gb": available_ram_gb(),
            "vram_free_gb": free_vram_gb(),
        }

    # ------------------------------------------------------------------ 内部
    def _ensure_capacity(self, target: _Entry) -> None:
        """卸载互斥模型 + 守卫检查（需在锁内调用）。"""
        if target.vram_gb > 0:
            vram = free_vram_gb()
            if vram is not None and vram < target.vram_gb + self.min_free_vram_gb:
                logger.warning(
                    f"[模型调度] 空闲显存 {vram:.1f}G < 需要 {target.vram_gb:.1f}G+余量，"
                    f"先卸载其它模型"
                )
        if target.ram_gb > 0:
            ram = available_ram_gb()
            if ram is not None and ram < target.ram_gb + self.min_free_ram_gb:
                logger.warning(
                    f"[模型调度] 可用内存 {ram:.1f}G < 需要 {target.ram_gb:.1f}G+余量，"
                    f"先卸载其它模型"
                )

        # 先卸载所有其它已加载模型（互斥驻留）。
        for other in self._entries.values():
            if other is not target and other.loaded:
                self._do_unload(other)

    def _do_unload(self, entry: _Entry) -> None:
        model = entry.model
        entry.model = None
        entry.loaded = False
        logger.info(f"[模型调度] 卸载 {entry.name}")
        close = getattr(model, "close", None) or getattr(model, "unload", None)
        if callable(close):
            try:
                close()
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[模型调度] 卸载 {entry.name} 出错：{e}")

    # ------------------------------------------------------------------ 单例
    @classmethod
    def instance(cls) -> "ModelManager":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance
