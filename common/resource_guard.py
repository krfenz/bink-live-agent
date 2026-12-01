"""资源守卫（防死机）：持续盯着可用内存 / 磁盘，告急时自动降级并告警。

bink 长时间运行时，对局自学（每帧写卡面样本）、H.264 流解码、本地模型等
会不断吃内存和磁盘；一旦耗尽，整机会卡死。这里做一个轻量看门狗：

* 纯 ``ctypes`` / ``shutil`` 探测，**不起子进程**，开销极小；
* 结果按 ``interval`` 秒节流，避免频繁查询；
* 分 ``ok`` / ``warn`` / ``critical`` 三档；
* 进入 ``critical`` 时触发回调（总控告警、关掉重负载学习等）。

用法::

    from common.resource_guard import guard

    guard.on_critical(lambda st: print("资源告急", st))
    if guard.critical:
        ...   # 跳过重负载写入
    st = guard.status()   # {"level": "ok", ...}
"""

from __future__ import annotations

import threading
import time
from typing import Callable

from loguru import logger

from common.sysinfo import available_ram_gb, cpu_percent, disk_free_gb, free_vram_gb_cached


class ResourceGuard:
    def __init__(
        self,
        min_avail_ram_gb: float = 1.5,
        warn_avail_ram_gb: float = 3.0,
        min_disk_gb: float = 2.0,
        interval: float = 5.0,
        cpu_warn: float = 90.0,
        cpu_critical: float = 96.0,
        cpu_hot_samples: int = 3,
    ):
        self.min_avail_ram_gb = float(min_avail_ram_gb)
        self.warn_avail_ram_gb = float(warn_avail_ram_gb)
        self.min_disk_gb = float(min_disk_gb)
        self.interval = float(interval)
        self.cpu_warn = float(cpu_warn)
        self.cpu_critical = float(cpu_critical)
        self.cpu_hot_samples = max(1, int(cpu_hot_samples))

        self._lock = threading.Lock()
        self._last_ts = 0.0
        self._critical = False
        self._cpu_hot = 0
        self._callbacks: list[Callable[[dict], None]] = []
        self._status: dict = {
            "level": "ok",
            "reason": "",
            "avail_ram_gb": None,
            "disk_free_gb": None,
            "vram_free_gb": None,
            "cpu_percent": None,
            "ts": 0.0,
        }

    # ------------------------------------------------------------------ 回调
    def on_critical(self, cb: Callable[[dict], None]) -> None:
        """注册「进入 critical」时的回调（回调里别做重活）。"""
        self._callbacks.append(cb)

    # ------------------------------------------------------------------ 状态
    @property
    def critical(self) -> bool:
        return self._critical

    def status(self, force: bool = False) -> dict:
        """返回当前资源状态；默认按 ``interval`` 秒节流探测。"""
        now = time.time()
        with self._lock:
            if not force and (now - self._last_ts) < self.interval:
                return dict(self._status)
            self._last_ts = now
            old_level = self._status.get("level", "ok")
            st = self._probe()
            was_critical = self._critical
            self._status = st
            self._critical = st["level"] == "critical"
            cbs = list(self._callbacks) if (self._critical and not was_critical) else []
            if st["level"] != old_level:
                if st["level"] == "ok":
                    logger.info("[资源守卫] 资源恢复正常。")
                else:
                    logger.warning(f"[资源守卫] {st['level']}：{st['reason']}")
        # 回调在锁外执行，避免死锁 / 阻塞探测。
        for cb in cbs:
            try:
                cb(dict(st))
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[资源守卫] 回调失败：{e}")
        return dict(st)

    def should_pause_writes(self) -> bool:
        """重负载写入（样本落盘等）是否应暂停。"""
        return self.status()["level"] == "critical"

    # ------------------------------------------------------------------ 探测
    def _probe(self) -> dict:
        avail = available_ram_gb()
        disk = disk_free_gb()
        vram = free_vram_gb_cached()
        cpu = cpu_percent()

        # CPU 需要「持续高」才算过载，避免一次转写尖峰就误判。
        if cpu is not None and cpu >= self.cpu_critical:
            self._cpu_hot += 1
        else:
            self._cpu_hot = 0

        level = "ok"
        reason = ""
        if avail is not None and avail < self.min_avail_ram_gb:
            level, reason = "critical", f"可用内存仅 {avail:.1f} GB"
        elif disk is not None and disk < self.min_disk_gb:
            level, reason = "critical", f"磁盘可用仅 {disk:.1f} GB"
        elif self._cpu_hot >= self.cpu_hot_samples:
            level, reason = "critical", f"CPU 持续 {cpu:.0f}%"
        elif avail is not None and avail < self.warn_avail_ram_gb:
            level, reason = "warn", f"可用内存偏低 {avail:.1f} GB"
        elif disk is not None and disk < self.min_disk_gb * 3:
            level, reason = "warn", f"磁盘空间偏紧 {disk:.1f} GB"
        elif cpu is not None and cpu >= self.cpu_warn:
            level, reason = "warn", f"CPU 偏高 {cpu:.0f}%"

        return {
            "level": level,
            "reason": reason,
            "avail_ram_gb": avail,
            "disk_free_gb": disk,
            "vram_free_gb": vram,
            "cpu_percent": cpu,
            "ts": time.time(),
        }


#: 全局单例（各模块直接 import 使用）。
guard = ResourceGuard()
