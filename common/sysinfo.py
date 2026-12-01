"""系统资源探测与运行时环境引导。

给 bink 做「机器适配」用：

* :func:`available_ram_gb` / :func:`total_ram_gb`：可用/总内存（Windows 用 ctypes，
  其它平台退化为读取 ``/proc/meminfo``，失败返回 ``None``）。
* :func:`free_vram_gb`：通过 ``nvidia-smi`` 尽力获取空闲显存（失败返回 ``None``）。
* :func:`setup_temp_dir`：把 ``TEMP/TMP/TMPDIR`` 指到项目内的 ``.temp``，
  避免 edge-tts / pydub / RVC 的中间文件塞满系统盘（C 盘）。
* :func:`has_enough_ram`：启动重负载（本地模型 / RVC）前的守卫。

所有函数都「尽力而为」，探测失败只返回 ``None``，绝不抛异常影响主流程。
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

_TEMP_READY = False
_VRAM_CACHE: tuple[int, float, float | None] | None = None  # (gpu_index, 时间戳, 空闲显存GB)
_CPU_LAST: tuple[int, int, int] | None = None  # (idle, kernel, user) 累计值


def cpu_count_logical() -> int:
    try:
        return os.cpu_count() or 1
    except Exception:
        return 1


def cpu_percent() -> float | None:
    """整机 CPU 使用率 0~100（Windows，用两次采样的差值）；其它平台返回 None。"""
    global _CPU_LAST
    if sys.platform != "win32":
        return None
    try:
        from ctypes import wintypes

        idle = wintypes.FILETIME()
        kernel = wintypes.FILETIME()
        user = wintypes.FILETIME()
        if not ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
        ):
            return None

        def _ft(ft) -> int:
            return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

        cur = (_ft(idle), _ft(kernel), _ft(user))
        last = _CPU_LAST
        _CPU_LAST = cur
        if last is None:
            return None
        total = (cur[1] - last[1]) + (cur[2] - last[2])  # kernel 已包含 idle
        if total <= 0:
            return None
        busy = total - (cur[0] - last[0])
        return max(0.0, min(100.0, busy * 100.0 / total))
    except Exception:
        return None


def limit_math_threads(threads: int | None = None) -> int:
    """限制数值库线程数，给系统/界面留余量，避免单进程把 CPU 吃满。

    必须在导入 numpy / onnxruntime / ctranslate2 / torch **之前**调用。
    已由环境变量指定时尊重用户设置；可用 ``BINK_CPU_THREADS`` 覆盖。
    """
    logical = cpu_count_logical()
    if threads is None:
        env = os.environ.get("BINK_CPU_THREADS", "")
        if env.isdigit():
            threads = int(env)
        else:
            threads = max(2, logical // 2)  # 32 逻辑核 -> 16（约等于物理核数）
    threads = max(1, min(int(threads), logical))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, str(threads))
    return threads


def total_ram_gb() -> float | None:
    """总物理内存（GB）。"""
    return _mem_status()[1]


def available_ram_gb() -> float | None:
    """当前可用物理内存（GB）。"""
    return _mem_status()[0]


def ram_usage() -> tuple[float, float] | None:
    """返回 ``(可用GB, 总GB)``，探测失败返回 ``None``。"""
    return _mem_status()


def _mem_status() -> tuple[float | None, float | None]:
    if sys.platform == "win32":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return None, None
            return stat.ullAvailPhys / (1024 ** 3), stat.ullTotalPhys / (1024 ** 3)
        except Exception:
            return None, None

    try:
        info = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                key, _, rest = line.partition(":")
                info[key.strip()] = int(rest.strip().split()[0]) * 1024
        return info.get("MemAvailable", 0) / (1024 ** 3), info.get("MemTotal", 0) / (1024 ** 3)
    except Exception:
        return None, None


def free_vram_gb(gpu_index: int = 0) -> float | None:
    """通过 nvidia-smi 获取指定 GPU 的空闲显存（GB），失败返回 None。"""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if out.returncode != 0 or not out.stdout.strip():
            return None
        return int(out.stdout.strip().splitlines()[0]) / 1024
    except Exception:
        return None


def free_vram_gb_cached(gpu_index: int = 0, ttl: float = 15.0) -> float | None:
    """带缓存的空闲显存查询：避免每秒都 spawn 一次 nvidia-smi 拖慢整机。"""
    global _VRAM_CACHE
    now = time.time()
    if (_VRAM_CACHE is not None and _VRAM_CACHE[0] == gpu_index
            and (now - _VRAM_CACHE[1]) < ttl):
        return _VRAM_CACHE[2]
    value = free_vram_gb(gpu_index)
    _VRAM_CACHE = (gpu_index, now, value)
    return value


def disk_free_gb(path: str | Path | None = None) -> float | None:
    """指定路径所在磁盘的可用空间（GB），失败返回 None。"""
    try:
        target = Path(path) if path else Path(__file__).resolve().parent.parent
        return shutil.disk_usage(str(target)).free / (1024 ** 3)
    except Exception:
        return None


def has_enough_ram(min_gb: float) -> bool:
    """可用内存是否 >= ``min_gb``；探测失败时返回 True（不阻塞）。"""
    avail = available_ram_gb()
    if avail is None:
        return True
    return avail >= min_gb


def setup_temp_dir(root: str | Path | None = None) -> str:
    """把临时目录指到项目内的 ``.temp``，返回该目录路径。

    必须在导入/调用 edge-tts、pydub、RVC 之前调用（越早越好），
    因为 ``tempfile`` 会缓存首次解析结果。
    """
    global _TEMP_READY
    base = Path(root) if root else Path(__file__).resolve().parent.parent
    temp = base / ".temp"
    try:
        temp.mkdir(parents=True, exist_ok=True)
        os.environ["TEMP"] = str(temp)
        os.environ["TMP"] = str(temp)
        os.environ["TMPDIR"] = str(temp)
        _TEMP_READY = True
    except Exception:
        pass
    return str(temp)


def temp_ready() -> bool:
    return _TEMP_READY


def cleanup_temp_dir(max_age_hours: float = 6.0, exts: tuple[str, ...] = (".mp3", ".wav")) -> int:
    """清理项目 ``.temp`` 下过期的中间音频（TTS/ASR），返回删除数量。

    只删音频，不动调试截图，避免误删用户想看的画面。
    """
    base = Path(__file__).resolve().parent.parent / ".temp"
    if not base.exists():
        return 0
    cutoff = time.time() - max_age_hours * 3600
    removed = 0
    try:
        for p in base.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink()
                    removed += 1
            except Exception:
                pass
    except Exception:
        pass
    return removed
