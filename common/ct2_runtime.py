"""ctranslate2（faster-whisper 后端）CUDA 运行库定位。

ctranslate2 4.x 的 GPU 推理需要 CUDA 12 + cuDNN 9。pip 安装的
``nvidia-cublas-cu12`` / ``nvidia-cudnn-cu12`` 会把 DLL 放到
``site-packages/nvidia/*/bin``，但那里默认不在 DLL 搜索路径上。
本模块在导入 ctranslate2 **之前**把这些目录加入搜索路径，让 GPU 可用；
找不到则静默返回 False（faster-whisper 会自动回退 CPU）。
"""

from __future__ import annotations

import os
import sysconfig
from pathlib import Path

from loguru import logger

_READY = False
_OK = False


def _candidate_bin_dirs() -> list[Path]:
    dirs: list[Path] = []
    roots: list[Path] = []
    try:
        purelib = sysconfig.get_paths().get("purelib")
        if purelib:
            roots.append(Path(purelib) / "nvidia")
    except Exception:
        pass
    # 兼容：venv 下的常见位置
    here = Path(__file__).resolve().parent.parent
    roots.append(here / ".venv" / "Lib" / "site-packages" / "nvidia")
    for root in roots:
        if root.exists():
            dirs.extend(sorted(root.glob("*/bin")))
    return dirs


def setup_cuda_dlls() -> bool:
    """把 pip 的 CUDA/cuDNN DLL 目录加入搜索路径；成功返回 True。"""
    global _READY, _OK
    if _READY:
        return _OK
    _READY = True
    if os.name != "nt":
        _OK = True
        return _OK
    added = 0
    for d in _candidate_bin_dirs():
        try:
            os.add_dll_directory(str(d))
        except Exception:
            pass
        try:
            os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
            added += 1
        except Exception:
            pass
    _OK = added > 0
    if _OK:
        logger.info(f"[ct2] 已加入 {added} 个 CUDA DLL 目录（whisper 可尝试 GPU）。")
    return _OK
