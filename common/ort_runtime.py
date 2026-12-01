"""ONNX Runtime 会话工厂：优先 GPU 后端（CUDA / DirectML），失败自动回退 CPU。

* 装了 ``onnxruntime-gpu`` → 用 ``CUDAExecutionProvider``（会自动预加载 pip 的 CUDA 库）；
* 装了 ``onnxruntime-directml`` → 用 ``DmlExecutionProvider``（Windows，无需 CUDA）；
* 都没装（CPU 版）→ ``CPUExecutionProvider``。

可用环境变量 ``BINK_ORT_PROVIDERS`` 手动指定，例如
``BINK_ORT_PROVIDERS=DmlExecutionProvider,CPUExecutionProvider``。
"""

from __future__ import annotations

import os

from loguru import logger

_PRELOADED = False
#: GPU 优先顺序
_PROVIDER_ORDER = [
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "CPUExecutionProvider",
]


def preload_dlls() -> None:
    """onnxruntime-gpu：把 pip 安装的 CUDA/cuDNN DLL 预加载进来（其它版本忽略）。"""
    global _PRELOADED
    if _PRELOADED:
        return
    _PRELOADED = True
    try:
        import onnxruntime as ort

        fn = getattr(ort, "preload_dlls", None)
        if callable(fn):
            fn()
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[ONNX] 预加载 CUDA 库失败（忽略）：{e}")


def available_providers() -> list[str]:
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        return ["CPUExecutionProvider"]


def select_providers() -> list[str]:
    """环境变量优先；否则按 GPU 优先顺序自动挑可用后端。"""
    env = os.environ.get("BINK_ORT_PROVIDERS", "").strip()
    if env:
        return [p.strip() for p in env.split(",") if p.strip()]
    avail = set(available_providers())
    picked = [p for p in _PROVIDER_ORDER if p in avail]
    return picked or ["CPUExecutionProvider"]


def _session_options():
    import onnxruntime as ort

    so = ort.SessionOptions()
    # 限制 CPU 线程（GPU 推理时影响很小；CPU 回退时给系统留余量）。
    env = os.environ.get("BINK_CPU_THREADS", "")
    if env.isdigit() and int(env) > 0:
        so.intra_op_num_threads = int(env)
        so.inter_op_num_threads = 1
    return so


def create_session(model_path: str):
    """建 ONNX 会话：优先 GPU，建失败自动回退 CPU。"""
    import onnxruntime as ort

    preload_dlls()
    providers = select_providers()
    so = _session_options()
    try:
        sess = ort.InferenceSession(model_path, sess_options=so, providers=providers)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[ONNX] 用 {providers} 建会话失败，回退 CPU：{e}")
        sess = ort.InferenceSession(model_path, sess_options=so,
                                    providers=["CPUExecutionProvider"])
    logger.info(f"[ONNX] {os.path.basename(model_path)} -> {sess.get_providers()}")
    return sess
