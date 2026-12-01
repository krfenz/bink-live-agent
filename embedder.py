"""bink 嵌入接口（语义记忆用）。

默认 ``NullEmbedder``：不装任何模型，记忆退化为关键词检索（现状）。
想开语义记忆时，把 config 里 ``embedder.name`` 改成 ``fastembed``：

* ``fastembed`` 走 ONNX Runtime（CPU 即可，不需要 torch），模型约 90MB；
* 模型缓存放项目内 ``.models``，避免塞满 C 盘。

用法::

    from embedder import get_embedder, cosine

    emb = get_embedder("fastembed")
    if emb.available:
        vecs = emb.embed(["你好", "今天天气"])
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path

from loguru import logger

ROOT = Path(__file__).resolve().parent


class BaseEmbedder(ABC):
    name = "base"
    dim: int = 0

    @property
    def available(self) -> bool:
        return False

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """把一批文本转成向量；不可用时返回空列表。"""
        raise NotImplementedError


class NullEmbedder(BaseEmbedder):
    """占位实现：不提供向量，记忆走关键词检索。"""

    name = "null"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return []


class FastEmbedEmbedder(BaseEmbedder):
    """基于 fastembed（ONNX，CPU）的嵌入实现，懒加载。"""

    name = "fastembed"

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5",
                 cache_dir: str | Path | None = None):
        self.model_name = model_name
        self.cache_dir = str(cache_dir or (ROOT / ".models"))
        self._model = None
        self._failed = False

    @property
    def available(self) -> bool:
        try:
            return self._load() is not None
        except Exception:
            return False

    def _load(self):
        if self._failed:          # 失败过就不再重试（避免每次 add/search 都 import/下载）
            return None
        if self._model is not None:
            return self._model
        try:
            from fastembed import TextEmbedding  # type: ignore

            self._model = TextEmbedding(model_name=self.model_name, cache_dir=self.cache_dir)
            logger.info(f"[嵌入] fastembed 已加载：{self.model_name}")
            return self._model
        except Exception as e:  # noqa: BLE001
            self._failed = True
            logger.warning(f"[嵌入] fastembed 不可用（未安装或下载失败），已停用：{e}")
            return None

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        if model is None or not texts:
            return []
        try:
            return [list(map(float, v)) for v in model.embed(texts)]
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[嵌入] 计算失败：{e}")
            return []


def get_embedder(name: str = "null", **kwargs) -> BaseEmbedder:
    name = (name or "null").lower()
    if name == "fastembed":
        return FastEmbedEmbedder(**kwargs)
    return NullEmbedder()


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
