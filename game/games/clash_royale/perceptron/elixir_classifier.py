"""圣水（费用）数字分类器推理（对标 KataCR ``classification/elixir``）。

用 ``vision/elixir_cnn.py`` 训练出的 ``memory/train/elixir.onnx``；标签为 ``-4..1``：

* **负值 = 出牌费用徽章**，费用 = ``-label``（参考 ``ActionBuilder`` 的判据）；
* 非负 = 非出牌徽章（噪声 / 圣水收集器等），忽略。

``classify(crop) -> (label:int|None, conf:float)``。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from loguru import logger


class ElixirClassifier:
    def __init__(self, model_path: Path | None = None):
        self.sess = None
        self.labels: list[str] = []
        self._size = (32, 32)
        self._mean = (0.5, 0.5, 0.5)
        self._std = (0.5, 0.5, 0.5)
        try:
            from ..vision.elixir_cnn import LABELS_JSON, MEAN, MODEL_ONNX, SIZE, STD

            mp = Path(model_path or MODEL_ONNX)
            if mp.exists() and Path(LABELS_JSON).exists():
                from common.ort_runtime import create_session

                self.sess = create_session(str(mp))
                self.labels = json.loads(Path(LABELS_JSON).read_text(encoding="utf-8"))
                self._size, self._mean, self._std = SIZE, MEAN, STD
                logger.info(f"[圣水] ONNX 分类器就绪：{len(self.labels)} 类")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[圣水] 分类器加载失败：{e}")
            self.sess = None

    @property
    def ready(self) -> bool:
        return self.sess is not None

    def _prep(self, crop) -> np.ndarray:
        from PIL import Image

        img = crop if hasattr(crop, "convert") else Image.fromarray(np.asarray(crop))
        a = np.asarray(img.convert("RGB").resize(self._size), dtype=np.float32) / 255.0
        a = (a - np.asarray(self._mean, np.float32)) / np.asarray(self._std, np.float32)
        return a.transpose(2, 0, 1)[None, ...].astype(np.float32)

    def classify(self, crop) -> tuple[int | None, float]:
        """返回 ``(label, conf)``；未就绪返回 ``(None, 0)``。"""
        if self.sess is None:
            return None, 0.0
        try:
            out = self.sess.run(None, {self.sess.get_inputs()[0].name: self._prep(crop)})[0]
            p = np.asarray(out, dtype=np.float32).reshape(-1)
            e = np.exp(p - p.max())
            p = e / e.sum()
            i = int(np.argmax(p))
            return int(self.labels[i]), float(p[i])
        except Exception:
            return None, 0.0

    def cost(self, crop) -> tuple[int | None, float]:
        """返回 ``(费用, conf)``：仅当标签为负（出牌徽章）时给费用，否则 ``(None, conf)``。"""
        label, conf = self.classify(crop)
        if label is None or label >= 0:
            return None, conf
        return -label, conf


__all__ = ["ElixirClassifier"]
