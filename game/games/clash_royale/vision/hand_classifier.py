"""手牌分类器：在**真实手牌样本**上训练（对标 KataCR 的卡牌分类器）。

* 样本来源：对局中 ``BattleLearner`` 采的 ``game/io/card_samples/<卡名>/*.png``
  （标签由「模板识别 + 手牌⊆卡组 + 跨帧共识」给出，是**真实对局取景**，无域差）；
* 模型：sklearn MLP（CPU，快），存 ``memory/train/hand.pkl``；
* 推理：:class:`HandClassifier`，供 ``HandDetector`` **优先**使用，认不出再退回模板 NCC。

训练：``python -m game.games.clash_royale.vision.hand_classifier --train``
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from loguru import logger

#: 样本目录（BattleLearner 采）与模型输出（绝对路径，不依赖 cwd）
ROOT = Path(__file__).resolve().parents[4]          # bink/
SAMPLES_DIR = ROOT / "game" / "io" / "card_samples"
MODEL_PATH = ROOT / "memory" / "train" / "hand.pkl"
SIZE = (24, 30)


def atomic_dump(obj, path: Path) -> None:
    """原子写模型：先写临时文件再替换，并备份旧模型（防写坏/防无脑覆盖）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f)
    try:
        if path.exists():
            path.with_name(path.name + ".bak").write_bytes(path.read_bytes())
    except Exception:
        pass
    tmp.replace(path)


def featurize(crop) -> np.ndarray:
    """手牌裁剪 -> 特征向量（统一尺寸 + 逐图标准化，抗光照）。"""
    from PIL import Image

    img = crop if hasattr(crop, "convert") else Image.fromarray(np.asarray(crop))
    a = np.asarray(img.convert("RGB").resize(SIZE), dtype=np.float32) / 255.0
    return a.reshape(-1)


class HandClassifier:
    """手牌卡面分类器：**优先 ONNX（GPU/DirectML）**，回退 sklearn MLP（旧模型）。"""

    def __init__(self, model_path: Path = MODEL_PATH, onnx_path: Path | None = None,
                 labels_path: Path | None = None):
        self.labels: list[str] = []
        self.clf = None
        self.sess = None
        self._onnx_labels: list[str] = []
        self._size = (64, 80)
        self._mean = (0.5, 0.5, 0.5)
        self._std = (0.5, 0.5, 0.5)
        # 1) 优先 ONNX 分类器（对标 KataCR 的 ResNet，本机用 CNN 导出）。
        try:
            from .hand_cnn import BATTLE_LABELS, BATTLE_ONNX, LABELS_JSON, MEAN, MODEL_ONNX, SIZE, STD

            if onnx_path is not None:
                op, lp = Path(onnx_path), Path(labels_path) if labels_path else None
            else:
                op, lp = Path(MODEL_ONNX), Path(LABELS_JSON)
            if op.exists() and lp is not None and lp.exists():
                from common.ort_runtime import create_session

                self.sess = create_session(str(op))
                self._onnx_labels = json.loads(lp.read_text(encoding="utf-8"))
                self._size, self._mean, self._std = SIZE, MEAN, STD
                logger.info(f"[手牌] ONNX 分类器就绪：{len(self._onnx_labels)} 类（{op.name}）")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[手牌] ONNX 加载失败，回退 sklearn：{e}")
            self.sess = None
        # 2) 回退：旧的 sklearn MLP 模型。
        try:
            p = Path(model_path)
            if p.exists():
                with p.open("rb") as f:
                    d = pickle.load(f)
                self.clf = d.get("clf")
                self.labels = list(d.get("labels", []))
        except Exception:
            self.clf = None
            self.labels = []

    @property
    def ready(self) -> bool:
        return self.sess is not None or self.clf is not None

    def _prep_onnx(self, crop) -> np.ndarray:
        """裁剪 -> 与训练一致的归一化张量 (1,3,H,W)。"""
        from PIL import Image

        img = crop if hasattr(crop, "convert") else Image.fromarray(np.asarray(crop))
        img = img.convert("RGB").resize(self._size)
        a = np.asarray(img, dtype=np.float32) / 255.0
        a = (a - np.asarray(self._mean, np.float32)) / np.asarray(self._std, np.float32)
        return a.transpose(2, 0, 1)[None, ...].astype(np.float32)

    def _onnx_proba(self, crop) -> np.ndarray:
        x = self._prep_onnx(crop)
        out = self.sess.run(None, {self.sess.get_inputs()[0].name: x})[0]
        out = np.asarray(out, dtype=np.float32).reshape(-1)
        e = np.exp(out - out.max())
        return e / e.sum()

    def predict(self, crop) -> tuple[str, float]:
        """返回 (卡名, 置信度)；未就绪返回 ("", 0)。"""
        if self.sess is not None:
            try:
                p = self._onnx_proba(crop)
                i = int(np.argmax(p))
                return self._onnx_labels[i], float(p[i])
            except Exception:
                pass
        if self.clf is None:
            return "", 0.0
        try:
            proba = self.clf.predict_proba([featurize(crop)])[0]
            i = int(np.argmax(proba))
            return self.labels[i], float(proba[i])
        except Exception:
            return "", 0.0

    def predict_in(self, crop, pool) -> tuple[str, float]:
        """在**候选池内**选最可能的卡（手牌 ⊆ 卡组：绝不给卡组外的牌）。"""
        poolset = set(pool or [])
        if self.sess is not None:
            try:
                p = self._onnx_proba(crop)
                allowed = [i for i, l in enumerate(self._onnx_labels) if l in poolset]
                idx = allowed or list(range(len(self._onnx_labels)))
                best = max(idx, key=lambda i: float(p[i]))
                return self._onnx_labels[best], float(p[best])
            except Exception:
                pass
        if self.clf is None:
            return "", 0.0
        try:
            proba = self.clf.predict_proba([featurize(crop)])[0]
            allowed = [i for i, l in enumerate(self.labels) if l in poolset]
            idx = allowed or list(range(len(self.labels)))
            best = max(idx, key=lambda i: float(proba[i]))
            return self.labels[best], float(proba[best])
        except Exception:
            return "", 0.0


def train(samples_dir: Path = SAMPLES_DIR, min_per_class: int = 12) -> dict:
    """用真实手牌样本训练分类器。"""
    from PIL import Image
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d = Path(samples_dir)
    if not d.exists():
        return {"ok": False, "detail": "无样本目录"}
    X, y = [], []
    for sub in sorted(d.iterdir()):
        if not sub.is_dir() or sub.name.startswith("_"):
            continue
        files = list(sub.glob("*.png"))
        if len(files) < min_per_class:
            continue
        for p in files:
            try:
                X.append(featurize(Image.open(p)))
                y.append(sub.name)
            except Exception:
                continue
    if len(set(y)) < 2:
        return {"ok": False, "detail": f"类别不足（{len(set(y))}）；多打几局攒样本"}
    clf = make_pipeline(StandardScaler(),
                        MLPClassifier(hidden_layer_sizes=(256,), max_iter=400, random_state=0))
    clf.fit(np.asarray(X, dtype=np.float32), y)
    atomic_dump({"clf": clf, "labels": sorted(set(y))}, MODEL_PATH)
    return {"ok": True, "samples": len(X), "classes": len(set(y)), "model": str(MODEL_PATH)}


TEMPLATES_DIR = Path(__file__).resolve().parent / "assets" / "cards"


def _augment(img, n: int = 24):
    """从一张卡面模板生成 n 个轻微扰动样本（亮度/平移/缩放），抗取景差异。"""
    from PIL import Image, ImageEnhance

    base = img.convert("RGB")
    w, h = base.size
    out = []
    for k in range(n):
        im = base
        if k % 4 == 1:
            im = ImageEnhance.Brightness(im).enhance(0.85)
        elif k % 4 == 2:
            im = ImageEnhance.Brightness(im).enhance(1.15)
        elif k % 4 == 3:
            im = ImageEnhance.Contrast(im).enhance(1.2)
        dx = (k % 3) - 1
        dy = ((k // 3) % 3) - 1
        if dx or dy:
            im = im.transform(im.size, Image.AFFINE, (1, 0, dx, 0, 1, dy), resample=Image.BILINEAR)
        if k >= 12:
            f = 0.9 + (k % 5) * 0.05
            im = im.resize((max(1, int(w * f)), max(1, int(h * f))))
        out.append(im)
    return out


def train_from_templates(templates_dir: Path = TEMPLATES_DIR, per_card: int = 24,
                         include_samples: bool = True, sample_cap: int = 24) -> dict:
    """用**卡面模板**（认卡组时裁的）增强训练，立即覆盖当前卡组。

    模板来自 ``vision/assets/cards``（认卡组/扫收藏时裁的真实卡面），
    与手牌同源、无域差；再掺入对局样本（每类限量，避免旧卡组压制新卡组）。
    """
    from PIL import Image
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = [], []
    tdir = Path(templates_dir)
    if tdir.exists():
        for p in sorted(tdir.glob("*.png")):
            try:
                for im in _augment(Image.open(p), per_card):
                    X.append(featurize(im))
                    y.append(p.stem)
            except Exception:
                continue
    if include_samples and Path(SAMPLES_DIR).exists():
        for sub in sorted(Path(SAMPLES_DIR).iterdir()):
            if not sub.is_dir() or sub.name.startswith("_"):
                continue
            for p in list(sub.glob("*.png"))[:sample_cap]:
                try:
                    X.append(featurize(Image.open(p)))
                    y.append(sub.name)
                except Exception:
                    continue
    if len(set(y)) < 2:
        return {"ok": False, "detail": f"类别不足（{len(set(y))}）"}
    clf = make_pipeline(StandardScaler(),
                        MLPClassifier(hidden_layer_sizes=(256,), max_iter=400, random_state=0))
    clf.fit(np.asarray(X, dtype=np.float32), y)
    atomic_dump({"clf": clf, "labels": sorted(set(y))}, MODEL_PATH)
    return {"ok": True, "samples": len(X), "classes": len(set(y)), "model": str(MODEL_PATH)}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="手牌分类器：训练")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--from-templates", action="store_true", help="用卡面模板增强训练（推荐）")
    ap.add_argument("--min", type=int, default=12)
    args = ap.parse_args()
    if args.from_templates:
        print(train_from_templates())
    elif args.train:
        print(train(min_per_class=args.min))
    else:
        print("用法：--from-templates / --train")


if __name__ == "__main__":
    main()
