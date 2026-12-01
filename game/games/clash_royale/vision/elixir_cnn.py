"""圣水数字分类器（CNN，GPU 训练 / ONNX 推理）。

数据：KataCR 的 ``images/elixir_classification/<label>/*.jpg``（32×32 数字，标签 ``-4..1``，
对应圣水/费用数字的细分，用于对检测结果做精读）。

流程::

    python -m game.games.clash_royale.vision.elixir_cnn --import   # 从 referrence 数据集导入
    python -m game.games.clash_royale.vision.elixir_cnn --train    # 训练 + 导出 ONNX

产出 ``memory/train/elixir.onnx`` + ``memory/train/elixir_labels.json``。
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]              # bink/
WORKSPACE = ROOT.parent                                 # 仓库根（工作区）
SAMPLES_DIR = ROOT / "game" / "io" / "elixir_samples"
MODEL_ONNX = ROOT / "memory" / "train" / "elixir.onnx"
LABELS_JSON = ROOT / "memory" / "train" / "elixir_labels.json"

#: KataCR 数据集源（工作区内）
KATACR_SRC = (WORKSPACE / "referrence" / "KataCR-master"
              / "Clash-Royale-Detection-Dataset-master" / "images" / "elixir_classification")

#: 输入尺寸（宽, 高）——数据集就是 32×32
SIZE = (32, 32)
MEAN, STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)


def import_dataset(src: Path = KATACR_SRC, overwrite: bool = False) -> dict:
    """把 KataCR 的 elixir_classification 拷进工作区样本目录（转 PNG）。"""
    from PIL import Image

    if not src.exists():
        return {"ok": False, "detail": f"缺数据源 {src}"}
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    saved: dict[str, int] = {}
    for d in sorted(src.iterdir()):
        if not d.is_dir():
            continue
        out = SAMPLES_DIR / d.name
        out.mkdir(parents=True, exist_ok=True)
        n = 0
        for p in sorted(d.glob("*.jpg")):
            dst = out / f"kata_{p.stem}.png"
            if dst.exists() and not overwrite:
                n += 1
                continue
            Image.open(p).convert("RGB").save(dst)
            n += 1
        saved[d.name] = n
    return {"ok": True, "classes": len(saved), "images": sum(saved.values()), "dir": str(SAMPLES_DIR)}


def collect_samples() -> tuple[list[Path], list[str]]:
    paths: list[Path] = []
    labels: list[str] = []
    if not SAMPLES_DIR.exists():
        return paths, labels
    for sub in sorted(SAMPLES_DIR.iterdir()):
        if not sub.is_dir() or sub.name.startswith("_"):
            continue
        for p in sorted(sub.glob("*.png")):
            paths.append(p)
            labels.append(sub.name)
    return paths, labels


def _build_model(num_classes: int):
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(3, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, num_classes),
    )


def _transforms(train: bool):
    from torchvision import transforms

    base = [transforms.Resize((SIZE[1], SIZE[0]))]
    if train:
        base += [
            transforms.RandomResizedCrop((SIZE[1], SIZE[0]), scale=(0.7, 1.0)),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
            transforms.RandomAffine(degrees=8, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        ]
    base += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(base)


class _DigitDataset:
    def __init__(self, paths, labels, classes, train: bool):
        self.paths = list(paths)
        self.labels = list(labels)
        self.classes = list(classes)
        self._idx = {c: i for i, c in enumerate(self.classes)}
        self.tf = _transforms(train)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), self._idx[self.labels[i]]


def train(epochs: int = 40, batch: int = 32, lr: float = 1e-3, val_ratio: float = 0.2,
          seed: int = 0, device: str | None = None) -> dict:
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, WeightedRandomSampler

    paths, labels = collect_samples()
    classes = sorted(set(labels))
    if len(classes) < 2:
        return {"ok": False, "detail": "类别不足；先 --import 导入数据集"}
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    rng = np.random.default_rng(seed)
    tr_p, tr_l, va_p, va_l = [], [], [], []
    for c in classes:
        idxs = list(rng.permutation([i for i, l in enumerate(labels) if l == c]))
        k = int(round(len(idxs) * val_ratio))
        k = min(k, len(idxs) - 1) if len(idxs) > 1 else 0
        for i in idxs[:k]:
            va_p.append(paths[i]); va_l.append(labels[i])
        for i in idxs[k:]:
            tr_p.append(paths[i]); tr_l.append(labels[i])

    tr_ds = _DigitDataset(tr_p, tr_l, classes, train=True)
    va_ds = _DigitDataset(va_p, va_l, classes, train=False)
    counts = np.array([tr_l.count(c) for c in classes], dtype=np.float64)
    weights = 1.0 / np.maximum(counts, 1.0)
    sample_w = [float(weights[tr_ds._idx[c]]) for c in tr_l]
    sampler = WeightedRandomSampler(sample_w, num_samples=len(tr_l), replacement=True)

    tr_loader = DataLoader(tr_ds, batch_size=min(batch, max(2, len(tr_ds))),
                           sampler=sampler, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=64, num_workers=0)

    model = _build_model(len(classes)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    lossf = nn.CrossEntropyLoss()

    best_acc, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = lossf(model(x), y)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * x.size(0)
        sched.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in va_loader:
                x, y = x.to(device), y.to(device)
                correct += int((model(x).argmax(1) == y).sum())
                total += x.size(0)
        acc = correct / max(1, total)
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == 1:
            print(f"[圣水CNN] epoch {ep}/{epochs} loss={tot / max(1, len(tr_l)):.4f} val_acc={acc:.3f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    export_onnx(model, classes)
    return {"ok": True, "samples": len(paths), "classes": len(classes),
            "val_acc": round(float(best_acc), 3), "model": str(MODEL_ONNX)}


def export_onnx(model, classes: list[str]) -> None:
    import torch

    MODEL_ONNX.parent.mkdir(parents=True, exist_ok=True)
    model = model.to("cpu").eval()
    dummy = torch.randn(1, 3, SIZE[1], SIZE[0])
    tmp = MODEL_ONNX.with_name(MODEL_ONNX.name + ".tmp")
    torch.onnx.export(model, dummy, str(tmp), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    tmp.replace(MODEL_ONNX)
    LABELS_JSON.write_text(json.dumps(classes, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="圣水数字分类器：导入 / 训练")
    ap.add_argument("--import", dest="do_import", action="store_true", help="从 referrence 数据集导入")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.do_import:
        print(import_dataset(overwrite=a.overwrite))
    if a.train:
        print(train(epochs=a.epochs))
    if not a.do_import and not a.train:
        print("用法：--import / --train")


if __name__ == "__main__":
    main()
