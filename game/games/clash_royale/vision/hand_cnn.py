"""手牌卡面分类器（CNN，GPU 训练 / ONNX 推理）——对标 KataCR 的 ResNet 卡牌分类器。

数据（都是**真实卡面**，无人工标注）：

* 模板卡面 ``vision/assets/{cards,cards_deck}/*.png``：认卡组/扫收藏时 OCR 打标裁下的卡面；
* 对局手牌样本 ``game/io/card_samples/<card>/*.png``：``BattleLearner`` 自监督打标。

流程::

    采集真实卡面 → 训练小 CNN（torch，GPU）→ 导出 ONNX（DirectML）→ HandClassifier 推理

训练：``python -m game.games.clash_royale.vision.hand_cnn --train``
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]          # bink/
ASSETS = Path(__file__).resolve().parent / "assets"
TEMPLATE_DIRS = [ASSETS / "cards", ASSETS / "cards_deck"]
SAMPLES_DIR = ROOT / "game" / "io" / "card_samples"
MODEL_ONNX = ROOT / "memory" / "train" / "hand.onnx"
LABELS_JSON = ROOT / "memory" / "train" / "hand_labels.json"
#: 对战手牌**专用**模型：只用对战域样本训练（与卡组页模板不混域），对战识别更准。
BATTLE_ONNX = ROOT / "memory" / "train" / "hand_battle.onnx"
BATTLE_LABELS = ROOT / "memory" / "train" / "hand_battle_labels.json"

#: 网络输入尺寸（宽, 高）——与 KataCR 分类器 (80,64) 同量级
SIZE = (64, 80)
#: 推理/训练共用的归一化（两端必须一致）
MEAN, STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)


def collect_samples(min_per_class: int = 1) -> tuple[list[Path], list[str]]:
    """汇总所有真实卡面（模板 + 对局样本），返回 ``(paths, labels)``。"""
    by_class: dict[str, list[Path]] = {}
    seen: set[str] = set()
    for d in TEMPLATE_DIRS:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.png")):
            if p.stem in seen:
                continue
            seen.add(p.stem)
            by_class.setdefault(p.stem, []).append(p)
    if SAMPLES_DIR.exists():
        for sub in sorted(SAMPLES_DIR.iterdir()):
            if not sub.is_dir() or sub.name.startswith("_"):
                continue
            for p in sorted(sub.glob("*.png")):
                by_class.setdefault(sub.name, []).append(p)
    paths: list[Path] = []
    labels: list[str] = []
    for name, ps in sorted(by_class.items()):
        if len(ps) < min_per_class:
            continue
        for p in ps:
            paths.append(p)
            labels.append(name)
    return paths, labels


def _build_model(num_classes: int):
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(3, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, num_classes),
    )


def _transforms(train: bool):
    from torchvision import transforms

    base = [transforms.Resize((SIZE[1], SIZE[0]))]
    if train:
        base += [
            transforms.RandomResizedCrop((SIZE[1], SIZE[0]), scale=(0.7, 1.0), ratio=(0.8, 1.25)),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
            transforms.RandomAffine(degrees=8, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        ]
    base += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(base)


class _CardDataset:
    """极简 Dataset：按索引读图 -> transform。"""

    def __init__(self, paths, labels, train: bool):
        self.paths = list(paths)
        self.labels = list(labels)
        self.tf = _transforms(train)
        self.classes = sorted(set(labels))
        self._idx = {c: i for i, c in enumerate(self.classes)}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), self._idx[self.labels[i]]


def train(epochs: int = 60, batch: int = 16, lr: float = 1e-3, min_per_class: int = 1,
          val_ratio: float = 0.2, seed: int = 0, device: str | None = None,
          paths: list[Path] | None = None, labels: list[str] | None = None,
          onnx_path: Path | None = None, labels_path: Path | None = None) -> dict:
    """训练 CNN 并导出 ONNX。数据太少时用增强 + 类别权重，避免过拟合/偏类。"""
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, WeightedRandomSampler

    if paths is None or labels is None:
        paths, labels = collect_samples(min_per_class=min_per_class)
    if len(set(labels)) < 2:
        return {"ok": False, "detail": f"类别不足（{len(set(labels))}）；先采卡面"}
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    classes = sorted(set(labels))
    rng = np.random.default_rng(seed)
    # 按类分层切分：每类至少留 1 张训练（数据少时防止整类落到验证集）。
    tr_p: list[Path] = []
    tr_l: list[str] = []
    va_p: list[Path] = []
    va_l: list[str] = []
    for c in classes:
        idxs = [i for i, l in enumerate(labels) if l == c]
        idxs = list(rng.permutation(idxs))
        k = int(round(len(idxs) * val_ratio))
        k = min(k, len(idxs) - 1) if len(idxs) > 1 else 0
        for i in idxs[:k]:
            va_p.append(paths[i]); va_l.append(labels[i])
        for i in idxs[k:]:
            tr_p.append(paths[i]); tr_l.append(labels[i])

    tr_ds = _CardDataset(tr_p, tr_l, train=True)
    va_ds = _CardDataset(va_p, va_l, train=False)
    tr_ds.classes = classes
    tr_ds._idx = {c: i for i, c in enumerate(classes)}
    va_ds.classes = classes
    va_ds._idx = dict(tr_ds._idx)
    # 类别权重（逆频率）
    counts = np.array([tr_l.count(c) for c in classes], dtype=np.float64)
    weights = 1.0 / np.maximum(counts, 1.0)
    sample_w = [float(weights[tr_ds._idx[c]]) for c in tr_l]
    sampler = WeightedRandomSampler(sample_w, num_samples=len(tr_l), replacement=True)

    tr_loader = DataLoader(tr_ds, batch_size=min(batch, max(2, len(tr_ds))),
                           sampler=sampler, num_workers=0, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=32, num_workers=0)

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
            out = model(x)
            loss = lossf(out, y)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * x.size(0)
        sched.step()
        # 验证
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in va_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x).argmax(1)
                correct += int((pred == y).sum())
                total += x.size(0)
        acc = correct / max(1, total)
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == 1:
            print(f"[手牌CNN] epoch {ep}/{epochs} loss={tot / max(1, len(tr_l)):.4f} val_acc={acc:.3f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    export_onnx(model, classes, device, onnx_path, labels_path)
    return {"ok": True, "samples": len(paths), "classes": len(classes),
            "val_acc": round(float(best_acc), 3), "model": str(onnx_path or MODEL_ONNX)}


def collect_battle_samples(min_per_class: int = 1) -> tuple[list[Path], list[str]]:
    """只汇总**对战域**样本（``card_samples/<card>/battle*.png``），不掺卡组页模板。

    与 :func:`collect_samples` 的差别：后者混入卡组页模板会引入域差，对战识别会串类。
    """
    by_class: dict[str, list[Path]] = {}
    if SAMPLES_DIR.exists():
        for sub in sorted(SAMPLES_DIR.iterdir()):
            if not sub.is_dir() or sub.name.startswith("_"):
                continue
            for p in sorted(sub.glob("battle*.png")):
                by_class.setdefault(sub.name, []).append(p)
    paths: list[Path] = []
    labels: list[str] = []
    for name, ps in sorted(by_class.items()):
        if len(ps) < min_per_class:
            continue
        for p in ps:
            paths.append(p)
            labels.append(name)
    return paths, labels


def train_battle(epochs: int = 120, batch: int = 32, lr: float = 1e-3,
                 min_per_class: int = 1, val_ratio: float = 0.2, seed: int = 0,
                 device: str | None = None) -> dict:
    """训练**对战手牌专用**分类器（纯对战域样本）→ ``hand_battle.onnx``。"""
    paths, labels = collect_battle_samples(min_per_class=min_per_class)
    if len(set(labels)) < 2:
        return {"ok": False, "detail": f"对战样本类别不足（{len(set(labels))}）"}
    return train(epochs=epochs, batch=batch, lr=lr, val_ratio=val_ratio, seed=seed,
                 device=device, paths=paths, labels=labels,
                 onnx_path=BATTLE_ONNX, labels_path=BATTLE_LABELS)


def export_onnx(model, classes: list[str], device: str = "cpu",
                onnx_path: Path | None = None, labels_path: Path | None = None) -> None:
    """导出 ONNX + 类别名 sidecar（推理端据此把索引翻回卡名）。"""
    import torch

    onnx_path = Path(onnx_path or MODEL_ONNX)
    labels_path = Path(labels_path or LABELS_JSON)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model = model.to("cpu").eval()
    dummy = torch.randn(1, 3, SIZE[1], SIZE[0])
    tmp = onnx_path.with_name(onnx_path.name + ".tmp")
    torch.onnx.export(
        model, dummy, str(tmp),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    tmp.replace(onnx_path)
    labels_path.write_text(json.dumps(classes, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="手牌 CNN 分类器：训练 + 导出 ONNX")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--min-per-class", type=int, default=1)
    args = ap.parse_args()
    if args.train:
        print(train(epochs=args.epochs, batch=args.batch, min_per_class=args.min_per_class))
    else:
        print("用法：--train")


if __name__ == "__main__":
    main()

