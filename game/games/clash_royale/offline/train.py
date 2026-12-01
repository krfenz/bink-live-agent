"""离线策略训练（PyTorch）：DT / StARformer —— 参考 KataCR 的离线学习。

用法::

    python -m game.games.clash_royale.offline.train --arch dt --epochs 40 --n-step 16
    python -m game.games.clash_royale.offline.train --arch starformer --epochs 40

数据来自 ``memory/train/samples.jsonl``（对局中 :func:`..agent._collect_sample` 采集），
模型契约对齐 :mod:`..sar`（4 通道）。训练完权重存 ``memory/train/policy_torch.pt``，
**为历史遗留、不再用于对战**——对战由参考 StARformer（``policy_ref_torch.pt``，386 通道，
服务器训练）承担，见 :mod:`..policy_ref`。

训练要点（避免小样本过拟合）：
* **按 episode 切分 train/val**（不泄漏），只按 **val** 早停 + 选最优权重；
* ``select`` 类别极不平衡（0=不出牌 vs 1..4 槽位），用**逆频率类别权重**；
* 记录 val 指标，训练结束打印 best epoch。
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..sar import card_index, unit_index
from .data import EPISODES_DIR, SarSequenceDataset
from .model import ModelConfig, build_model

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUT = ROOT / "memory" / "train" / "policy_torch.pt"


class TorchDS(Dataset):
    """按索引子集取窗口（train/val 共用）。"""

    def __init__(self, base: SarSequenceDataset, indices: list[int] | None = None):
        self.base = base
        self.indices = list(range(len(base))) if indices is None else list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        d = self.base[self.indices[i]]
        return {
            "arena": torch.as_tensor(d["arena"], dtype=torch.long),
            "cards": torch.as_tensor(d["cards"], dtype=torch.long),
            "elixir": torch.as_tensor(d["elixir"], dtype=torch.long),
            "towers": torch.as_tensor(d["towers"], dtype=torch.float32),
            "select": torch.as_tensor(d["select"], dtype=torch.long),
            "pos": torch.as_tensor(d["pos"], dtype=torch.long),
            "rtg": torch.as_tensor(d["rtg"], dtype=torch.float32),
            "timestep": torch.as_tensor(d["timestep"], dtype=torch.long),
            "valid": torch.as_tensor(d["valid"], dtype=torch.bool),
            "label_valid": torch.as_tensor(d["label_valid"], dtype=torch.bool),
            "tgt_select": torch.as_tensor(d["tgt_select"], dtype=torch.long),
            "tgt_pos": torch.as_tensor(d["tgt_pos"], dtype=torch.long),
            "tgt_delay": torch.as_tensor(d["tgt_delay"], dtype=torch.long),
            "tgt_valid": torch.as_tensor(d["tgt_valid"], dtype=torch.bool),
        }


def _ce(logits, target, mask, weight=None):
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                           target.reshape(-1), reduction="none", weight=weight)
    m = mask.reshape(-1).float()
    return (loss * m).sum() / (m.sum() + 1e-6)


def _acc(logits, target, mask):
    pred = logits.argmax(-1)
    hit = ((pred == target) & mask).sum().item()
    return hit / (mask.sum().item() + 1e-6)


def _split_indices(base: SarSequenceDataset, val_ratio: float, seed: int):
    """按 episode 切分（同一局的窗口不跨 train/val）。"""
    n_ep = len(base.episodes)
    eps = list(range(n_ep))
    random.Random(seed).shuffle(eps)
    n_val = max(1, int(round(n_ep * val_ratio))) if n_ep > 1 else 0
    val_eps = set(eps[:n_val])
    tr = [i for i, (e, _) in enumerate(base.index) if e not in val_eps]
    va = [i for i, (e, _) in enumerate(base.index) if e in val_eps]
    return tr, va


def _select_weights(base: SarSequenceDataset, indices: list[int], n_select: int, device):
    """select 逆频率类别权重（缓解「不出牌」占多数）。"""
    counts = torch.zeros(n_select)
    for i in indices:
        d = base[i]
        for s, ok in zip(d["tgt_select"], d["label_valid"]):
            if ok:
                counts[int(s)] += 1
    w = torch.where(counts > 0, 1.0 / counts.clamp(min=1), torch.zeros_like(counts))
    if w.sum() > 0:
        w = w / w[w > 0].mean()
    return w.to(device)


@torch.no_grad()
def _evaluate(model, dl, device, cfg, w_select=None) -> dict:
    model.eval()
    agg, n = {}, 0
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model({"arena": batch["arena"], "cards": batch["cards"],
                     "elixir": batch["elixir"], "towers": batch["towers"]},
                    {"select": batch["select"], "pos": batch["pos"]},
                    batch["rtg"], batch["timestep"], valid=batch["valid"])
        mask = batch["valid"] & batch["tgt_valid"]
        loss = (_ce(out["select"], batch["tgt_select"], mask, w_select)
                + _ce(out["y"], batch["tgt_pos"][..., 0], mask)
                + _ce(out["x"], batch["tgt_pos"][..., 1], mask)
                + _ce(out["delay"], batch["tgt_delay"], mask))
        agg["loss"] = agg.get("loss", 0.0) + float(loss)
        agg["sel"] = agg.get("sel", 0.0) + _acc(out["select"], batch["tgt_select"], mask)
        agg["pos"] = agg.get("pos", 0.0) + (
            (_acc(out["y"], batch["tgt_pos"][..., 0], mask)
             + _acc(out["x"], batch["tgt_pos"][..., 1], mask)) / 2)
        agg["delay"] = agg.get("delay", 0.0) + _acc(out["delay"], batch["tgt_delay"], mask)
        n += 1
    return {k: v / max(1, n) for k, v in agg.items()}


def train(args) -> dict:
    torch.manual_seed(args.seed)
    base = SarSequenceDataset(args.samples, n_step=args.n_step, gap=args.gap, max_delay=args.max_delay)
    stats = base.stats()
    if len(base) == 0:
        return {"ok": False, "detail": "无样本（先对局采集 memory/train/samples.jsonl）"}
    if stats["labeled"] < args.min_labeled:
        return {"ok": False, "detail": f"可用标签太少：{stats['labeled']} < {args.min_labeled}"
                                       f"（先多采集 av=2 样本）"}
    if args.limit and len(base) > args.limit:
        base.index = base.index[: args.limit]

    tr_idx, va_idx = _split_indices(base, args.val_ratio, args.seed)
    tr_ds, va_ds = TorchDS(base, tr_idx), TorchDS(base, va_idx)
    # 出牌帧/临近出牌帧过采样（对齐参考的 WeightedRandomSampler）
    tr_w = [base.weights[i] for i in tr_idx] if getattr(base, "weights", None) else None
    if tr_w:
        from torch.utils.data import WeightedRandomSampler

        sampler = WeightedRandomSampler(tr_w, num_samples=len(tr_w), replacement=True)
        dl = DataLoader(tr_ds, batch_size=args.batch, sampler=sampler, drop_last=False,
                        num_workers=0)
    else:
        dl = DataLoader(tr_ds, batch_size=args.batch, shuffle=True, drop_last=False,
                        num_workers=0)
    vdl = DataLoader(va_ds, batch_size=args.batch, shuffle=False, drop_last=False, num_workers=0) \
        if va_idx else None

    cfg = ModelConfig(
        n_unit=len(unit_index()) or 1, n_cards=len(card_index()),
        n_embd=args.n_embd, n_head=args.n_head, n_block=args.n_block,
        n_step=args.n_step, max_timestep=args.max_timestep, max_delay=args.max_delay,
        arch=args.arch, n_inner=args.n_inner, dropout=args.dropout,
    )
    model = build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else \
        ("cpu" if args.device == "auto" else args.device)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = max(1, math.ceil(len(tr_ds) / args.batch)) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=args.lr * 0.1)
    w_select = _select_weights(base, tr_idx, cfg.n_select, device) if args.class_weight else None

    print(f"[训练] arch={cfg.arch} params={n_params:,} device={device} "
          f"episodes={stats['episodes']} steps={stats['steps']} labeled={stats['labeled']} "
          f"train_win={len(tr_ds)} val_win={len(va_ds)}")
    best = {"val": float("inf"), "state": None, "epoch": 0}
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, agg, n = time.time(), {}, 0
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(
                {"arena": batch["arena"], "cards": batch["cards"],
                 "elixir": batch["elixir"], "towers": batch["towers"]},
                {"select": batch["select"], "pos": batch["pos"]},
                batch["rtg"], batch["timestep"], valid=batch["valid"])
            mask = batch["valid"] & batch["tgt_valid"]
            loss = (_ce(out["select"], batch["tgt_select"], mask, w_select)
                    + _ce(out["y"], batch["tgt_pos"][..., 0], mask)
                    + _ce(out["x"], batch["tgt_pos"][..., 1], mask)
                    + _ce(out["delay"], batch["tgt_delay"], mask))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            agg["loss"] = agg.get("loss", 0.0) + float(loss.detach())
            agg["sel"] = agg.get("sel", 0.0) + _acc(out["select"], batch["tgt_select"], mask)
            agg["pos"] = agg.get("pos", 0.0) + (
                (_acc(out["y"], batch["tgt_pos"][..., 0], mask)
                 + _acc(out["x"], batch["tgt_pos"][..., 1], mask)) / 2)
            n += 1
        row = {f"tr_{k}": v / max(1, n) for k, v in agg.items()}
        if vdl is not None:
            v = _evaluate(model, vdl, device, cfg, w_select)
            row.update({f"va_{k}": val for k, val in v.items()})
            if v["loss"] < best["val"]:
                best = {"val": v["loss"], "state": copy.deepcopy(model.state_dict()),
                        "epoch": ep, "sel": v["sel"], "pos": v["pos"],
                        "delay": v.get("delay", -1.0)}
        else:
            if row["tr_loss"] < best["val"]:
                best = {"val": row["tr_loss"], "state": copy.deepcopy(model.state_dict()),
                        "epoch": ep, "sel": row["tr_sel"], "pos": row["tr_pos"]}
        row.update(epoch=ep, lr=opt.param_groups[0]["lr"], sec=round(time.time() - t0, 2))
        hist.append(row)
        msg = (f"[训练] epoch {ep}/{args.epochs} loss={row['tr_loss']:.4f} "
               f"select_acc={row['tr_sel']:.3f} pos_acc={row['tr_pos']:.3f}")
        if vdl is not None:
            msg += (f" | val_loss={row['va_loss']:.4f} val_sel={row['va_sel']:.3f} "
                    f"val_pos={row['va_pos']:.3f} val_delay={row.get('va_delay', -1):.3f}")
        print(msg + f" lr={row['lr']:.2e} {row['sec']}s")

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    print(f"[训练] 最优 epoch={best['epoch']} val_loss={best['val']:.4f} "
          f"(val_sel={best.get('sel', -1):.3f} val_pos={best.get('pos', -1):.3f} "
          f"val_delay={best.get('delay', -1):.3f})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "config": asdict(cfg),
        "n_unit": cfg.n_unit, "n_cards": cfg.n_cards,
        "card_index": card_index(), "unit_index": unit_index(),
        "stats": stats, "best_epoch": best["epoch"], "best_val_loss": best["val"],
        "history": hist,
    }, out)
    print(f"[训练] 已保存 {out}")
    return {"ok": True, "model": str(out), "params": n_params, "stats": stats,
            "best_epoch": best["epoch"], "val_loss": round(float(best["val"]), 4),
            "val_select_acc": round(float(best.get("sel", -1)), 3),
            "val_pos_acc": round(float(best.get("pos", -1)), 3),
            "val_delay_acc": round(float(best.get("delay", -1)), 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description="离线策略训练（DT / StARformer）")
    ap.add_argument("--samples", default=str(EPISODES_DIR))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--arch", choices=["dt", "starformer"], default="dt")
    ap.add_argument("--n-step", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--n-embd", type=int, default=192)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--n-block", type=int, default=4)
    ap.add_argument("--n-inner", type=int, default=2)
    ap.add_argument("--max-delay", type=int, default=20)
    ap.add_argument("--max-timestep", type=int, default=4096)
    ap.add_argument("--gap", type=float, default=8.0, help="切分 episode 的时间间隔（秒）")
    ap.add_argument("--val-ratio", type=float, default=0.2, help="按 episode 切验证集比例")
    ap.add_argument("--class-weight", action="store_true", default=True,
                    help="select 逆频率类别权重（默认开）")
    ap.add_argument("--no-class-weight", dest="class_weight", action="store_false")
    ap.add_argument("--min-labeled", type=int, default=50, help="可用标签下限，低于则拒训")
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 个窗口（冒烟测试）")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    print(train(ap.parse_args()))


if __name__ == "__main__":
    main()


