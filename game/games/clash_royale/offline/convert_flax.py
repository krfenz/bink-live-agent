"""参考（KataCR，JAX/flax）StARformer 权重 -> **PyTorch** state_dict。

在**服务器**（有 JAX 的环境）上运行：

    # 0) 先 dump 出 flax 参数树（确认命名）
    python -m game.games.clash_royale.offline.convert_flax --ckpt <logs/Policy/xxx/ckpt> --dump
    # 1) 转换
    python -m game.games.clash_royale.offline.convert_flax --ckpt <ckpt> --out policy_ref_torch.pt

映射（flax -> torch）：
* Conv kernel ``(kh,kw,cin,cout)`` -> ``(cout,cin,kh,kw)``；
* Dense kernel ``(in,out)`` -> ``(out,in)``；
* Embed ``(vocab,dim)`` 同序；
* ``bias`` / ``LayerNorm`` 的 ``scale``+``bias`` 同序直搬（**bias 必须映射**：
  torch 侧 ``nn.Linear``/``nn.LayerNorm`` 默认带 bias，漏掉就会保留随机初始化）。

checkpoint 布局（参考 ``CheckpointManager``，``step_format_fixed_length=3``）::

    <ckpt>/001/{variables,config}
    <ckpt>/002/{variables,config}

故 ``--ckpt`` 传**含 step 目录的那一层**（``.../ckpt``），脚本取编号最大的 step。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _flatten(tree, prefix=""):
    out = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            out.update(_flatten(v, f"{prefix}/{k}" if prefix else str(k)))
    else:
        out[prefix] = np.asarray(tree)
    return out


def _conv_w(a):
    return np.transpose(a, (3, 2, 0, 1))       # (kh,kw,cin,cout)->(cout,cin,kh,kw)


def _dense_w(a):
    return a.T                                  # (in,out)->(out,in)


def _mapping(n_block: int, pred_card_idx: bool) -> dict:
    """torch_key -> (flax_path, transform)。命名按参考模块创建顺序推断。"""
    m: dict[str, tuple[str, object]] = {}
    m["cls_emb.weight"] = ("Embed_0/embedding", None)
    for i in range(3):
        m[f"bar_cnn1.{2 * i}.conv.weight"] = (f"CNNBlock_0/Conv_{i}/kernel", _conv_w)
        m[f"bar_cnn1.{2 * i}.conv.bias"] = (f"CNNBlock_0/Conv_{i}/bias", None)
        m[f"bar_cnn2.{2 * i}.conv.weight"] = (f"CNNBlock_1/Conv_{i}/kernel", _conv_w)
        m[f"bar_cnn2.{2 * i}.conv.bias"] = (f"CNNBlock_1/Conv_{i}/bias", None)
        m[f"arena_cnn.{2 * i}.conv.weight"] = (f"CNNBlock_2/Conv_{i}/kernel", _conv_w)
        m[f"arena_cnn.{2 * i}.conv.bias"] = (f"CNNBlock_2/Conv_{i}/bias", None)
    m["pos_global.weight"] = ("Embed_1/embedding", None)
    m["card_g.weight"] = ("Embed_2/embedding", None)
    m["elixir_g.weight"] = ("Embed_3/embedding", None)
    m["card_l.weight"] = ("Embed_4/embedding", None)
    m["select_l.weight"] = ("Embed_5/embedding", None)
    m["pos_l.weight"] = ("Embed_6/embedding", None)
    m["elixir_l.weight"] = ("Embed_7/embedding", None)
    m["img_embd.weight"] = ("Embed_8/embedding", None)
    m["time_embd.weight"] = ("Embed_9/embedding", None)
    m["arena_proj.weight"] = ("Dense_0/kernel", _dense_w)
    m["arena_proj.bias"] = ("Dense_0/bias", None)
    m["arena_patch_proj.weight"] = ("Dense_1/kernel", _dense_w)
    m["arena_patch_proj.bias"] = ("Dense_1/bias", None)
    m["r_proj.weight"] = ("Dense_2/kernel", _dense_w)
    m["r_proj.bias"] = ("Dense_2/bias", None)
    for i in range(n_block):
        p = f"StARBlock_{i}"
        for blk, sub in (("local_block", "TransformerBlock_0"),
                         ("global_block", "TransformerBlock_1")):
            m[f"blocks.{i}.{blk}.attn.q_lin.weight"] = (f"{p}/{sub}/CausalSelfAttention_0/Dense_0/kernel", _dense_w)
            m[f"blocks.{i}.{blk}.attn.q_lin.bias"] = (f"{p}/{sub}/CausalSelfAttention_0/Dense_0/bias", None)
            m[f"blocks.{i}.{blk}.attn.k_lin.weight"] = (f"{p}/{sub}/CausalSelfAttention_0/Dense_1/kernel", _dense_w)
            m[f"blocks.{i}.{blk}.attn.k_lin.bias"] = (f"{p}/{sub}/CausalSelfAttention_0/Dense_1/bias", None)
            m[f"blocks.{i}.{blk}.attn.v_lin.weight"] = (f"{p}/{sub}/CausalSelfAttention_0/Dense_2/kernel", _dense_w)
            m[f"blocks.{i}.{blk}.attn.v_lin.bias"] = (f"{p}/{sub}/CausalSelfAttention_0/Dense_2/bias", None)
            m[f"blocks.{i}.{blk}.attn.proj.weight"] = (f"{p}/{sub}/CausalSelfAttention_0/Dense_3/kernel", _dense_w)
            m[f"blocks.{i}.{blk}.attn.proj.bias"] = (f"{p}/{sub}/CausalSelfAttention_0/Dense_3/bias", None)
            m[f"blocks.{i}.{blk}.ln1.weight"] = (f"{p}/{sub}/LayerNorm_0/scale", None)
            m[f"blocks.{i}.{blk}.ln1.bias"] = (f"{p}/{sub}/LayerNorm_0/bias", None)
            m[f"blocks.{i}.{blk}.ln2.weight"] = (f"{p}/{sub}/LayerNorm_1/scale", None)
            m[f"blocks.{i}.{blk}.ln2.bias"] = (f"{p}/{sub}/LayerNorm_1/bias", None)
            m[f"blocks.{i}.{blk}.mlp.0.weight"] = (f"{p}/{sub}/Dense_0/kernel", _dense_w)
            m[f"blocks.{i}.{blk}.mlp.0.bias"] = (f"{p}/{sub}/Dense_0/bias", None)
            m[f"blocks.{i}.{blk}.mlp.2.weight"] = (f"{p}/{sub}/Dense_1/kernel", _dense_w)
            m[f"blocks.{i}.{blk}.mlp.2.bias"] = (f"{p}/{sub}/Dense_1/bias", None)
        m[f"blocks.{i}.zg_proj.weight"] = (f"{p}/Dense_0/kernel", _dense_w)
        m[f"blocks.{i}.zg_proj.bias"] = (f"{p}/Dense_0/bias", None)
    m["ln_final.weight"] = ("LayerNorm_0/scale", None)
    m["ln_final.bias"] = ("LayerNorm_0/bias", None)
    m["head_select.weight"] = ("Dense_3/kernel", _dense_w)
    m["head_y.weight"] = ("Dense_4/kernel", _dense_w)
    m["head_x.weight"] = ("Dense_5/kernel", _dense_w)
    m["head_delay.weight"] = ("Dense_6/kernel", _dense_w)
    return m


def _load_params(ckpt: Path):
    """读参考 ``CheckpointManager`` 存出的参数树。

    参考用 ``katacr.utils.ckpt_manager.CheckpointManager``（``step_format_fixed_length=3``）
    保存，布局是 ``<ckpt>/<step>/variables``（PyTree）+ ``<ckpt>/<step>/config``（json）。

    两个坑（实测踩过）：
    1. **目录名必须原样保留**（``002`` 而不是 ``2``）——早先 ``int()`` 再 ``str()`` 会丢零填充；
    2. orbax 要求**绝对路径**，且要读 ``variables`` 子目录，不能直接读 ``<step>``。
    """
    from orbax.checkpoint import PyTreeCheckpointer

    steps = sorted(p.name for p in ckpt.iterdir() if p.name.isdigit())
    if not steps:
        raise SystemExit(f"{ckpt} 下没有 step 目录（应形如 001/002/...）")
    variables = (ckpt / steps[-1] / "variables").resolve()
    if not variables.is_dir():
        raise SystemExit(f"找不到 {variables}（用 --dump 看结构）")
    print(f"restore from: {variables}")
    restored = PyTreeCheckpointer().restore(str(variables))
    if isinstance(restored, dict):
        params = restored.get("params")
    else:
        params = getattr(restored, "params", None)
    if params is None:
        raise SystemExit("checkpoint 里找不到 params（用 --dump 看结构）")
    return params


def dump(ckpt: Path) -> None:
    flat = _flatten(_load_params(ckpt))
    for k in sorted(flat):
        print(f"{k:72s} {tuple(flat[k].shape)}")


def convert(ckpt: Path, out: Path, cfg_kwargs: dict | None = None) -> dict:
    import torch

    from .model_ref import RefConfig, StARformer

    params = _load_params(ckpt)
    flat = _flatten(params)

    # 从 checkpoint 的 args 猜配置（拿不到就用默认）
    cfg_kwargs = dict(cfg_kwargs or {})
    n_step = cfg_kwargs.pop("n_step", None)
    model = None
    # n_step 只影响 pos_global 词表大小（2*N）——从 Embed_1 形状反推
    for k in flat:
        if k.endswith("Embed_1/embedding"):
            n_step = int(flat[k].shape[0]) // 2
            break
    if n_step:
        cfg_kwargs["n_step"] = n_step
    model = StARformer(RefConfig(**cfg_kwargs))
    sd = model.state_dict()

    mp = _mapping(RefConfig(**cfg_kwargs).n_block, cfg_kwargs.get("pred_card_idx", True))
    missing, used = [], set()
    for tkey, (fpath, tf) in mp.items():
        if fpath not in flat:
            missing.append(f"flax 缺 {fpath}（torch {tkey}）")
            continue
        if tkey not in sd:
            missing.append(f"torch 缺 {tkey}")
            continue
        a = tf(flat[fpath]) if tf else flat[fpath]
        t = torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)
        if tuple(t.shape) != tuple(sd[tkey].shape):
            missing.append(f"{tkey}: {tuple(t.shape)} != {tuple(sd[tkey].shape)}")
            continue
        sd[tkey] = t
        used.add(fpath)

    leftover = [k for k in flat if k not in used and flat[k].size > 1]
    print(f"mapped {len(used)} flax tensors; missing/err {len(missing)}; "
          f"leftover {len(leftover)}")
    for x in missing[:20]:
        print("  !", x)
    for x in leftover[:20]:
        print("  ~unused:", x, flat[x].shape)

    # **硬校验**：缺一项就意味着该权重保持随机初始化（模型能加载但结果是错的），
    # 宁可报错也不要存出一个"看起来成功"的坏模型。
    if missing:
        raise SystemExit(
            f"权重映射不完整：{len(missing)} 项缺失/形状不符（见上），拒绝保存 {out}")
    if leftover:
        print(f"  ! 警告：{len(leftover)} 个训练权重被丢弃（见上）")

    torch.save({"state_dict": sd, "config": vars(RefConfig(**cfg_kwargs)),
                "kind": "starformer_ref"}, out)
    print("saved:", out)
    return {"mapped": len(used), "missing": missing, "leftover": leftover}


def main() -> None:
    ap = argparse.ArgumentParser(description="参考 flax 权重 -> PyTorch")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="policy_ref_torch.pt")
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--n-unit", type=int, default=155)
    ap.add_argument("--n-cards", type=int, default=11)
    ap.add_argument("--n-block", type=int, default=6)
    ap.add_argument("--max-timestep", type=int, default=4096)
    ap.add_argument("--max-delay", type=int, default=20)
    a = ap.parse_args()
    ckpt = Path(a.ckpt)
    if a.dump:
        dump(ckpt)
        return
    print(convert(ckpt, Path(a.out), {
        "n_unit": a.n_unit, "n_cards": a.n_cards, "n_block": a.n_block,
        "max_timestep": a.max_timestep, "max_delay": a.max_delay, "pred_card_idx": True,
    }))


if __name__ == "__main__":
    main()
