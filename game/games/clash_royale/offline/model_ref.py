"""参考 StARformer 的 **PyTorch 忠实移植**（对齐 KataCR ``policy/offline/starformer.py``）。

与 bink 原 ``model.py``（简化 4 通道）不同，这里逐项对齐参考：

* **arena (32,18,386)** = cls(1) + bel(1) + bar1(192) + bar2(192)，bar 是 24×8 灰度血条图；
* **bar CNN**（filters[16,32,32], k[6,3,3], s[2,2,2]）逐格把血条压成 3 通道；
* **arena CNN**（filters[64,128,128]）→ Dense(n_embd_global)；
* **global token(2N)** = cards(5×ng/6)+elixir(ng/6) 与 arena_cnn；**local token(153/步)** = action(2)+state(150)+reward(1)；
* **StARBlock**：内层 local 注意力 + 外层 global 注意力（组内 3 token 全连 + 因果 mask）；
* 三个头：``select``(card token) / ``y``/``x``/``delay``(arena token)。

权重可后续由 :mod:`convert_flax` 从参考 flax checkpoint 转换。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

GRID_H, GRID_W = 32, 18
BAR_SIZE = (24, 8)          # (w, h)，与参考 dataset.BAR_SIZE 一致
BAR_RGB = False
N_BAR_SIZE = BAR_SIZE[0] * BAR_SIZE[1] * (3 if BAR_RGB else 1)   # 192


@dataclass
class RefConfig:
    n_unit: int = 155
    n_cards: int = 20
    n_elixir: int = 10
    n_step: int = 50
    max_timestep: int = 4096
    max_delay: int = 20
    pred_card_idx: bool = True
    # 网络
    n_embd_global: int = 192
    n_head_global: int = 8
    n_embd_local: int = 64
    n_head_local: int = 4
    n_block: int = 6
    patch_size: tuple = (2, 2)
    p_drop_embd: float = 0.1
    p_drop_resid: float = 0.1
    p_drop_attn: float = 0.1
    cnn_mode: str = "cnn_blocks"
    n_inner: int = 0            # 兼容字段（参考 StARformer 用 StARBlock，不用这个）
    meta: dict = field(default_factory=dict)


class SameConv2d(nn.Module):
    """JAX ``padding='SAME'`` 的 Conv2d（支持偶数核/不对称 padding）。"""

    def __init__(self, cin: int, cout: int, k: int, s: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, 0)
        self.k, self.s = k, s

    def forward(self, x):
        ih, iw = x.shape[-2:]
        oh, ow = math.ceil(ih / self.s), math.ceil(iw / self.s)
        ph = max((oh - 1) * self.s + self.k - ih, 0)
        pw = max((ow - 1) * self.s + self.k - iw, 0)
        x = F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))
        return self.conv(x)


class CNNBlock(nn.Module):
    """参考 ``CNNBlock``：``Conv(k,s, SAME) -> ReLU`` ×len(filters)。"""

    def __init__(self, filters, kernels, strides):
        super().__init__()
        layers = []
        cin = None
        for f, k, s in zip(filters, kernels, strides):
            layers.append((f, k, s))
        self.spec = layers

    def build(self, cin):
        mods = []
        for f, k, s in self.spec:
            mods += [SameConv2d(cin, f, k, s), nn.ReLU()]
            cin = f
        return nn.Sequential(*mods)


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, p_drop_attn, p_drop_resid):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        # 参考用**三个独立 Dense**（q/k/v），非融合——保持一致便于权重 1:1 转换。
        self.q_lin = nn.Linear(n_embd, n_embd)
        self.k_lin = nn.Linear(n_embd, n_embd)
        self.v_lin = nn.Linear(n_embd, n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.drop_attn = nn.Dropout(p_drop_attn)
        self.drop_resid = nn.Dropout(p_drop_resid)

    def forward(self, q, k=None, v=None, mask=None):
        if k is None:
            k = v = q
        elif v is None:
            v = k
        B, L, C = q.shape
        D = C // self.n_head

        def split(x):
            return x.reshape(B, -1, self.n_head, D).transpose(1, 2)

        qq = split(self.q_lin(q))
        kk = split(self.k_lin(k))
        vv = split(self.v_lin(v))
        att = (qq @ kk.transpose(-2, -1)) / math.sqrt(D)
        if mask is not None:
            m = mask
            if m.dim() == 2:
                m = m[None, None]
            elif m.dim() == 3:
                m = m[:, None]
            att = att.masked_fill(m == 0, -1e18)
        att = self.drop_attn(att.softmax(dim=-1))
        y = (att @ vv).transpose(1, 2).reshape(B, L, C)
        return self.drop_resid(self.proj(y))


class TransformerBlock(nn.Module):
    def __init__(self, n_embd, n_head, cfg: RefConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, cfg.p_drop_attn, cfg.p_drop_resid)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
                                 nn.Linear(4 * n_embd, n_embd))
        self.drop = nn.Dropout(cfg.p_drop_resid)

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask=mask)
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class StARBlock(nn.Module):
    def __init__(self, cfg: RefConfig):
        super().__init__()
        self.cfg = cfg
        self.local_block = TransformerBlock(cfg.n_embd_local, cfg.n_head_local, cfg)
        self.global_block = TransformerBlock(cfg.n_embd_global, cfg.n_head_global, cfg)
        self.zg_proj = nn.Linear(cfg.n_embd_local * 153, cfg.n_embd_global)

    def forward(self, xl, xg):
        cfg = self.cfg
        B, N, M, nl = xl.shape
        xl = self.local_block(xl.reshape(B * N, M, nl)).reshape(B, N, M, nl)
        zg = self.zg_proj(xl.reshape(B, N, 1, M * nl))                 # (B,N,1,ng)
        xg = xg.reshape(B, N, 2, cfg.n_embd_global)
        zg = torch.cat([zg, xg], -2).reshape(B, 3 * N, cfg.n_embd_global)
        N2 = 2 * N
        mask = torch.tril(torch.ones(N + N2, N + N2, dtype=torch.bool, device=zg.device))
        idx = torch.arange(N, device=zg.device) * 3
        mask[idx, idx + 1] = True
        mask[idx, idx + 2] = True
        mask[idx + 1, idx + 2] = True
        zg = self.global_block(zg, mask=mask)
        xg = zg.reshape(B, N, 3, cfg.n_embd_global)[:, :, 1:, :].reshape(B, N2, cfg.n_embd_global)
        return xl, xg


class StARformer(nn.Module):
    def __init__(self, cfg: RefConfig):
        super().__init__()
        self.cfg = cfg
        ng, nl = cfg.n_embd_global, cfg.n_embd_local
        assert ng % 6 == 0 and ng % cfg.n_head_global == 0 and nl % cfg.n_head_local == 0

        self.cls_emb = nn.Embedding(cfg.n_unit + 1, 8)
        # 参考对 bar1/bar2 **各建一个** CNNBlock（不共享）——务必两个。
        self.bar_cnn1 = CNNBlock([16, 32, 32], [6, 3, 3], [2, 2, 2]).build(1)
        self.bar_cnn2 = CNNBlock([16, 32, 32], [6, 3, 3], [2, 2, 2]).build(1)
        self.arena_cnn = CNNBlock([64, 128, 128], [6, 3, 3], [2, 2, 2]).build(15)
        self.arena_proj = nn.Linear(4 * 3 * 128, ng)

        self.pos_global = nn.Embedding(2 * cfg.n_step, ng)
        self.card_g = nn.Embedding(cfg.n_cards, ng // 6)
        self.elixir_g = nn.Embedding(cfg.n_elixir + 1, ng // 6)

        # local
        self.select_l = nn.Embedding(5 if cfg.pred_card_idx else cfg.n_cards, nl)
        self.pos_l = nn.Embedding(32 * 18 + 1, nl)
        self.card_l = nn.Embedding(cfg.n_cards, nl)
        self.elixir_l = nn.Embedding(cfg.n_elixir + 1, nl)
        self.img_embd = nn.Embedding(32 * 18 // 4, nl)
        self.arena_patch_proj = nn.Linear((cfg.patch_size[0] * cfg.patch_size[1]) * 15, nl)
        self.r_proj = nn.Linear(1, nl)
        self.time_embd = nn.Embedding(cfg.max_timestep + 1, nl)

        self.blocks = nn.ModuleList([StARBlock(cfg) for _ in range(cfg.n_block)])
        self.ln_final = nn.LayerNorm(ng)

        if cfg.pred_card_idx:
            self.head_select = nn.Linear(ng, 4, bias=False)
        else:
            self.head_select = nn.Linear(ng, cfg.n_cards, bias=False)
        self.head_y = nn.Linear(ng, 32, bias=False)
        self.head_x = nn.Linear(ng, 18, bias=False)
        self.head_delay = nn.Linear(ng, cfg.max_delay + 1, bias=False)

        # 参考里 pos_global / img_embd 初始化为 0
        nn.init.zeros_(self.pos_global.weight)
        nn.init.zeros_(self.img_embd.weight)

    def _arena_feat(self, arena, arena_mask):
        cfg = self.cfg
        B, N, H, W = arena.shape[:4]
        cls = arena[..., 0].clamp(0, cfg.n_unit).long()   # Embedding 只收 Long/Int
        bel = arena[..., 1].float().unsqueeze(-1)                       # (B,N,H,W,1)
        n = N_BAR_SIZE
        bar1 = arena[..., -2 * n:-n].reshape(B, N, H, W, BAR_SIZE[1], BAR_SIZE[0], 1)
        bar2 = arena[..., -n:].reshape(B, N, H, W, BAR_SIZE[1], BAR_SIZE[0], 1)
        bar1 = bar1.permute(0, 1, 2, 3, 6, 4, 5).reshape(B * N * H * W, 1, BAR_SIZE[1], BAR_SIZE[0]).float() / 255.
        bar2 = bar2.permute(0, 1, 2, 3, 6, 4, 5).reshape(B * N * H * W, 1, BAR_SIZE[1], BAR_SIZE[0]).float() / 255.
        b1 = self.bar_cnn1(bar1).mean(1)[:, 0, :].reshape(B, N, H, W, 3)  # 取 (h=0,w=0..2) -> 3
        b2 = self.bar_cnn2(bar2).mean(1)[:, 0, :].reshape(B, N, H, W, 3)
        e = self.cls_emb(cls)                                            # (B,N,H,W,8)
        arena = torch.cat([e, bel, b1, b2], -1)                          # (B,N,H,W,15)
        arena = arena * arena_mask.float().unsqueeze(-1)
        return arena                                                     # (B,N,H,W,15)

    def forward(self, s, a, r, timestep):
        cfg = self.cfg
        ng, nl = cfg.n_embd_global, cfg.n_embd_local
        B, N = s["cards"].shape[:2]
        H, W = GRID_H, GRID_W

        arena = self._arena_feat(s["arena"], s["arena_mask"])           # (B,N,H,W,15)

        # global tokens
        pos_g = self.pos_global(torch.arange(2 * N, device=arena.device))[None]
        cards_g = self.card_g(s["cards"].clamp(0, cfg.n_cards - 1)).reshape(B, N, -1)
        elixir_g = self.elixir_g(s["elixir"].clamp(0, cfg.n_elixir))
        z1 = torch.cat([cards_g, elixir_g], -1)                          # (B,N,ng)
        ar_cnn = self.arena_cnn(arena.reshape(B * N, H, W, 15).permute(0, 3, 1, 2))
        ar_cnn = ar_cnn.permute(0, 2, 3, 1).reshape(B, N, -1)   # (B,N,4,3,128) 对齐参考 flatten
        z2 = self.arena_proj(ar_cnn)
        xg = torch.cat([z1, z2], -1).reshape(B, 2 * N, ng) + pos_g

        # local tokens
        sel = a["select"]
        if cfg.pred_card_idx:
            sel_e = self.select_l(sel.clamp(0, 4)).reshape(B, N, 1, nl)
        else:
            sel_e = self.select_l(sel.clamp(0, cfg.n_cards - 1)).reshape(B, N, 1, nl)
        pos = a["pos"]
        pidx = (pos[..., 0].clamp(0, 31) * 18 + pos[..., 1].clamp(0, 17))
        pos_e = self.pos_l(pidx).reshape(B, N, 1, nl)
        a_tok = torch.cat([sel_e, pos_e], -2)                            # (B,N,2,nl)

        cards_l = self.card_l(s["cards"].clamp(0, cfg.n_cards - 1))      # (B,N,5,nl)
        elixir_l = self.elixir_l(s["elixir"].clamp(0, cfg.n_elixir)).reshape(B, N, 1, nl)
        p1, p2 = cfg.patch_size
        patch = arena.reshape(B, N, H // p1, p1, W // p2, p2, 15) \
            .permute(0, 1, 2, 4, 3, 5, 6).reshape(B, N, (H // p1) * (W // p2), p1 * p2 * 15)
        img_e = self.img_embd(torch.arange(patch.shape[2], device=arena.device))
        arena_l = self.arena_patch_proj(patch.float()) + img_e           # (B,N,P,nl)
        s_l = torch.cat([arena_l, cards_l, elixir_l], -2)                # (B,N,150,nl)

        r_l = torch.tanh(self.r_proj(r.unsqueeze(-1))).reshape(B, N, 1, nl)
        xl = torch.cat([a_tok, s_l, r_l], 2)                             # (B,N,153,nl)
        t_e = self.time_embd(timestep.clamp(0, cfg.max_timestep)).reshape(B, N, 1, nl)
        xl = xl + t_e

        xl = F.dropout(xl, cfg.p_drop_embd, self.training)
        xg = F.dropout(xg, cfg.p_drop_embd, self.training)
        for blk in self.blocks:
            xl, xg = blk(xl, xg)

        xg = self.ln_final(xg).reshape(B, N, 2, ng)
        card, ar = xg[..., 0, :], xg[..., 1, :]
        return {
            "select": self.head_select(card),
            "y": self.head_y(ar),
            "x": self.head_x(ar),
            "delay": self.head_delay(ar),
        }


def build_model_ref(cfg: RefConfig) -> StARformer:
    return StARformer(cfg)


__all__ = ["RefConfig", "StARformer", "build_model_ref", "N_BAR_SIZE", "BAR_SIZE"]
