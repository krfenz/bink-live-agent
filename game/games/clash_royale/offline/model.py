"""DT / StARformer（PyTorch 实现，对齐 KataCR 的离线策略）。

- :class:`DT` —— Decision Transformer：每步 4 个 token ``[action, reward, card+elixir, arena]``，
  因果注意力（含 KataCR 的特殊边：同一步的 ``card`` token 可看 ``arena`` token）；
  三个预测头：``select``（手牌槽/卡索引）、``pos``（网格 y/x）、``delay``。
- :class:`StARformer` —— 在 DT 之上加**每步内部**的 state 注意力（内层），再做外层因果注意力。

状态输入对齐 :mod:`..sar`：``arena(32,18,4)``（类别/阵营/血量/护盾）+ ``arena_mask`` +
``cards(5)`` + ``elixir`` + ``towers(6)``；动作对齐 :func:`..sar.encode_action`：
``{"select": 0..4 手牌槽+1, "pos": (gy, gx), "delay": int}``。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn

GRID_H, GRID_W = 32, 18
ARENA_CH = 4        # cls, team, hp, shield
N_SELECT = 5        # 0=不出牌, 1..4=手牌槽+1
N_TOWERS = 6        # my_king,my_left,my_right,en_king,en_left,en_right


@dataclass
class ModelConfig:
    n_unit: int = 97          # arena 通道 0 的单位类别数（sar.unit_index）
    n_cards: int = 139        # 卡牌索引数（sar.card_index，0=空）
    n_select: int = N_SELECT  # 动作槽位数（0..4）
    n_towers: int = N_TOWERS  # 塔血向量长度
    arena_ch: int = ARENA_CH  # arena 通道数
    n_embd: int = 192
    n_head: int = 6
    n_block: int = 4
    n_step: int = 16
    max_timestep: int = 4096
    max_delay: int = 8
    dropout: float = 0.1
    arch: str = "dt"          # dt | starformer
    n_inner: int = 2
    cnn_filters: int = 128
    n_elixir: int = 10
    meta: dict = field(default_factory=dict)


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.n_head, C // self.n_head) \
            .permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))     # (B, h, T, T)
        if attn_mask is not None:                                   # (T, T) bool, True=attend
            att = att.masked_fill(~attn_mask, -1e9)
        if key_padding_mask is not None:                            # (B, T) bool, True=valid
            att = att.masked_fill(~key_padding_mask[:, None, None, :], -1e9)
        att = self.drop(att.softmax(dim=-1))
        y = (att @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj(y)


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        x = x + self.attn(self.ln1(x), attn_mask, key_padding_mask)
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class ArenaEncoder(nn.Module):
    """arena(32,18,4) -> (B,T,n_embd)：类别/阵营嵌入 + 血量/护盾标量 + 小 CNN。"""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cls_emb = nn.Embedding(cfg.n_unit + 1, 8)
        self.bel_emb = nn.Embedding(2, 2)
        f = cfg.cnn_filters
        self.cnn = nn.Sequential(
            nn.Conv2d(12, f, 3, padding=1), nn.GELU(),
            nn.Conv2d(f, f, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(f, f, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 3)), nn.Flatten(),
        )
        self.proj = nn.Linear(f * 12, cfg.n_embd)

    def forward(self, arena, mask=None):
        B, T, H, W = arena.shape[:4]
        cls = arena[..., 0].clamp(0, self.cls_emb.num_embeddings - 1)
        bel = arena[..., 1].clamp(0, 1)
        emb = torch.cat([self.cls_emb(cls), self.bel_emb(bel)], dim=-1)   # (B,T,H,W,10)
        # 血量 / 护盾标量（0~100 -> 0~1）；通道不足时补 0。
        if arena.shape[-1] >= 4:
            hp = arena[..., 2].float().unsqueeze(-1) / 100.0
            shield = arena[..., 3].float().unsqueeze(-1) / 100.0
        else:
            hp = torch.zeros_like(cls, dtype=torch.float32).unsqueeze(-1)
            shield = torch.zeros_like(hp)
        x = torch.cat([emb, hp, shield], dim=-1)                          # (B,T,H,W,12)
        x = x.reshape(B * T, H, W, -1).permute(0, 3, 1, 2)                # (B*T,12,H,W)
        x = self.cnn(x)
        return self.proj(x).reshape(B, T, -1)


class DT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        ng = cfg.n_embd
        assert ng % 6 == 0, "n_embd 需能被 6 整除（5 张手牌 + 圣水 = 6 段）"
        self.arena_enc = ArenaEncoder(cfg)
        d6 = ng // 6
        self.card_emb = nn.Embedding(cfg.n_cards + 1, d6)
        self.elixir_emb = nn.Embedding(cfg.n_elixir + 1, d6)
        self.sel_emb = nn.Embedding(cfg.n_select, ng // 2)
        self.pos_emb = nn.Embedding(GRID_H * GRID_W, ng // 2)
        self.r_proj = nn.Linear(1, ng)
        self.tower_proj = nn.Linear(cfg.n_towers, ng)
        self.pos_time_emb = nn.Embedding(cfg.max_timestep + 1, ng)
        self.step_pos_emb = nn.Embedding(4 * cfg.n_step, ng)
        self.drop = nn.Dropout(cfg.dropout)
        self.inner = nn.ModuleList(
            [Block(ng, cfg.n_head, cfg.dropout) for _ in range(cfg.n_inner)]
        ) if cfg.arch == "starformer" else nn.ModuleList()
        self.blocks = nn.ModuleList(
            [Block(ng, cfg.n_head, cfg.dropout) for _ in range(cfg.n_block)])
        self.ln = nn.LayerNorm(ng)
        self.head_select = nn.Linear(ng, cfg.n_select, bias=False)
        self.head_y = nn.Linear(ng, GRID_H, bias=False)
        self.head_x = nn.Linear(ng, GRID_W, bias=False)
        self.head_delay = nn.Linear(ng, cfg.max_delay + 1, bias=False)
        self.register_buffer("_causal", self._make_mask(cfg.n_step), persistent=False)

    @staticmethod
    def _make_mask(n_step: int) -> torch.Tensor:
        # 标准 DT：token 顺序 [reward, card+elixir, arena, action]，纯因果。
        # 预测取自 arena token（在 action token 之前），故**看不到当步动作**，无泄漏。
        return torch.tril(torch.ones(4 * n_step, 4 * n_step, dtype=torch.bool))

    def _tokenize(self, s, a, rtg, timestep):
        cfg = self.cfg
        B, T = s["cards"].shape[:2]
        ng = cfg.n_embd
        arena_feat = self.arena_enc(s["arena"])                       # (B,T,ng)
        if "towers" in s:
            arena_feat = arena_feat + self.tower_proj(s["towers"].float())
        z_card = torch.cat([
            self.card_emb(s["cards"].clamp(0, cfg.n_cards)).reshape(B, T, -1),
            self.elixir_emb(s["elixir"].clamp(0, cfg.n_elixir)),
        ], dim=-1)                                                    # (B,T,ng)
        sel = self.sel_emb(a["select"].clamp(0, cfg.n_select - 1))    # (B,T,ng/2)
        idx = (a["pos"][..., 0].clamp(0, GRID_H - 1) * GRID_W
               + a["pos"][..., 1].clamp(0, GRID_W - 1))
        pos = self.pos_emb(idx)                                       # (B,T,ng/2)
        a_tok = torch.cat([sel, pos], dim=-1)
        r_tok = torch.tanh(self.r_proj(rtg.unsqueeze(-1)))
        # token 顺序：[reward, card+elixir, arena, action]（state 在 action 之前）。
        tokens = torch.stack([r_tok, z_card, arena_feat, a_tok], dim=2)   # (B,T,4,ng)
        x = tokens.reshape(B, 4 * T, ng)
        x = x + self.pos_time_emb(timestep.clamp(0, cfg.max_timestep)).repeat_interleave(4, 1)
        L = 4 * T
        x = x + self.step_pos_emb(torch.arange(L, device=x.device))[None]
        return self.drop(x), B, T

    def forward(self, s, a, rtg, timestep, valid=None):
        x, B, T = self._tokenize(s, a, rtg, timestep)
        key_pad = None
        if valid is not None:
            key_pad = valid.repeat_interleave(4, dim=1)               # (B,4T)
        if len(self.inner):
            xi = x.reshape(B * T, 4, self.cfg.n_embd)
            for blk in self.inner:
                xi = blk(xi)
            x = xi.reshape(B, 4 * T, self.cfg.n_embd)
        causal = self._causal[: 4 * T, : 4 * T]
        for blk in self.blocks:
            x = blk(x, causal, key_pad)
        x = self.ln(x).reshape(B, T, 4, self.cfg.n_embd)
        # 预测取自 arena token（index 2，位于 action token 之前，无泄漏）。
        state_tok = x[:, :, 2, :]
        return {
            "select": self.head_select(state_tok),
            "y": self.head_y(state_tok),
            "x": self.head_x(state_tok),
            "delay": self.head_delay(state_tok),
        }


class StARformer(DT):
    """StARformer = 内层（每步 state 注意力）+ 外层（DT 因果注意力）。"""

    def __init__(self, cfg: ModelConfig):
        cfg.arch = "starformer"
        if cfg.n_inner <= 0:
            cfg.n_inner = 2
        super().__init__(cfg)


def build_model(cfg: ModelConfig) -> DT:
    return StARformer(cfg) if cfg.arch == "starformer" else DT(cfg)
