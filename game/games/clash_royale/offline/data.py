"""离线对战数据集（对齐 :mod:`..sar` 契约；**逐帧 + 未来目标动作**）。

数据来源（按优先级）：

1. **逐帧 episode**（``memory/train/episodes/*.jsonl``，``av=3``，``watch_learn`` 采）：
   每帧一条 ``(state, action, reward)``；训练时推导 **return-to-go** 与
   **未来最近出牌（target action）+ delay**（对齐 KataCR ``dataset.py``）。
2. 旧 ``memory/train/samples.jsonl``（``av=2``，仅出牌帧）——兼容保留。

样本格式::

    {"x": [arena + cards(5) + elixir(1) + towers(6)], "select": int, "gy": int, "gx": int,
     "r": float, "ts": float, "ep": str, "av": 3}

``select``：0=不出牌，1..4=手牌槽+1（槽位契约）。``delay`` 由数据集推导（未来出牌间隔）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

GRID_H, GRID_W = 32, 18
ARENA_CH = 4
ARENA = GRID_H * GRID_W * ARENA_CH       # 2304
N_CARDS_SLOT = 5
N_TOWERS = 6
FEAT_LEN = ARENA + N_CARDS_SLOT + 1 + N_TOWERS       # 2316
LEGACY_ARENA = GRID_H * GRID_W * 2       # 1152
LEGACY_FEAT = LEGACY_ARENA + N_CARDS_SLOT + 1        # 1158
ACTION_VERSION = 2                        # >=2 为槽位契约

ROOT = Path(__file__).resolve().parents[4]     # bink/
DEFAULT_SAMPLES = ROOT / "memory" / "train" / "samples.jsonl"
EPISODES_DIR = ROOT / "memory" / "train" / "episodes"


def parse_x(x) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """展平特征 -> (arena(32,18,4), mask(32,18), cards(5,), elixir, towers(6,))。

    兼容旧 2 通道格式（血量/护盾补 0，塔血补 -1）。
    """
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    arena = np.zeros((GRID_H, GRID_W, ARENA_CH), np.int16)
    cards = np.zeros((N_CARDS_SLOT,), np.int64)
    elixir = 0
    towers = np.full((N_TOWERS,), -1.0, np.float32)
    if arr.shape[0] >= FEAT_LEN:
        arena = arr[:ARENA].reshape(GRID_H, GRID_W, ARENA_CH).astype(np.int64)
        cards = arr[ARENA:ARENA + N_CARDS_SLOT].astype(np.int64)
        elixir = int(round(float(arr[ARENA + N_CARDS_SLOT])))
        towers = arr[ARENA + N_CARDS_SLOT + 1:ARENA + N_CARDS_SLOT + 1 + N_TOWERS].astype(np.float32)
    elif arr.shape[0] >= LEGACY_FEAT:
        a2 = arr[:LEGACY_ARENA].reshape(GRID_H, GRID_W, 2).astype(np.int64)
        arena[..., :2] = a2
        cards = arr[LEGACY_ARENA:LEGACY_ARENA + N_CARDS_SLOT].astype(np.int64)
        elixir = int(round(float(arr[LEGACY_ARENA + N_CARDS_SLOT])))
    mask = arena[..., 0] != 0
    return arena, mask, cards, elixir, towers


def load_samples(path: str | Path = DEFAULT_SAMPLES) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out: list[dict] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
            if isinstance(r, dict) and r.get("x"):
                out.append(r)
        except Exception:
            continue
    return out


def load_episode_arrays(path: str | Path | None = None) -> list[dict]:
    """读**紧凑** episode（``*.npz``，每局一个，内含已解析好的数组）——内存友好。

    与 :func:`load_episodes`（JSONL，Python 对象，重）相比，这里直接是 numpy 数组，
    266k 帧只需 ~1.2GB。
    """
    d = Path(path or EPISODES_DIR)
    eps: list[dict] = []
    if not d.exists():
        return eps
    for p in sorted(d.glob("*.npz")):
        try:
            z = np.load(p)
            arr = {k: z[k] for k in z.files}
            if arr.get("select") is not None and len(arr["select"]) >= 2:
                eps.append(arr)
        except Exception:
            continue
    return eps


def load_episodes(path: str | Path | None = None) -> list[list[dict]]:
    """逐帧 episode（``episodes/*.jsonl``，一文件一局）。没有则回退旧样本切分。"""
    d = Path(path or EPISODES_DIR)
    eps: list[list[dict]] = []
    if d.exists():
        for p in sorted(d.glob("*.jsonl")):
            rows: list[dict] = []
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    if isinstance(r, dict) and r.get("x"):
                        rows.append(r)
                except Exception:
                    continue
            if len(rows) >= 2:
                eps.append(rows)
    if eps:
        return eps
    return build_episodes(load_samples())


def build_episodes(samples: list[dict], gap: float = 8.0) -> list[list[dict]]:
    """（兼容）按 ``ep`` / ``done`` / 时间间隔切分旧样本。"""
    if not samples:
        return []
    if any("ep" in s for s in samples):
        eps: list[list[dict]] = []
        cur: list[dict] = []
        key = object()
        for r in samples:
            k = r.get("ep")
            if k != key and cur:
                eps.append(cur)
                cur = []
            key = k
            cur.append(r)
        if cur:
            eps.append(cur)
        return [e for e in eps if e]
    eps = [[]]
    prev_ts = None
    for r in samples:
        ts = r.get("ts")
        new = False
        if eps[-1] and r.get("done"):
            new = True
        if ts is not None and prev_ts is not None and (float(ts) - float(prev_ts)) > gap:
            new = True
        if new:
            eps.append([])
        eps[-1].append(r)
        prev_ts = ts if ts is not None else prev_ts
    return [e for e in eps if e]


def _episode_arrays(ep: list[dict], max_delay: int) -> dict:
    """一条 episode -> 逐步数组（含 rtg / 未来目标动作 / 延迟 / 有效性）。"""
    L = len(ep)
    arena = np.zeros((L, GRID_H, GRID_W, ARENA_CH), np.int16)
    mask = np.zeros((L, GRID_H, GRID_W), bool)
    cards = np.zeros((L, N_CARDS_SLOT), np.int64)
    elixir = np.zeros((L,), np.int64)
    towers = np.full((L, N_TOWERS), -1.0, np.float32)
    select = np.zeros((L,), np.int64)
    pos = np.zeros((L, 2), np.int64)
    rewards = np.zeros((L,), np.float32)
    label_valid = np.zeros((L,), bool)
    for i, r in enumerate(ep):
        a, m, c, e, tw = parse_x(r["x"])
        arena[i], mask[i], cards[i], elixir[i], towers[i] = a, m, c, e, tw
        raw_sel = int(r.get("select", 0))
        av = int(r.get("av", 1))
        if av >= ACTION_VERSION or raw_sel <= 4:
            select[i] = max(0, min(4, raw_sel))
            label_valid[i] = True
        else:
            select[i] = 0
            label_valid[i] = False
        pos[i, 0] = max(0, min(GRID_H - 1, int(r.get("gy", 0))))
        pos[i, 1] = max(0, min(GRID_W - 1, int(r.get("gx", 0))))
        rewards[i] = float(r.get("r", 0.0) or 0.0)
    # return-to-go（逐帧倒推，对齐参考）
    rtg = np.cumsum(rewards[::-1])[::-1].astype(np.float32)
    timestep = np.arange(L, dtype=np.int64)
    # 目标动作 = **未来最近一次出牌** + delay（对齐参考）
    tgt_select = np.zeros((L,), np.int64)
    tgt_pos = np.zeros((L, 2), np.int64)
    tgt_delay = np.full((L,), max_delay, np.int64)   # 占位（<=max_delay，避免越界）
    tgt_has = np.zeros((L,), bool)
    last_sel, last_pos, last_frame = 0, (0, 0), -1
    for i in range(L - 1, -1, -1):
        if label_valid[i] and select[i] > 0:
            last_sel, last_pos, last_frame = int(select[i]), (int(pos[i, 0]), int(pos[i, 1])), i
        if last_frame >= 0:
            tgt_select[i] = last_sel
            tgt_pos[i, 0], tgt_pos[i, 1] = last_pos
            d = last_frame - i
            if d <= max_delay:
                tgt_delay[i] = d
                tgt_has[i] = True
    tgt_valid = tgt_has & label_valid
    return {
        "arena": arena, "mask": mask, "cards": cards, "elixir": elixir, "towers": towers,
        "select": select, "pos": pos, "rtg": rtg, "timestep": timestep,
        "label_valid": label_valid, "tgt_select": tgt_select, "tgt_pos": tgt_pos,
        "tgt_delay": tgt_delay, "tgt_valid": tgt_valid,
    }


class SarSequenceDataset:
    """滑窗切出定长序列；不足 ``n_step`` 的在**前面**补零（``valid`` 标记有效步）。"""

    def __init__(self, samples=None, n_step: int = 50, gap: float = 8.0,
                 max_timestep: int = 4096, max_delay: int = 20):
        arrs: list[dict] | None = None
        if samples is None:
            arrs = load_episode_arrays() or None
            eps = [] if arrs else load_episodes()
        elif isinstance(samples, (str, Path)) and Path(samples).is_dir():
            arrs = load_episode_arrays(samples) or None
            eps = [] if arrs else load_episodes(samples)
        elif isinstance(samples, (str, Path)):
            eps = build_episodes(load_samples(samples), gap)
        elif isinstance(samples, list) and samples and isinstance(samples[0], list):
            eps = samples
        else:
            eps = build_episodes(samples, gap)
        self.episodes = arrs if arrs else [_episode_arrays(e, max_delay) for e in eps]
        self.n_step = max(1, int(n_step))
        self.max_timestep = int(max_timestep)
        self.max_delay = int(max_delay)
        self.index: list[tuple[int, int]] = []       # (ep, end_idx)
        self.weights: list[float] = []
        for ei, arr in enumerate(self.episodes):
            for e in range(len(arr["select"])):
                self.index.append((ei, e))
                d = int(arr["tgt_delay"][e])
                # 出牌帧/临近出牌帧过采样（对齐参考的 sample_weights）
                w = 1.0 + (4.0 if arr["select"][e] > 0 else 0.0) + 3.0 / (1.0 + d)
                self.weights.append(w)

    def __len__(self) -> int:
        return len(self.index)

    def _window(self, arr: dict, end: int) -> dict:
        T = self.n_step
        start = max(0, end - T + 1)
        idx = np.arange(start, end + 1)
        pad = T - len(idx)
        out: dict = {}
        for k in ("arena", "mask", "cards", "elixir", "towers", "select", "pos",
                  "rtg", "timestep", "label_valid", "tgt_select", "tgt_pos",
                  "tgt_delay", "tgt_valid"):
            v = arr[k][idx]
            if pad:
                fill = np.zeros((pad,) + v.shape[1:], v.dtype)
                if k == "towers":
                    fill = np.full((pad,) + v.shape[1:], -1.0, v.dtype)
                v = np.concatenate([fill, v], 0)
            out[k] = v
        valid = np.zeros((T,), bool)
        valid[pad:] = True
        out["valid"] = valid
        out["delay"] = out["tgt_delay"]        # 兼容旧键
        return out

    def __getitem__(self, i: int) -> dict:
        ei, end = self.index[i]
        return self._window(self.episodes[ei], end)

    # ------------------------------------------------------------------ 便捷
    def stats(self) -> dict:
        n = sum(len(a["select"]) for a in self.episodes)
        labeled = sum(int(a["tgt_valid"].sum()) for a in self.episodes)
        acts = sum(int((a["select"] > 0).sum()) for a in self.episodes)
        return {"episodes": len(self.episodes), "steps": n,
                "labeled": labeled, "actions": acts, "windows": len(self.index)}
