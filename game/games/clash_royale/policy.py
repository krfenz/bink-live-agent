"""对战策略：**统一走参考那一套**（感知 -> SAR 特征 -> 学习策略 -> 动作）。

对标 KataCR 的策略模型：

- :func:`build_policy` → :class:`policy_ref.RefTorchPolicy`：**参考原版 StARformer**
  （386 通道，``policy_ref_torch.pt``，由服务器训练 + ``offline/convert_flax`` 转换）；
  模型未就绪就**不出牌**（不退回规则）。
- :class:`TorchPolicy`：bink 简化版（4 通道，``policy_torch.pt``）——**历史遗留，不再用于对战**。
- :class:`RulePolicy`：**仅作采集引导**（``collect_battles`` 产样本用），不参与对战决策。

链路：
1. 采集：对局中把 ``(SAR 特征, 动作)`` 落盘到 ``memory/train/samples.jsonl``（:func:`collect`）；
2. 训练（服务器）：参考 JAX ``train.py`` + ``offline/convert_flax`` → ``policy_ref_torch.pt``；
3. 对战：:func:`build_policy` 只返回 :class:`policy_ref.RefTorchPolicy`。
"""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import numpy as np
from loguru import logger

from game.action_set import Command

from .sar import ARENA_CH, N_TOWERS, build_feature, card_index

ROOT = Path(__file__).resolve().parents[3]          # bink/
TRAIN_DIR = ROOT / "memory" / "train"
SAMPLES_PATH = TRAIN_DIR / "samples.jsonl"
MODEL_PATH = TRAIN_DIR / "policy.pkl"               # 旧行为克隆（已弃用，仅兼容引用）
TORCH_MODEL_PATH = TRAIN_DIR / "policy_torch.pt"    # DT / StARformer（offline/train.py 产出）

GRID_H, GRID_W = 32, 18


def featurize(s: dict) -> np.ndarray:
    """SAR 状态 -> 固定长度向量（给分类器）：arena + cards + elixir + towers。"""
    arena = np.asarray(s.get("arena"), dtype=np.float32).reshape(-1)
    cards = np.asarray(s.get("cards"), dtype=np.float32).reshape(-1)
    elixir = np.array([float(s.get("elixir", 0))], dtype=np.float32)
    towers = np.asarray(s.get("towers", np.full(N_TOWERS, -1.0)),
                        dtype=np.float32).reshape(-1)
    return np.concatenate([arena, cards, elixir, towers])


# ---------------------------------------------------------------------- 采集
def collect(sample: dict) -> None:
    """落一条训练样本 ``{x:[...], select, gy, gx}``。"""
    try:
        TRAIN_DIR.mkdir(parents=True, exist_ok=True)
        with SAMPLES_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[策略] 写样本失败：{e}")


# ---------------------------------------------------------------------- 策略
class RulePolicy:
    """规则策略（**仅作采集引导**，不参与对战决策）。"""

    def __init__(self, agent):
        self.agent = agent
        self.kind = "rule"

    @property
    def last_tactic(self):
        return getattr(self.agent, "last_tactic", "")

    @property
    def channel(self):
        return getattr(self.agent, "channel", None)

    def plan(self, state, **kwargs):
        return self.agent.plan(state, **kwargs)

    def close(self):
        return self.agent.close() if hasattr(self.agent, "close") else None


class TorchPolicy:
    """学习策略（DT / StARformer，PyTorch）：加载 ``offline/train.py`` 训练好的模型。

    维护最近 ``n_step`` 步上下文（状态 + 已出动作 + rtg + timestep），预测当前步的
    ``select``（手牌槽+1）与落点 ``pos``（网格 y/x）。**模型未就绪或异常时不出牌**，
    不退回规则（对战统一走参考那一套）。
    """

    def __init__(self, agent, model_path: Path = TORCH_MODEL_PATH):
        self.agent = agent
        self.kind = "none"
        self.model = None
        self.cfg = None
        self.n_step = 16
        self.device = "cpu"
        self._inv = {v: k for k, v in card_index().items()}
        self._hist: deque = deque(maxlen=self.n_step)
        self._t = 0
        try:
            path = Path(model_path)
            if path.exists():
                import torch

                from .offline.model import ModelConfig, build_model

                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                cfg = ModelConfig(**ckpt["config"])
                self.model = build_model(cfg)
                self.model.load_state_dict(ckpt["state_dict"])
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                self.model.to(self.device).eval()
                self.cfg = cfg
                self.n_step = int(cfg.n_step)
                self._hist = deque(maxlen=self.n_step)
                self.kind = "torch"
                logger.info(f"[策略-Torch] 已加载 {cfg.arch}（n_step={self.n_step}, {self.device}）")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[策略-Torch] 模型加载失败，不出牌：{e}")
            self.model = None
            self.kind = "none"

    @property
    def last_tactic(self):
        return getattr(self.agent, "last_tactic", "")

    @property
    def channel(self):
        return getattr(self.agent, "channel", None)

    def reset(self) -> None:
        self._hist.clear()
        self._t = 0

    # ------------------------------------------------------------------ 推理
    def _tensors(self):
        import torch

        T = self.n_step
        steps = [None] * max(0, T - len(self._hist)) + list(self._hist)
        arena = np.zeros((T, GRID_H, GRID_W, ARENA_CH), np.int64)
        cards = np.zeros((T, 5), np.int64)
        elixir = np.zeros((T,), np.int64)
        towers = np.full((T, N_TOWERS), -1.0, np.float32)
        sel = np.zeros((T,), np.int64)
        pos = np.zeros((T, 2), np.int64)
        rtg = np.zeros((T,), np.float32)
        tstep = np.zeros((T,), np.int64)
        valid = np.zeros((T,), bool)
        for i, st in enumerate(steps):
            if st is None:
                continue
            s, a = st["s"], st["a"]
            arena[i], cards[i], elixir[i] = s["arena"], s["cards"], s["elixir"]
            towers[i] = s.get("towers", towers[i])
            sel[i], pos[i] = a["select"], a["pos"]
            rtg[i], tstep[i], valid[i] = st["rtg"], st["t"], True
        dev = self.device
        s_t = {"arena": torch.as_tensor(arena, device=dev).unsqueeze(0),
               "cards": torch.as_tensor(cards, device=dev).unsqueeze(0),
               "elixir": torch.as_tensor(elixir, device=dev).unsqueeze(0),
               "towers": torch.as_tensor(towers, device=dev).unsqueeze(0)}
        a_t = {"select": torch.as_tensor(sel, device=dev).unsqueeze(0),
               "pos": torch.as_tensor(pos, device=dev).unsqueeze(0)}
        return (s_t, a_t, torch.as_tensor(rtg, device=dev).unsqueeze(0),
                torch.as_tensor(tstep, device=dev).unsqueeze(0),
                torch.as_tensor(valid, device=dev).unsqueeze(0))

    def plan(self, state, **kwargs):
        if self.model is None:
            return Command(action="wait")
        try:
            import torch

            raw = state.raw if hasattr(state, "raw") else state
            hand = list(raw.get("hand") or [])
            now = time.time()
            if (now - getattr(self.agent, "_last_call", 0.0)) < self.agent.min_interval:
                return None
            self.agent._last_call = now

            s = build_feature(raw)
            # 当前步先放占位动作（模型预测不看当步 action token）。
            self._hist.append({"s": s, "a": {"select": 0, "pos": [0, 0]},
                               "rtg": 0.0, "t": self._t})
            self._t += 1
            st, at, rtg, ts, valid = self._tensors()
            with torch.no_grad():
                out = self.model(st, at, rtg, ts, valid=valid)
                idx = int(valid.sum().item()) - 1
                sel = int(out["select"][0, idx].argmax())    # 0..4 槽位+1
                gy = int(out["y"][0, idx].argmax())
                gx = int(out["x"][0, idx].argmax())
            self._hist[-1]["a"] = {"select": sel, "pos": [gy, gx]}

            if not sel or sel - 1 >= len(hand):
                return Command(action="wait")
            slot = sel - 1
            card = hand[slot]
            if not card or card == "unknown":
                return Command(action="wait")
            params = {"card": card, "slot": slot,
                      "x": round((gx + 0.5) / GRID_W, 3),
                      "y": round((gy + 0.5) / GRID_H, 3), "tactic": "torch"}
            try:
                self.agent.belief.note_my_play(card)
            except Exception:
                pass
            logger.info(f"[策略-Torch] {card} @ grid({gx},{gy})")
            return Command(action="deploy", params=params)
        except Exception as e:  # noqa: BLE001
            logger.opt(exception=True).debug(f"[策略-Torch] 推理失败，不出牌：{e}")
            return Command(action="wait")

    def close(self):
        return self.agent.close() if hasattr(self.agent, "close") else None


def build_policy(agent):
    """对战策略：**只走参考架构**——参考原版 StARformer（``policy_ref_torch.pt``，386 通道）。

    bink 简化版 :class:`TorchPolicy`（4 通道，``policy_torch.pt``）为历史遗留，**不再用于对战**。
    参考模型未就绪时 ``kind='none'`` 且不出牌（**不退回规则/简化版**）。
    """
    from .policy_ref import RefTorchPolicy

    return RefTorchPolicy(agent)


def main() -> None:
    print("对战策略统一走参考：训练请用 offline.train（DT/StARformer）→ memory/train/policy_torch.pt；"
          "采集用 collect_battles。")


if __name__ == "__main__":
    main()
