"""对战策略（**参考原版 StARformer**，PyTorch 移植）：``policy_ref_torch.pt``。

与 :mod:`policy` 的 ``TorchPolicy``（bink 简化 4 通道）并列；本策略用**参考 386 通道**
特征（``sar.build_feature_ref``）+ 移植模型（:mod:`offline.model_ref`），与参考逐项对齐。

权重由 ``offline.convert_flax`` 从参考 flax checkpoint 转换而来。模型缺失/异常**不出牌**。
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import numpy as np
from loguru import logger

from game.action_set import Command

from .sar import build_feature_ref

ROOT = Path(__file__).resolve().parents[3]
REF_MODEL_PATH = ROOT / "memory" / "train" / "policy_ref_torch.pt"
GRID_H, GRID_W = 32, 18

#: 对齐参考 ``policy/offline/eval.py``：RTG 起点 ``base_rtg=3``，每步 ``max(rtg-r, 1)``。
BASE_RTG = 3.0
#: 对齐参考 ``env/interact_env.py::step(max_delay=8)``：模型预测的 delay 超过它则**本步不出牌**。
MAX_DELAY_GATE = 8


def _card_cost(card: str) -> int | None:
    """卡牌圣水花费；查不到返回 None（调用方据此**跳过圣水门控**，避免误判）。"""
    try:
        from . import katacr_data as _kd

        c = _kd.cost(card)
        if c is not None:
            return c
    except Exception:  # noqa: BLE001
        pass
    try:
        from .constants import CARD_COSTS

        v = CARD_COSTS.get(card)
        return int(v) if v is not None else None
    except Exception:  # noqa: BLE001
        return None


class RefTorchPolicy:
    """参考 StARformer 策略（386 通道）。"""

    def __init__(self, agent, model_path: Path = REF_MODEL_PATH):
        self.agent = agent
        self.kind = "none"
        self.model = None
        self.cfg = None
        self.n_step = 50
        self.device = "cpu"
        self._hist: deque = deque(maxlen=self.n_step)
        self._last_action: dict = {"select": 0, "pos": [0, -1]}
        self._t = 0
        self._rtg = BASE_RTG          # 参考 eval 的 now_rtg（随奖励递减）
        self._t0 = time.time()        # timestep 用「本局已过秒数」（对齐参考 s['time']）
        try:
            path = Path(model_path)
            if path.exists():
                import torch

                from .offline.model_ref import RefConfig, StARformer

                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                cfg = RefConfig(**ckpt["config"])
                self.model = StARformer(cfg)
                self.model.load_state_dict(ckpt["state_dict"])
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                self.model.to(self.device).eval()
                self.cfg = cfg
                self.n_step = int(cfg.n_step)
                self._hist = deque(maxlen=self.n_step)
                self.kind = "torch_ref"
                logger.info(f"[策略-参考] 已加载 StARformer（n_step={self.n_step}, {self.device}）")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[策略-参考] 模型加载失败，不出牌：{e}")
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
        self._last_action = {"select": 0, "pos": [0, -1]}
        self._t = 0
        self._rtg = BASE_RTG
        self._t0 = time.time()

    def _tensors(self):
        import torch

        T = self.n_step
        steps = [None] * max(0, T - len(self._hist)) + list(self._hist)
        # int32：``cls`` 要进 ``nn.Embedding``（只收 Long/Int，int16 会报错）
        arena = np.zeros((T, GRID_H, GRID_W, 386), np.int32)
        mask = np.zeros((T, GRID_H, GRID_W), bool)
        cards = np.zeros((T, 5), np.int64)
        elixir = np.zeros((T,), np.int64)
        sel = np.zeros((T,), np.int64)
        pos = np.zeros((T, 2), np.int64)
        rtg = np.zeros((T,), np.float32)
        tstep = np.zeros((T,), np.int64)
        for i, st in enumerate(steps):
            if st is None:
                continue
            s = st["s"]                    # 特征挂在 "s" 下（见 plan 里的 _hist.append）
            arena[i] = s["arena"]
            mask[i] = s["arena_mask"]
            cards[i] = s["cards"]
            elixir[i] = s["elixir"]
            sel[i], pos[i] = st["a"]["select"], st["a"]["pos"]
            rtg[i], tstep[i] = st["rtg"], st["t"]
        dev = self.device
        s = {"arena": torch.as_tensor(arena, device=dev).unsqueeze(0),
             "arena_mask": torch.as_tensor(mask, device=dev).unsqueeze(0),
             "cards": torch.as_tensor(cards, device=dev).unsqueeze(0),
             "elixir": torch.as_tensor(elixir, device=dev).unsqueeze(0)}
        a = {"select": torch.as_tensor(sel, device=dev).unsqueeze(0),
             "pos": torch.as_tensor(pos, device=dev).unsqueeze(0)}
        return (s, a, torch.as_tensor(rtg, device=dev).unsqueeze(0),
                torch.as_tensor(tstep, device=dev).unsqueeze(0))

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

            # rtg / timestep 对齐参考 eval.py（而非恒 0 / 自增计数）。
            r = float(getattr(self.agent, "frame_reward", 0.0) or 0.0)
            self._rtg = max(self._rtg - r, 1.0)
            t_raw = raw.get("time") if isinstance(raw, dict) else None
            tstep = int(t_raw) if t_raw is not None else int(now - self._t0)

            feat = build_feature_ref(raw)
            # 动作 token 配**上一帧**做出的动作（对齐参考 eval.py 的
            # `_add_sart(s_t, a_taken_at_{t-1})`）；配当前帧会差一帧。
            self._hist.append({"s": feat, "a": self._last_action,
                               "rtg": self._rtg, "t": tstep})
            self._t += 1
            s, a, rtg, ts = self._tensors()
            with torch.no_grad():
                out = self.model(s, a, rtg, ts)
                sel = int(out["select"][0, -1].argmax()) + 1   # pred_card_idx: +1 -> 1..4
                gy = int(out["y"][0, -1].argmax())
                gx = int(out["x"][0, -1].argmax())
                delay = int(out["delay"][0, -1].argmax())      # 参考用它当出牌闸门

            # ---- 对齐参考 eval.py 的运行时门控 ----
            elixir = raw.get("elixir") if isinstance(raw, dict) else None
            elixir = 0 if elixir is None else int(round(float(elixir)))
            if not sel or sel > len(hand):
                sel = 0
            card = hand[sel - 1] if sel else ""
            if sel and (not card or card in ("unknown", "empty")):
                sel = 0
            if sel:
                c = _card_cost(card)
                if c is not None and c > elixir:       # 圣水不够 -> 跳过（select=0）
                    logger.info(f"[策略-参考] 圣水不足跳过 {card}({c}>{elixir})")
                    sel = 0
            if elixir >= 10:                            # 圣水满 -> 强制出牌（delay=0）
                delay = 0
            # 动作 token = 本帧「意图动作」（参考里无论是否执行都记录预测动作）
            self._last_action = {"select": sel, "pos": [gy, gx] if sel else [0, -1]}

            # delay 闸门：预测 delay > 8 则本步不出（参考 env.step(max_delay=8)）
            if not sel or delay > MAX_DELAY_GATE:
                return Command(action="wait")
            slot = sel - 1

            # ---- 语音教学 / 实时指挥覆盖（只叠加人的指令，不改参考的选牌本身）----
            lessons = getattr(self.agent, "lessons", None)
            if lessons is not None and card and lessons.is_hold(card):
                logger.info(f"[策略-参考] 经验：{card} 先留着，不出")
                return Command(action="wait")
            is_held = kwargs.get("is_held")
            if is_held is not None and card and is_held(card):
                logger.info(f"[策略-参考] {card} 被临时按住，不出")
                return Command(action="wait")
            x = (gx + 0.5) / GRID_W
            y = (gy + 0.5) / GRID_H
            if lessons is not None and card:
                x, y = lessons.position(card, (x, y))
            params = {"card": card, "slot": slot,
                      "x": round(float(x), 3),
                      "y": round(float(y), 3), "tactic": "starformer_ref"}
            try:
                self.agent.belief.note_my_play(card)
            except Exception:
                pass
            logger.info(f"[策略-参考] {card} @ grid({gx},{gy}) delay={delay}")
            return Command(action="deploy", params=params)
        except Exception as e:  # noqa: BLE001
            # 用 warning（不是 debug）：静默失败会让"策略永远 wait"看起来像正常行为。
            logger.opt(exception=True).warning(f"[策略-参考] 推理失败，不出牌：{e}")
            return Command(action="wait")

    def close(self):
        return self.agent.close() if hasattr(self.agent, "close") else None


__all__ = ["RefTorchPolicy", "REF_MODEL_PATH"]
