"""对战 SAR 特征契约（对齐 KataCR 的 ``build_feature``）。

对战架构严格按参考：``感知 -> 特征(State/Action/Reward) -> 策略``。本模块定义**特征契约**，
让「状态」与「动作」都是分辨率无关的结构化张量，策略/训练只认它，不碰像素。

State::

    {
      "arena":      int32 (32, 18, 4),   # [0]=单位类别索引, [1]=阵营(0我/1敌),
                                          # [2]=血量比*100, [3]=护盾比*100（未知=0）
      "arena_mask": bool  (32, 18),      # 该格是否有单位
      "cards":      int32 (5,),          # 4 手牌 + 1 下一张（卡牌索引，0=空/未知）
      "elixir":     int32,
      "towers":     float32 (6,),        # 国王/公主塔血量比（缺=-1）：
                                          #   my_king,my_left,my_right,en_king,en_left,en_right
    }

Action::

    {"select": int, "pos": (y, x), "delay": int}   # select: 0=不出牌, 1..4=手牌槽+1

``select`` 对齐参考的**槽位**语义（而非卡索引），并保留 ``delay``（未来动作延迟）。

> 与参考的差异：参考 arena 用 386 通道（含 bar 图像），bink 用 4 通道
> （类别/阵营/**血量比/护盾比** 标量）。语义等价、体积更小。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

GRID_H, GRID_W = 32, 18
N_BAR = 2                       # 每格血量 / 护盾两个标量通道
ARENA_CH = 2 + N_BAR            # cls, team, hp, shield
N_SELECT = 5                    # 0=不出牌, 1..4=手牌槽+1
EMPTY_CARD_INDEX = 0
MAX_DELAY = 8

#: 塔血字段顺序（与 StateV2 的 ``towers`` 键对应；缺省 -1）。
TOWER_KEYS = ("my_king", "my_left", "my_right", "en_king", "en_left", "en_right")
N_TOWERS = len(TOWER_KEYS)

#: 展平特征长度（``policy.featurize``）：arena + cards + elixir + towers。
FEAT_LEN = GRID_H * GRID_W * ARENA_CH + 5 + 1 + N_TOWERS

_card_index: dict[str, int] | None = None
_unit_index: dict[str, int] | None = None


def card_index() -> dict[str, int]:
    """卡名 -> 索引（0=空/未知，其后按卡图库排序）。"""
    global _card_index
    if _card_index is None:
        d = (Path(__file__).resolve().parent / "vision" / "crbot"
             / "assets" / "images" / "cards")
        names = sorted(p.stem for p in d.glob("*.jpg")) if d.exists() else []
        _card_index = {n: i + 1 for i, n in enumerate(names)}
    return _card_index


def unit_index() -> dict[str, int]:
    """单位名 -> 索引（0=未知，其后按 crbot 检测类别顺序）。

    **统一命名**：所有单位后端（crbot ONNX / 自训 YOLO）产出的名字都要经
    :func:`katacr_data.norm_unit` 规范化后落在这里，保证两套检测器互通。
    """
    global _unit_index
    if _unit_index is None:
        try:
            from . import katacr_data as _kd
            from .vision.crbot.constants import DETECTOR_UNITS

            _unit_index = {_kd.norm_unit(u.name): i + 1 for i, u in enumerate(DETECTOR_UNITS)}
        except Exception:
            _unit_index = {}
    return _unit_index


def _pct(v) -> int:
    """0~1 血量比 -> 0~100 整数（未知/无效 -> 0）。"""
    try:
        if v is None:
            return 0
        return int(round(max(0.0, min(1.0, float(v))) * 100))
    except Exception:
        return 0


def build_feature(state: dict, roles: dict | None = None) -> dict:
    """StateV2 -> SAR 状态张量（对齐 KataCR，含血量/护盾/塔血）。

    单位落格用 :class:`~.perceptron.utils.PositionFinder` **同格唯一化**（对齐参考），
    避免多个单位互相覆盖。
    """
    from .perceptron.utils import PositionFinder

    ci, ui = card_index(), unit_index()
    arena = np.zeros((GRID_H, GRID_W, ARENA_CH), np.int32)
    mask = np.zeros((GRID_H, GRID_W), np.bool_)
    finder = PositionFinder(GRID_H, GRID_W)

    for u in (state.get("units") or []):
        if not isinstance(u, dict):
            continue
        gx, gy = int(u.get("gx", -1)), int(u.get("gy", -1))
        if not (0 <= gx < GRID_W and 0 <= gy < GRID_H):
            continue
        gy, gx = finder.find_near_pos(gy, gx)
        arena[gy, gx, 0] = ui.get(u.get("card", ""), 0)
        arena[gy, gx, 1] = 0 if u.get("team") == "ally" else 1
        arena[gy, gx, 2] = _pct(u.get("hp"))
        arena[gy, gx, 3] = _pct(u.get("shield"))
        mask[gy, gx] = True

    hand = list(state.get("hand") or [])
    nxt = state.get("next_card")
    cards = [ci.get(c, EMPTY_CARD_INDEX) for c in hand[:4]]
    while len(cards) < 4:
        cards.append(EMPTY_CARD_INDEX)
    cards.append(ci.get(nxt, EMPTY_CARD_INDEX) if nxt else EMPTY_CARD_INDEX)

    try:
        elixir = int(round(float(state.get("elixir") or 0)))
    except Exception:
        elixir = 0

    tw = state.get("towers") or {}
    towers = np.full((N_TOWERS,), -1.0, np.float32)
    for i, k in enumerate(TOWER_KEYS):
        v = tw.get(k)
        if isinstance(v, (int, float)):
            towers[i] = float(v)

    return {
        "arena": arena,
        "arena_mask": mask,
        "cards": np.array(cards, np.int32),
        "elixir": np.int32(elixir),
        "towers": towers,
    }


#: 参考 386 通道 arena 的血条尺寸（24×8 灰度），与 KataCR dataset.BAR_SIZE 一致。
BAR_SIZE = (24, 8)
N_BAR_SIZE = BAR_SIZE[0] * BAR_SIZE[1]      # 192
ARENA_CH_REF = 2 + 2 * N_BAR_SIZE           # cls + bel + bar1 + bar2 = 386


def build_feature_ref(state: dict) -> dict:
    """StateV2 -> **参考原版** 386 通道状态张量（对齐 KataCR ``dataset.build_feature``）。

    arena(32,18,386) = ``cls(1) + bel(1) + bar1(192) + bar2(192)``，其中 bar 是
    **24×8 灰度血条图**（展平 192，值 0~255）。单位需带 ``bar1``/``bar2``（展平数组），
    缺则补 0。坐标同格唯一化对齐参考 ``PositionFinder``。

    **索引一律走训练侧词表**（``katacr_data.REF_UNIT_INDEX`` 155 序 /
    ``REF_CARD_INDEX`` 牌组局部 11 序），而不是 bink 自己的 ``unit_index()`` /
    ``card_index()``——服务器训出的权重是按前者编码的。

    逐项对齐参考 ``dataset.build_feature``（**错了就会掉到机会水平**）：

    * ``arena[..., 0]`` 单位类别：未知 = **-1**（模型里 ``clamp(0, n_unit)`` -> 0）；
    * ``arena[..., 1]`` 阵营：**我方 = -1，敌方 = 1**（不是 0/1）；
    * ``arena[..., 2:194]`` / ``[194:]``：24×8 灰度血条（各 192），**行优先 (h=8,w=24)**；
    * ``cards``：**(5,) = [next, card1..card4]**，即下一张在前、4 张手牌在后；
    * ``select``（动作侧）：``0`` = 不出牌，``1..4`` = 手牌槽（对应 ``cards[1..4]``）。
    """
    from . import katacr_data as _kd
    from .perceptron.utils import PositionFinder

    # int32（不是 int16）：模型里 ``cls`` 要进 ``nn.Embedding``，torch 的 embedding
    # 只接受 Long/Int，int16 会 RuntimeError。
    arena = np.zeros((GRID_H, GRID_W, ARENA_CH_REF), np.int32)
    mask = np.zeros((GRID_H, GRID_W), np.bool_)
    finder = PositionFinder(GRID_H, GRID_W)

    def _bar(v) -> np.ndarray:
        """血条 -> 展平 192（24×8 灰度，行优先）。

        已是 192 维（bink 感知直接给的 24×8 灰度）则直接用；否则按**参考的 cvt_bar**
        处理：``cv2.resize(bar, (24,8))`` 再 ``cv2.COLOR_RGB2GRAY``。**必须用 cv2**——
        参考就是这么转的，用 PIL/通道均值会得到不同的灰度值（血条是彩色，权重不同）。
        """
        if v is None:
            return np.zeros((N_BAR_SIZE,), np.int32)
        a = np.asarray(v)
        if a.size == N_BAR_SIZE:
            return np.clip(a.reshape(-1), 0, 255).astype(np.int32)
        try:
            import cv2

            if a.ndim == 2:
                a = np.stack([a] * 3, -1)
            a = np.ascontiguousarray(a.astype(np.uint8))
            g = cv2.cvtColor(cv2.resize(a, BAR_SIZE), cv2.COLOR_RGB2GRAY)
            return g.reshape(-1).astype(np.int32)
        except Exception:
            return np.zeros((N_BAR_SIZE,), np.int32)

    for u in (state.get("units") or []):
        if not isinstance(u, dict):
            continue
        gx, gy = int(u.get("gx", -1)), int(u.get("gy", -1))
        if not (0 <= gx < GRID_W and 0 <= gy < GRID_H):
            continue
        cls = _kd.ref_unit_index(u.get("card", ""))
        gy, gx = finder.find_near_pos(gy, gx)
        cell = arena[gy, gx]
        # 参考 build_feature 的编码（**必须一致**）：
        #   cls: 未知 = -1（模型里 clamp 到 0），不是"跳过"；
        #   bel: **我方 = -1**、敌方 = 1（不是 0/1！bel 直接当浮点通道喂进 CNN）。
        cell[0] = -1 if cls is None else cls
        cell[1] = -1 if u.get("team") == "ally" else 1
        cell[2:2 + N_BAR_SIZE] = _bar(u.get("bar1"))
        cell[2 + N_BAR_SIZE:] = _bar(u.get("bar2"))
        mask[gy, gx] = True

    hand = list(state.get("hand") or [])
    nxt = state.get("next_card")
    # 参考的顺序是 **[next, card1..card4]**（`state['cards']` 来自 cards_memory），
    # 不是 [card1..card4, next]——顺序会影响 global token 的拼接，必须对齐。
    cards = [_kd.ref_card_index(nxt)]
    for c in hand[:4]:
        cards.append(_kd.ref_card_index(c))
    while len(cards) < 5:
        cards.append(_kd.REF_EMPTY_CARD_INDEX)
    try:
        elixir = int(round(float(state.get("elixir") or 0)))
    except Exception:
        elixir = 0
    return {"arena": arena, "arena_mask": mask,
            "cards": np.array(cards, np.int32), "elixir": np.int32(elixir)}


def encode_action(card: str | None, gx: int, gy: int,
                  hand: list[str] | None = None, delay: int = 0) -> dict:
    """(卡名, 落点) -> 动作契约。``select`` 是**手牌槽+1**（0=不出牌）。

    ``hand`` 用于把卡名映射到槽位；给不出时退回槽 1。
    """
    if not card:
        return {"select": 0, "pos": (0, -1), "delay": 0}
    slot = 0
    if hand:
        try:
            slot = hand.index(card)
        except ValueError:
            slot = 0
    return {"select": int(slot) + 1, "pos": (int(gy), int(gx)), "delay": int(delay)}


def decode_action(action: dict, hand: list[str] | None = None) -> tuple[str, int, int, int]:
    """动作契约 -> (卡名, gx, gy, delay)；select=0 返回 ("", -1, -1, 0)。

    ``select`` 是槽位+1，故需要 ``hand`` 才能还原卡名。
    """
    sel = int(action.get("select", 0))
    delay = int(action.get("delay", 0) or 0)
    y, x = action.get("pos", (0, -1))
    if not sel:
        return "", -1, -1, 0
    slot = sel - 1
    card = ""
    if hand and 0 <= slot < len(hand):
        card = hand[slot] or ""
    return card, int(x), int(y), delay
