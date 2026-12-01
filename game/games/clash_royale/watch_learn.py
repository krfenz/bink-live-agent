"""看人打 → 逐帧采集离线强化学习数据（对齐 KataCR 的 replay→SAR 数据集）。

**只读**（不操作手机）：以固定节拍抓帧 → 感知出 ``StateV2`` → :class:`SARBuilder`
产出 ``(s, a, r)``，逐帧落盘成 **episode 文件** ``memory/train/episodes/<ep>.jsonl``。

* ``a`` = 由 :class:`ActionBuilder` 从**人的操作**反推（elixir 费用徽章 + 卡名 OCR + 手牌记忆）；
* ``r`` = :class:`RewardBuilder`（OCR 塔血）；
* 每条记录 ``av=3``（逐帧契约）；目标动作/延迟由 ``offline/data.py`` 在训练时推导。

用法::

    python -m game.games.clash_royale.watch_learn --minutes 30
    python -m game.games.clash_royale.watch_learn --minutes 30 --interval 0.3
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from loguru import logger

ROOT = Path(__file__).resolve().parents[3]           # bink/
EP_DIR = ROOT / "memory" / "train" / "episodes"


def _featurize(s: dict):
    from .policy import featurize

    return featurize(s).tolist()


def _build_perception(cfg):
    from .adb import AdbClient
    from .agent import _load_deck
    from .geometry import PERCEPTION_SIZE
    from .perception import AdbSource, Fusion, StreamSource, WindowSource, default_detectors

    cr = cfg.clash_royale
    dev = (cr.device_width, cr.device_height)
    adb = AdbClient(cr.adb_path, cr.serial)
    src = getattr(cr, "state_source", "adb")
    if src == "stream":
        source = StreamSource(adb=adb, device_size=dev, out_size=PERCEPTION_SIZE,
                              stream_scale=getattr(cr, "stream_scale", 0.5))
    elif src == "window":
        source = WindowSource(cr.window_title, out_size=PERCEPTION_SIZE, device_size=dev)
    else:
        source = AdbSource(adb=adb, out_size=PERCEPTION_SIZE, device_size=dev)
    deck = _load_deck()
    fusion = Fusion(default_detectors(
        hand_backend=getattr(cr, "hand_backend", "ncc"), crbot=True, deck=deck,
        unit_backend=getattr(cr, "unit_backend", "yolo")))
    fusion.warmup()
    return source, fusion, deck


def run(minutes: float = 30.0, interval: float = 0.3, out_dir: Path = EP_DIR,
        check: bool = False) -> dict:
    from bot_config import load_bot_config
    from .perceptron import SARBuilder

    cfg = load_bot_config("config.yaml")
    source, fusion, deck = _build_perception(cfg)
    sar = SARBuilder(deck)
    out_dir.mkdir(parents=True, exist_ok=True)

    session = int(time.time())
    ep = 0
    f = None
    frames = acts = 0
    reward_hits = 0
    deadline = time.time() + max(0.1, minutes) * 60
    logger.info(f"[看人打] 开始采集：{minutes} 分钟 @ {interval}s/帧 -> {out_dir}"
                + ("（自检模式：打印抓到的出牌/奖励）" if check else ""))
    try:
        while time.time() < deadline:
            frame = source.latest()
            if frame is None:
                time.sleep(interval)
                continue
            state = fusion.run(frame)
            screen = state.get("screen", "")
            if screen != "in_game":
                if f is not None:      # 一局结束
                    f.close()
                    logger.info(f"[看人打] 第 {ep} 局结束：{frames} 帧 / {acts} 次出牌 / "
                                f"{reward_hits} 次奖励")
                    f = None
                time.sleep(interval)
                continue
            if f is None:              # 新的一局
                ep += 1
                sar.reset()
                frames = acts = reward_hits = 0
                f = (out_dir / f"{session}-{ep}.jsonl").open("w", encoding="utf-8")
                logger.info(f"[看人打] 第 {ep} 局开始 -> {f.name}")
            r = sar.update(state, frame)
            s, a, _ = sar.get_sar()
            rec = {"x": _featurize(s), "select": int(a.get("select", 0)),
                   "gy": int(a["pos"][0]), "gx": int(a["pos"][1]),
                   "r": float(r), "ts": round(time.time(), 3),
                   "ep": f"{session}-{ep}", "av": 3}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            frames += 1
            if rec["select"]:
                acts += 1
                if check:
                    logger.info(f"[自检] 出牌 {a.get('card')} 槽{rec['select']} "
                                f"-> ({rec['gx']},{rec['gy']}) 费用徽章conf={a.get('conf')}")
            if abs(r) > 1e-9:
                reward_hits += 1
                if check:
                    logger.info(f"[自检] 奖励 {r:+.4f}（塔血 OCR/圣水溢出）")
            if check and frames % 50 == 0:
                logger.info(f"[自检] 第{ep}局 {frames} 帧：出牌{acts} 奖励{reward_hits} "
                            f"手牌={state.get('hand')} 圣水={state.get('elixir')} "
                            f"塔={state.get('towers')}")
            time.sleep(interval)
    finally:
        if f is not None:
            f.close()
    logger.info(f"[看人打] 采集结束：共 {ep} 局")
    return {"ok": ep > 0, "episodes": ep, "dir": str(out_dir)}


def main() -> None:
    ap = argparse.ArgumentParser(description="看人打：逐帧采集离线RL数据（只读，不操作手机）")
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--interval", type=float, default=0.3)
    ap.add_argument("--out", default=str(EP_DIR))
    ap.add_argument("--check", action="store_true", help="自检模式：打印抓到的出牌/奖励")
    a = ap.parse_args()
    print(run(minutes=a.minutes, interval=a.interval, out_dir=Path(a.out), check=a.check))


if __name__ == "__main__":
    main()
