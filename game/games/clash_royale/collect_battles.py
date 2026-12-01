"""连手机自主对战，采集策略训练样本（无 GUI）。

流程：加载 ``config.yaml`` → 构建 CR 控制器（感知/规则策略/adb 执行/自动开战）
→ 循环对局，每次出牌即写一条 ``av=2`` 样本到 ``memory/train/samples.jsonl``
→ 达到目标条数或超时退出。之后可用 ``offline.train`` 训练 DT/StARformer。

用法::

    python -m game.games.clash_royale.collect_battles --target 400 --max-minutes 90

注意：会真实操作手机（自动点「对战」打真实对局、出牌），请确认账号允许。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from loguru import logger

ROOT = Path(__file__).resolve().parents[3]      # bink/
SAMPLES = ROOT / "memory" / "train" / "samples.jsonl"


def count_av2(path: Path = SAMPLES) -> int:
    """统计样本文件里 ``av>=2``（槽位契约，可训练）的条数。"""
    if not path.exists():
        return 0
    n = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            if int(json.loads(line).get("av", 0) or 0) >= 2:
                n += 1
        except Exception:
            continue
    return n


def run(target: int = 400, max_minutes: float = 90.0, tick: float = 5.0) -> dict:
    from bot_config import load_bot_config
    from game.factory import build_controller

    cfg = load_bot_config("config.yaml")
    # 采集模式：开游戏、关吐槽（省 LLM/CPU）、确保真实执行 + 自动开战。
    cfg.game.enable = True
    cfg.game.commentary_enable = False
    cfg.game.dry_run = False
    cr = cfg.clash_royale
    cr.dry_run = False
    cr.executor = "adb"
    cr.state_source = "adb"
    cr.auto_battle = True
    cr.autonomy = True
    cr.collect_mode = True      # 用规则策略作「采集引导」产样本（不参与对战决策）

    before = count_av2()
    goal = before + max(1, int(target))
    logger.info(f"[采集] 起始 av=2 样本 {before}，目标 {goal}")

    controller = build_controller(cfg, None)
    # 采集模式：只走「自动开战 + 对局出牌」，关掉自学/探索/导航，避免抢占操作。
    controller.self_study = None
    controller.explorer = None
    controller.navigator = None
    controller.start()
    deadline = time.time() + max(0.1, float(max_minutes)) * 60
    try:
        while time.time() < deadline:
            time.sleep(max(1.0, float(tick)))
            got = count_av2()
            logger.info(f"[采集] av=2 {got}/{goal}  actions={controller.actions}  "
                        f"status={controller.status}")
            if got >= goal:
                break
    finally:
        controller.stop()
    after = count_av2()
    return {"ok": after > before, "before": before, "after": after,
            "added": after - before, "goal": goal}


def main() -> None:
    ap = argparse.ArgumentParser(description="自主对战采集策略样本")
    ap.add_argument("--target", type=int, default=400, help="本次新增 av=2 样本目标")
    ap.add_argument("--max-minutes", type=float, default=90.0)
    ap.add_argument("--tick", type=float, default=5.0)
    a = ap.parse_args()
    print(run(target=a.target, max_minutes=a.max_minutes, tick=a.tick))


if __name__ == "__main__":
    main()
