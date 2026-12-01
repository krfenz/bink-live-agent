"""YOLO 自学习：采集对局帧 + 自动打标（弱监督）。

流程（都在 bink 内、都写 G 盘）：

1. 抓对局帧，存到 ``game/io/yolo/images/``；
2. 用 crbot 的单位模型当「老师」自动出框 → 转成 YOLO 标签，存 ``game/io/yolo/labels/``；
3. 人工抽查修正（可选）；
4. ``train.py`` 用 ultralytics 训练 → 得到当前版本的 YOLO 权重，替换老师。

用法::

    python -m game.games.clash_royale.vision.yolo.collect --n 200 --interval 1.0
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from PIL import Image
from loguru import logger

ROOT = Path(__file__).resolve().parents[5]  # bink/
OUT = ROOT / "game" / "io" / "yolo"
SCREENSHOT_SIZE = (368, 652)


def _teacher_labels(img: Image.Image) -> list[tuple[int, float, float, float, float]]:
    """用 crbot 单位模型当老师，输出 YOLO 格式标签 (cls, cx, cy, w, h)。"""
    from ..crbot.constants import MODELS_DIR
    from ..crbot.detectors.unit_detector import UnitDetector

    ud = UnitDetector(os.path.join(MODELS_DIR, "units_M_480x352.onnx"), [])
    allies, enemies = ud.run(img)
    w, h = img.size
    labels = []
    for det in allies + enemies:
        unit = det.unit
        # crbot 的 class 序号 = DETECTOR_UNITS 里的下标
        from ..crbot.constants import DETECTOR_UNITS

        try:
            cls = [u.name for u in DETECTOR_UNITS].index(unit.name)
        except ValueError:
            continue
        l, t, r, b = det.position.bbox
        cx, cy = (l + r) / 2 / w, (t + b) / 2 / h
        bw, bh = (r - l) / w, (b - t) / h
        labels.append((cls, cx, cy, bw, bh))
    return labels


def collect(n: int = 100, interval: float = 1.0, source: str = "adb") -> None:
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)

    if source == "adb":
        from ...adb import AdbClient

        grab = lambda: AdbClient().screencap()  # noqa: E731
    else:
        from ..capture import WindowCapture

        cap = WindowCapture("Phone-", (1080, 2400))
        grab = cap.capture  # noqa: E731

    saved = 0
    while saved < n:
        frame = grab()
        if frame is None:
            time.sleep(interval)
            continue
        img = Image.fromarray(frame).resize(SCREENSHOT_SIZE, Image.BILINEAR)
        ts = int(time.time() * 1000)
        img.save(OUT / "images" / f"{ts}.png")
        labels = _teacher_labels(img)
        with (OUT / "labels" / f"{ts}.txt").open("w", encoding="utf-8") as f:
            for cls, cx, cy, bw, bh in labels:
                f.write(f"{cls} {cx:.5f} {cy:.5f} {bw:.5f} {bh:.5f}\n")
        saved += 1
        logger.info(f"[YOLO采集] {saved}/{n}  {len(labels)} 个框 -> {OUT}")
        time.sleep(interval)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="采集帧数")
    ap.add_argument("--interval", type=float, default=1.0, help="间隔秒数")
    ap.add_argument("--source", default="adb", choices=["adb", "window"])
    a = ap.parse_args()
    collect(a.n, a.interval, a.source)


if __name__ == "__main__":
    main()
