"""把 KataCR 的 **part2 真实对局帧**转成标准 ultralytics YOLO 数据集。

参考 KataCR 的做法（``build_dataset/label_builder.py``）：每帧标签为
``cls cx cy w h bel 0 0 0 0 0 0``（``bel`` = 阵营 0/1）。本脚本把它转成标准 YOLO 的
``cls cx cy w h``，**把阵营折进类别**（``cls*2 + bel``），于是标准 ultralytics 即可训练，
无需像参考那样魔改源码。

* 源（按顺序找第一个存在的，均在**工作区内**）：
  1. ``referrence/KataCR-master/Clash-Royale-Detection-Dataset-master/images/part2``
  2. ``game/io/datasets/Clash-Royale-Detection-Dataset/images/part2``（旧副本）
  3. 环境变量 ``CR_PART2_DIR`` 指定
* 出：``game/io/datasets/cr_yolo/{images,labels}/{train,val}/`` + ``data.yaml``
* 图片用**硬链接**（同盘，不额外占空间）。

用法::

    python -m game.games.clash_royale.vision.yolo.prepare_part2
"""

from __future__ import annotations

import os
from pathlib import Path

from loguru import logger

ROOT = Path(__file__).resolve().parents[5]          # bink/
WORKSPACE = ROOT.parent                             # 仓库根（工作区）
DATA = ROOT / "game" / "io" / "datasets"
OUT = DATA / "cr_yolo"

#: part2 候选源（全部在工作区内；外部数据只读，不复制到其它盘）。
SRC_CANDIDATES = [
    WORKSPACE / "referrence" / "KataCR-master" / "Clash-Royale-Detection-Dataset-master"
    / "images" / "part2",
    DATA / "Clash-Royale-Detection-Dataset" / "images" / "part2",
]


def resolve_src() -> Path:
    env = os.environ.get("CR_PART2_DIR")
    if env and (Path(env) / "train_annotation.txt").exists():
        return Path(env)
    for p in SRC_CANDIDATES:
        if (p / "train_annotation.txt").exists():
            return p
    raise FileNotFoundError(
        "找不到 part2 数据源（需要 train_annotation.txt）。候选："
        + "、".join(str(p) for p in SRC_CANDIDATES)
    )


def _names() -> list[str]:
    from ..katacr_gen.label_list import unit_list

    names: list[str] = []
    for u in unit_list:
        names += [f"{u}_0", f"{u}_1"]
    return names


def _convert_label(src_txt: Path, dst_txt: Path) -> int:
    """``cls ... bel`` -> ``cls*2+bel cx cy w h``；返回框数。"""
    out_lines: list[str] = []
    for line in src_txt.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        cls = int(float(parts[0]))
        cx, cy, w, h = parts[1], parts[2], parts[3], parts[4]
        bel = 1 if int(float(parts[5])) else 0
        out_lines.append(f"{cls * 2 + bel} {cx} {cy} {w} {h}")
    dst_txt.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    return len(out_lines)


def _link(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        import shutil

        shutil.copy2(src, dst)


def build(overwrite: bool = False) -> dict:
    unit_list = _names()
    nc = len(unit_list)
    src = resolve_src()
    logger.info(f"[数据] part2 源 = {src}")
    stats = {"train": 0, "val": 0, "boxes": 0, "src": str(src)}
    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
        lst = src / f"{split}_annotation.txt"
        if not lst.exists():
            logger.warning(f"[数据] 缺 {lst}")
            continue
        for rel in lst.read_text(encoding="utf-8").split():
            rel = rel.lstrip("./").replace("\\", "/")
            img = src / rel
            lab = img.with_suffix(".txt")
            if not img.exists() or not lab.exists():
                continue
            stem = rel.rsplit(".", 1)[0].replace("/", "_")
            di = OUT / "images" / split / f"{stem}.jpg"
            dl = OUT / "labels" / split / f"{stem}.txt"
            if overwrite or not di.exists():
                _link(img, di)
            stats["boxes"] += _convert_label(lab, dl)
            stats[split] += 1
    lines = [f"path: {OUT.as_posix()}", "train: images/train", "val: images/val",
             f"nc: {nc}", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(unit_list)]
    (OUT / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info(f"[数据] cr_yolo 就绪：train={stats['train']} val={stats['val']} "
                f"框={stats['boxes']} 类={nc} -> {OUT / 'data.yaml'}")
    return stats


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="part2 -> 标准 YOLO 数据集")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    print(build(overwrite=a.overwrite))


if __name__ == "__main__":
    main()
