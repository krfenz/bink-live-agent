#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""下载/拷贝 bink-live-agent 需要的视觉权重。

仓库不包含大模型文件（*onnx / *.pt / *.pth），因为它们超过了 GitHub 的单文件限制，
而且体积不应拖垮 clone。此脚本提供三条路径：

1. **从本地已有的 bink 工程拷贝（最可靠，推荐）**
       python scripts/fetch_assets.py --from "D:\你的工程\bink"

2. **从上游 URL 下载（best-effort）**
       python scripts/fetch_assets.py --url

3. **只看还缺什么**
       python scripts/fetch_assets.py --check

注意：这些权重只用于**个人学习研究**。Supercell 的服务条款禁止用自动化参与
正式对局，请勿用于排位/竞技。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 单个资产：相对 dest + 可能的本地来源 + 可能的下载来源
ASSETS: list[dict] = [
    {
        "dest": "game/games/clash_royale/vision/crbot/assets/models/units_M_480x352.onnx",
        "size_mb": 29.5,
        "local": [
            "game/games/clash_royale/vision/crbot/assets/models/units_M_480x352.onnx",
            "vision/crbot/assets/models/units_M_480x352.onnx",
        ],
        "urls": [],
        "note": "crbot 单位检测（95 类），来自 ClashRoyaleBuildABot",
    },
    {
        "dest": "game/games/clash_royale/vision/crbot/assets/models/side.onnx",
        "size_mb": 0.1,
        "local": [
            "game/games/clash_royale/vision/crbot/assets/models/side.onnx",
            "vision/crbot/assets/models/side.onnx",
        ],
        "urls": [],
        "note": "单位阵营判定（我方/敌方）",
    },
    {
        "dest": "game/games/clash_royale/vision/assets/cr_det.onnx",
        "size_mb": 43.1,
        "local": [
            "game/games/clash_royale/vision/assets/cr_det.onnx",
            "vision/assets/cr_det.onnx",
        ],
        "urls": [],
        "note": "自训练 YOLOv8s 单位检测（310 类 = 155 单位 ×2 阵营），"
                "可用 vision/yolo/train_cr.py 复现",
    },
]


def human(n: int) -> str:
    return f"{n / 1024 / 1024:.1f} MB"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  下载 {url}")
    with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)


def main() -> int:
    ap = argparse.ArgumentParser(description="获取 bink-live-agent 所需视觉权重")
    ap.add_argument("--from", dest="src", help="本地 bink 工程根目录（含 game/ 或 vision/）")
    ap.add_argument("--url", action="store_true", help="尝试从上游 URL 下载")
    ap.add_argument("--check", action="store_true", help="只检查，不写文件")
    ap.add_argument("--force", action="store_true", help="已存在也覆盖")
    args = ap.parse_args()

    missing_before = []
    for a in ASSETS:
        dest = ROOT / a["dest"]
        if dest.exists() and not args.force:
            print(f"[ok]   {a['dest']}  ({human(dest.stat().st_size)})")
        else:
            missing_before.append(a)

    if not missing_before:
        print("\n全部就绪。")
        return 0

    print(f"\n缺 {len(missing_before)} 个文件：")
    for a in missing_before:
        print(f"  - {a['dest']}  (~{a['size_mb']} MB)  {a['note']}")

    if args.check:
        return 1

    src_root = Path(args.src).resolve() if args.src else None
    if src_root and not src_root.exists():
        print(f"\n[error] --from 目录不存在: {src_root}", file=sys.stderr)
        return 2

    failed = []
    for a in missing_before:
        dest = ROOT / a["dest"]
        got = False

        # 1) 本地拷贝
        if src_root:
            for rel in a["local"]:
                cand = src_root / rel
                if cand.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(cand, dest)
                    print(f"[copy] {a['dest']}  ({human(dest.stat().st_size)})")
                    got = True
                    break

        # 2) 下载
        if not got and args.url and a["urls"]:
            for url in a["urls"]:
                try:
                    download(url, dest)
                    print(f"[get ] {a['dest']}  ({human(dest.stat().st_size)})")
                    got = True
                    break
                except Exception as exc:  # noqa: BLE001
                    print(f"  [warn] {url} -> {exc}")

        if not got:
            failed.append(a)

    if failed:
        print("\n以下文件未获取（可用 --from 指向你的 bink 工程）：")
        for a in failed:
            print(f"  - {a['dest']}")
        print("\n提示：视觉权重缺失时，游戏视觉识别会降级/不可用；"
              "纯聊天主播链路不受影响。")
        return 1

    print("\n完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())