#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""仓库自检（CI 与本地都可跑，不依赖重型运行库）。

检查项：
1. 所有第一方 .py 能通过 compile()（语法层面）
2. config.example.yaml 可解析，且含必要段落
3. 仓库里没有明显泄漏的 API key / 本机绝对路径
4. 关键文件存在（README / LICENSE / THIRD_PARTY_NOTICES / requirements.txt）

用法：
    python scripts/selfcheck.py
退出码 0 通过，1 失败。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "build", "dist",
    "node_modules", "obj", "bin", "runs", "memory", ".temp",
}
SKIP_PREFIX = ("vendor/bink_data",)  # 第三方 vendored 代码不参与语法门槛以外的检查

REQUIRED = [
    "README.md", "LICENSE", "THIRD_PARTY_NOTICES.md",
    "requirements.txt", "config.example.yaml",
    "bot.py", "bot_engine.py", "control.py", "main.py",
]

# 真 key 形态；不要把任何真实 token 写进这个文件
SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{24,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),
]
PATH_PATTERNS = [
    re.compile(r"[A-Za-z]:\\\\?aiIT"),
    re.compile(r"[A-Za-z]:\\\\?Users\\\\?33130"),
]

problems: list[str] = []


def iter_py() -> list[Path]:
    out = []
    for p in ROOT.rglob("*.py"):
        rel = p.relative_to(ROOT).as_posix()
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        out.append(p)
    return sorted(out)


def check_compile() -> None:
    n = 0
    for p in iter_py():
        rel = p.relative_to(ROOT).as_posix()
        try:
            # utf-8-sig：容忍编辑器加的 BOM（Python 导入时本来就会剥掉）
            compile(p.read_text(encoding="utf-8-sig"), rel, "exec")
        except SyntaxError as exc:
            problems.append(f"语法错误 {rel}:{exc.lineno}: {exc.msg}")
        except UnicodeDecodeError:
            problems.append(f"编码错误 {rel}")
        else:
            n += 1
    print(f"[1/4] 语法检查：{n} 个文件通过")


def check_config() -> None:
    path = ROOT / "config.example.yaml"
    if not path.exists():
        problems.append("缺少 config.example.yaml")
        return
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # noqa: PLC0415
    except ImportError:
        print("[2/4] 配置检查：跳过（未安装 pyyaml）")
        return
    try:
        data = yaml.safe_load(text)
    except Exception as exc:  # noqa: BLE001
        problems.append(f"config.example.yaml 解析失败: {exc}")
        return
    for key in ("pipeline", "persona", "voice"):
        if key not in (data or {}):
            problems.append(f"config.example.yaml 缺少段落: {key}")
    print(f"[2/4] 配置检查：解析通过，顶层键 {sorted((data or {}).keys())[:8]}")


def check_secrets() -> None:
    hits = 0
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if rel == "scripts/selfcheck.py":
            continue
        if p.suffix.lower() not in {".py", ".yaml", ".yml", ".json", ".md", ".txt", ".bat", ".ps1", ""}:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for pat in SECRET_PATTERNS:
            for m in pat.finditer(text):
                problems.append(f"疑似密钥泄漏 {rel}: {m.group(0)[:8]}…")
                hits += 1
        for pat in PATH_PATTERNS:
            for m in pat.finditer(text):
                problems.append(f"本机绝对路径 {rel}: {m.group(0)}")
                hits += 1
    print(f"[3/4] 泄漏扫描：{hits} 处问题")


def check_required() -> None:
    for name in REQUIRED:
        if not (ROOT / name).exists():
            problems.append(f"缺少关键文件: {name}")
    print(f"[4/4] 关键文件：{len(REQUIRED)} 项")


def main() -> int:
    check_compile()
    check_config()
    check_secrets()
    check_required()
    if problems:
        print("\n失败项：")
        for p in problems:
            print("  ✗", p)
        return 1
    print("\n✅ 自检通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())