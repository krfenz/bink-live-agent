"""bink 人格库（persona pack）。

一个「人格」就是一个目录 ``personas/<name>/persona.yaml``，里面可以覆盖：

* ``character``：名字、人设、历史条数
* ``voice``：朗读开关、edge-tts 音色、RVC 设置
* ``live2d``：形象模型路径
* ``memory``：记忆命名空间
* ``greeting``：出场问候语

主配置 ``config.yaml`` 里用 ``persona: <name>`` 选择当前人格；
:func:`apply_persona_overrides` 会把人格包合并进主配置（character/voice），
其余字段（live2d / greeting / memory.namespace）由上层按需读取。

用法::

    from persona import list_personas, load_persona, apply_persona_overrides

    print(list_personas())
    raw = yaml.safe_load(open("config.yaml"))
    raw = apply_persona_overrides(raw, "bink")
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
PERSONA_DIR = ROOT / "personas"


def _persona_file(name: str) -> Path:
    return PERSONA_DIR / name / "persona.yaml"


def list_personas() -> list[str]:
    """列出所有可用人格名。"""
    if not PERSONA_DIR.exists():
        return []
    return sorted(p.parent.name for p in PERSONA_DIR.glob("*/persona.yaml"))


def load_persona(name: str) -> dict:
    """读取人格包，返回原始 dict。"""
    path = _persona_file(name)
    if not path.exists():
        raise FileNotFoundError(f"人格包不存在：{path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    data.setdefault("name", name)
    return data


def save_persona(name: str, data: dict) -> Path:
    """保存人格包。"""
    path = _persona_file(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
    return path


def _deep_merge(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def apply_persona_overrides(raw: dict, name: str) -> dict:
    """把人格包合并进主配置 dict（只覆盖 character / voice，并补 memory.namespace）。

    ``raw`` 不会被修改，返回新的 dict。
    """
    persona = load_persona(name)
    merged = copy.deepcopy(raw)

    for section in ("character", "voice"):
        if isinstance(persona.get(section), dict):
            merged[section] = merged.get(section) or {}
            _deep_merge(merged[section], persona[section])

    merged["persona"] = name
    merged["memory"] = merged.get("memory") or {}
    if isinstance(persona.get("memory"), dict) and persona["memory"].get("namespace"):
        merged["memory"].setdefault("namespace", persona["memory"]["namespace"])
    else:
        merged["memory"].setdefault("namespace", name)
    return merged


def persona_live2d_model(name: str) -> str | None:
    """人格指定的 Live2D 模型路径（相对项目根），没有则 None。"""
    try:
        data = load_persona(name)
    except FileNotFoundError:
        return None
    live2d = data.get("live2d") or {}
    return live2d.get("model")


def persona_greeting(name: str) -> str | None:
    try:
        return load_persona(name).get("greeting")
    except FileNotFoundError:
        return None
