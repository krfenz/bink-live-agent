"""连麦语音教 UI 操作：把「先点X，再点Y」解析成**可复用的 UI 技能**，bink 学会后自己执行。

这就是「你教它怎么点、教它知识，让它自己迭代」：
- 解析：从口语里抽「点X」步骤（先点…再点…）；
- 存储：技能落盘 ``memory/cr_ui_skills.json``（数据，可复用）；
- 执行：按步骤用 OCR 找到文字并点击（坐标不写死）；
- 迭代：技能可覆盖/追加，越教越全。
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from loguru import logger

ROOT = Path(__file__).resolve().parents[3]          # bink/
UI_PATH = ROOT / "memory" / "cr_ui_skills.json"

#: 匹配「点X / 点击X / 点一下X」，X 为短词（按钮/标签）
_STEP_RE = re.compile(r"点(?:击|一下|这个|那个)?[「\"'“”]?([\u4e00-\u9fffA-Za-z0-9]{1,8})")

#: 连接词：先按这些把「先点X再点Y」切段
_SPLIT_RE = re.compile(r"[，,。；;、]|然后|接着|之后|再|最后|其次|首先")

#: 这些是「动作/系统」词，不是界面文字，过滤掉
_STOP = {"一下", "击", "这个", "那个", "我", "你", "它", "开"}

#: 教学标记：单步操作必须带这些词才学（免得闲聊里出现「点X」就被误学）
TEACH_MARKERS = ("教你", "记住", "记一下", "学一下", "学会", "这是", "叫做",
                 "这个叫", "操作", "以后", "每次", "都先", "都要")

#: 给技能起名：「叫X」「X是…」「X就是…」
_NAME_RE = re.compile(r"(?:叫做?|名称是|名字是)[「\"'“”]?([\u4e00-\u9fffA-Za-z0-9]{1,10})")
_NAME2_RE = re.compile(r"^[「\"'“”]?([\u4e00-\u9fffA-Za-z0-9]{1,10})[」\"'“”]?\s*(?:就)?是")


def parse_ui_sequence(text: str, min_steps: int = 1) -> list[str]:
    """从一句话里抽出「点X」的步骤列表（按连接词切段，保序、去相邻重复）。

    ``min_steps`` 默认 1（单个基本操作也认）；要严格「多步流程」时传 2。
    """
    steps: list[str] = []
    for part in _SPLIT_RE.split(text or ""):
        m = _STEP_RE.search(part)
        if not m:
            continue
        s = m.group(1).strip()
        if s and s not in _STOP and (not steps or steps[-1] != s):
            steps.append(s)
    return steps if len(steps) >= min_steps else []


class UiSkills:
    def __init__(self, path: Path = UI_PATH):
        self.path = Path(path)
        self.data: dict = self._load()

    def _load(self) -> dict:
        try:
            if self.path.exists():
                return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            pass
        return {"skills": {}}

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[UI技能] 保存失败：{e}")

    def learn(self, text: str, name: str = "") -> dict | None:
        """把一句 UI 指导学成一个技能并**记住**（落盘）。

        * 两步以上（先点X再点Y）：直接学；
        * 单步（点X）：必须带教学标记（教你/记住/这是…），免得闲聊误学。
        """
        steps = parse_ui_sequence(text, min_steps=1)
        if not steps:
            return None
        if len(steps) < 2 and not any(m in (text or "") for m in TEACH_MARKERS):
            return None
        name = name or self._name_of(text, steps)
        self.data["skills"][name] = {"steps": steps, "note": text.strip(),
                                     "ts": time.time()}
        self._save()
        logger.info(f"[UI技能] 学到「{name}」：{' → '.join(steps)}")
        return {"name": name, "steps": steps}

    @staticmethod
    def _name_of(text: str, steps: list[str]) -> str:
        for rex in (_NAME_RE, _NAME2_RE):
            m = rex.search(text or "")
            if m:
                nm = m.group(1).strip()
                if nm and nm not in steps:
                    return nm
        return "ui_" + "_".join(steps[:3])

    def find(self, key: str) -> str:
        """按技能名 / 备注 / 步骤**模糊**找一个技能名（口语指令用）。"""
        key = (key or "").strip()
        skills = self.data.get("skills", {})
        if not key:
            return ""
        if key in skills:
            return key
        for name, spec in skills.items():
            if (key in name or key in (spec.get("note") or "")
                    or any(key in s for s in spec.get("steps", []))):
                return name
        return ""

    def run(self, name: str, observer) -> dict:
        """执行一个 UI 技能：逐步按文字找并点击。"""
        spec = self.data["skills"].get(name)
        if not spec or observer is None:
            return {"ok": False, "detail": "无此技能或观察者"}
        from ui.actions import Action

        done = []
        for step in spec.get("steps", []):
            tb = observer.find_text([step])
            if tb is None:
                # 刷新一帧再找
                try:
                    f = observer.space.adb.screencap() if observer.space.adb else None
                    if f is not None:
                        observer.observe(f)
                        tb = observer.find_text([step])
                except Exception:
                    pass
            if tb is None:
                logger.info(f"[UI技能] 找不到「{step}」，停")
                break
            observer.act(Action(type="tap", x=tb.cx, y=tb.cy), source="ui_skill")
            done.append(step)
            time.sleep(1.2)
        return {"ok": len(done) == len(spec.get("steps", [])), "done": done, "name": name}

    def list_skills(self) -> list[str]:
        return list(self.data.get("skills", {}))

    def summary(self) -> str:
        return "；".join(f"{k}:{'→'.join(v.get('steps', []))}"
                        for k, v in self.data.get("skills", {}).items()) or "暂无"
