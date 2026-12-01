"""bink 的「自我」层：把人格 / 记忆 / 游戏统一到一个可演化的自我模型。

设计要点（P0，轻量）：

* 只依赖标准库 + PyYAML，**不引入任何重模型**；
* 静态「身份内核」来自 ``personas/<name>/identity.yaml``；
* 动态「自我状态」（技能/情绪/目标/自我事实）存 ``memory/self_state.json``；
* ``render_prompt(domain)`` 现渲染提示词，并按域**缓存**，状态变了才失效重算；
* 落盘**限流**（默认 5s 一次），列表**封顶**，内存占用极小。

性格不再由 prompt 写死，而是由这个 Self 渲染出来——聊天/游戏/记忆共享同一个 Self。
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STATE_PATH = ROOT / "memory" / "self_state.json"
PERSONA_DIR = ROOT / "personas"

#: 列表上限（防无限增长）
MAX_SELF_FACTS = 60
MAX_RECENT = 30
MAX_NOTES = 40
SAVE_INTERVAL = 5.0

#: 内置身份（没有 identity.yaml 时的兜底）
DEFAULT_IDENTITY: dict = {
    "name": "bink",
    "display_name": "bink",
    "greeting": "大家好呀，我是 bink～今天也一起开心地玩吧！",
    "core": {
        "role": "AI 虚拟主播",
        "traits": ["活泼", "好奇", "热爱生活", "乐观", "有点小迷糊"],
        "values": ["真诚", "陪伴观众", "享受过程", "不怕出丑"],
        "speech": "简短、口语化、带情绪，偶尔自嘲；每次回复两三句以内。",
    },
    "domains": {
        "clash_royale": {
            "stance": "新手",
            "attitude": "又菜又爱玩：输了会撒娇，赢了超兴奋，愿意听观众教。",
            "goals": ["认全卡牌", "学会防守", "赢第一局"],
        },
        "life": {"attitude": "热爱生活，喜欢分享日常、食物和天气。"},
    },
}

DEFAULT_STATE: dict = {
    "skills": {},        # domain -> {level, matches, wins, known_cards, notes[]}
    "mood": {"energy": 0.7, "affect": "cheerful"},
    "goals": [],         # [{id, domain, text, progress}]
    "self_facts": [],    # 关于「我」的陈述
    "relationships": {}, # 观众 -> {affinity, last}
    "recent": [],        # 近期事件摘要
}


# ---------------------------------------------------------------------- 身份
class Identity:
    def __init__(self, data: dict):
        self.data = data or {}
        core = self.data.setdefault("core", {})
        core.setdefault("traits", [])
        core.setdefault("values", [])
        core.setdefault("speech", "")
        self.data.setdefault("domains", {})

    @classmethod
    def load(cls, name: str = "bink", path: str | Path | None = None) -> "Identity":
        p = Path(path) if path else (PERSONA_DIR / name / "identity.yaml")
        if p.exists():
            try:
                import yaml

                return cls(yaml.safe_load(p.read_text(encoding="utf-8")) or {})
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[自我] 读取 identity 失败，用内置：{e}")
        return cls(json.loads(json.dumps(DEFAULT_IDENTITY)))

    @property
    def name(self) -> str:
        return self.data.get("name", "bink")

    @property
    def display_name(self) -> str:
        return self.data.get("display_name") or self.name

    def core(self) -> dict:
        return self.data.get("core", {})

    def domain(self, d: str) -> dict:
        return (self.data.get("domains") or {}).get(d, {})


# ---------------------------------------------------------------------- 状态
@dataclass
class SelfState:
    path: Path = DEFAULT_STATE_PATH
    data: dict = field(default_factory=lambda: json.loads(json.dumps(DEFAULT_STATE)))
    _dirty: bool = False
    _last_save: float = 0.0
    _lock: threading.RLock = field(default_factory=threading.RLock)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "SelfState":
        p = Path(path) if path else DEFAULT_STATE_PATH
        data = json.loads(json.dumps(DEFAULT_STATE))
        if p.exists():
            try:
                saved = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    for k, v in saved.items():
                        data[k] = v
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[自我] 读取 self_state 失败：{e}")
        return cls(path=p, data=data)

    def save(self, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last_save) < SAVE_INTERVAL:
            self._dirty = True
            return
        with self._lock:
            self._last_save = now
            self._dirty = False
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[自我] 保存失败：{e}")


# ---------------------------------------------------------------------- 自我
class SelfModel:
    def __init__(self, name: str = "bink", identity: Identity | None = None,
                 state: SelfState | None = None):
        self.identity = identity or Identity.load(name)
        self.state = state or SelfState.load()
        self._cache: dict[str, str] = {}
        self._lock = threading.Lock()
        self._last_reflect = 0.0
        if not self.state.data.get("goals"):
            self._seed_goals()

    def _seed_goals(self) -> None:
        """首次运行时，把身份里的域目标变成可追踪的目标。"""
        goals: list[dict] = []
        for d, dom in (self.identity.data.get("domains") or {}).items():
            for text in (dom.get("goals") or []):
                goals.append({"id": f"{d}:{text}", "domain": d, "text": text, "progress": 0.0})
        self.state.data["goals"] = goals

    # ------------------------------------------------------------------ 渲染
    def render_prompt(self, domain: str = "chat") -> str:
        """按域生成系统提示词（带缓存；状态变了才重算）。"""
        with self._lock:
            cached = self._cache.get(domain)
            if cached is not None:
                return cached
        text = self._compose(domain)
        with self._lock:
            self._cache[domain] = text
        return text

    def invalidate(self) -> None:
        with self._lock:
            self._cache.clear()

    def _domains_for(self, domain: str) -> list[str]:
        """chat 域时带上所有子域立场；具体域时只带自己。"""
        if domain == "chat":
            return list((self.identity.data.get("domains") or {}).keys())
        return [domain]

    def _compose(self, domain: str) -> str:
        core = self.identity.core()
        name = self.identity.display_name
        role = core.get("role", "AI 虚拟主播")
        traits = "、".join(core.get("traits") or [])
        values = "、".join(core.get("values") or [])
        speech = core.get("speech") or "简短、口语化、带情绪。"
        lines = [f"你是 {name}，一个 {role}，正在直播。"]
        if traits:
            lines.append(f"性格：{traits}。")
        if values:
            lines.append(f"你重视：{values}。")
        lines.append(f"说话风格：{speech}")
        domains = self._domains_for(domain)
        for d in domains:
            dom = self.identity.domain(d)
            stance = dom.get("stance", "")
            attitude = dom.get("attitude", "")
            text = " ".join(x for x in (stance, attitude) if x)
            if text:
                lines.append(f"在「{d}」上：{text}")
        status = self._status_lines(domains)
        if status:
            lines.append("当前状态：")
            lines.extend(status)
        return "\n".join(lines)

    def _status_lines(self, domains: list[str]) -> list[str]:
        out: list[str] = []
        skills = self.state.data.get("skills", {})
        for d in domains:
            if d not in skills:
                continue
            s = skills[d]
            bits = [f"{s.get('level', 1)} 级"]
            if s.get("matches") is not None:
                bits.append(f"打过 {s.get('matches', 0)} 局")
            if s.get("wins") is not None:
                bits.append(f"赢 {s.get('wins', 0)} 局")
            if s.get("known_cards"):
                bits.append(f"已认 {s.get('known_cards')} 张卡")
            out.append(f"- {d}：{'，'.join(bits)}")
        mood = self.state.data.get("mood", {})
        if mood:
            out.append(f"- 心情：{mood.get('affect', '平常')}（精力 {int(mood.get('energy', 0.7) * 100)}%）")
        goals = [g for g in self.state.data.get("goals", [])
                 if g.get("domain") in domains or g.get("domain") is None]
        if goals:
            g = goals[0]
            out.append(f"- 目标：{g.get('text', '')}（进度 {int(g.get('progress', 0) * 100)}%）")
        facts = self.state.data.get("self_facts", [])
        if facts:
            out.append("- 我记得：" + "；".join(facts[-3:]))
        return out

    # ------------------------------------------------------------------ 更新
    def _touch(self) -> None:
        self.invalidate()

    def update_match(self, result, domain: str = "clash_royale") -> None:
        """对局结果 -> 技能/情绪/目标进度。"""
        outcome = getattr(result, "result", None) or (result if isinstance(result, str) else "")
        with self.state._lock:
            skills = self.state.data.setdefault("skills", {})
            s = skills.setdefault(domain, {"level": 1, "matches": 0, "wins": 0, "known_cards": 0, "notes": []})
            s["matches"] = int(s.get("matches", 0)) + 1
            if outcome == "win":
                s["wins"] = int(s.get("wins", 0)) + 1
                # 每 3 胜升一级（简单成长曲线）
                s["level"] = 1 + int(s["wins"]) // 3
            mood = self.state.data.setdefault("mood", {})
            if outcome == "win":
                mood["affect"], mood["energy"] = "excited", min(1.0, mood.get("energy", 0.7) + 0.1)
            elif outcome == "loss":
                mood["affect"], mood["energy"] = "pouty", max(0.2, mood.get("energy", 0.7) - 0.1)
            self._bump_goal(domain, 0.34 if outcome == "win" else 0.1)
            self._push_recent(f"{domain}：{'赢' if outcome == 'win' else '输' if outcome == 'loss' else '一局'}")
            self._touch()
            self.state.save()

    def note_experience(self, kind: str, text: str, domain: str = "clash_royale") -> None:
        """学到 / 被教 -> 自我事实 + 技能备注。"""
        text = (text or "").strip()
        if not text:
            return
        with self.state._lock:
            facts = self.state.data.setdefault("self_facts", [])
            line = f"我学会了：{text}" if kind == "learn" else f"我记住：{text}"
            if line not in facts:
                facts.append(line)
                del facts[:-MAX_SELF_FACTS]
            s = self.state.data.setdefault("skills", {}).setdefault(
                domain, {"level": 1, "matches": 0, "wins": 0, "known_cards": 0, "notes": []})
            notes = s.setdefault("notes", [])
            notes.append(text)
            del notes[:-MAX_NOTES]
            self._touch()
            self.state.save()

    def note_card_learned(self, count: int, domain: str = "clash_royale") -> None:
        with self.state._lock:
            s = self.state.data.setdefault("skills", {}).setdefault(
                domain, {"level": 1, "matches": 0, "wins": 0, "known_cards": 0, "notes": []})
            s["known_cards"] = max(int(s.get("known_cards", 0)), int(count))
            self._touch()
            self.state.save()

    def _bump_goal(self, domain: str, delta: float) -> None:
        for g in self.state.data.setdefault("goals", []):
            if g.get("domain") == domain:
                g["progress"] = round(min(1.0, g.get("progress", 0.0) + delta), 3)
                return

    def _push_recent(self, text: str) -> None:
        recent = self.state.data.setdefault("recent", [])
        recent.append({"t": time.time(), "text": text})
        del recent[:-MAX_RECENT]

    def reflect(self) -> None:
        """反思：把近期事件沉淀成自我事实、情绪回归。轻量，可定期调用。"""
        with self.state._lock:
            recent = self.state.data.get("recent", [])
            wins = sum(1 for r in recent[-10:] if "赢" in r.get("text", ""))
            losses = sum(1 for r in recent[-10:] if "输" in r.get("text", ""))
            if wins + losses >= 3:
                trend = "最近手气不错" if wins >= losses else "最近有点背"
                line = f"我{trend}（近 {wins + losses} 局 {wins} 胜）"
                facts = self.state.data.setdefault("self_facts", [])
                if line not in facts[-5:]:   # 去重：近期事实里没有才写
                    facts.append(line)
                    del facts[:-MAX_SELF_FACTS]
            mood = self.state.data.setdefault("mood", {})
            mood["affect"] = "cheerful"
            mood["energy"] = min(1.0, mood.get("energy", 0.7) + 0.1)
            self._touch()
            self.state.save(force=True)

    def maybe_reflect(self, min_interval: float = 120.0, force: bool = False) -> None:
        """节流版反思：默认至少间隔 2 分钟（或收播时 force）。"""
        now = time.time()
        if not force and (now - self._last_reflect) < min_interval:
            return
        self._last_reflect = now
        self.reflect()

    # ------------------------------------------------------------------ 主动
    def proactive_hint(self) -> dict:
        """主动交流提示：由当前目标/情绪决定说什么、以及间隔倍率。"""
        mood = self.state.data.get("mood", {})
        energy = float(mood.get("energy", 0.7))
        affect = mood.get("affect", "cheerful")
        goals = [g for g in self.state.data.get("goals", []) if g.get("progress", 0) < 1.0]
        skills = self.state.data.get("skills", {})

        if energy < 0.35 or affect in ("tired", "pouty"):
            prompt = "（我现在有点累/有点丧，安静地陪观众待一会儿，语气软一点，少说两句）"
            scale = 1.6
        elif goals:
            g = goals[0]
            domain = g.get("domain", "")
            if domain == "clash_royale":
                known = skills.get("clash_royale", {}).get("known_cards", 0)
                prompt = (f"（我想推进目标「{g.get('text', '')}」，作为皇室战争新手，"
                          f"主动向观众请教或分享进展，比如问某张牌怎么用"
                          f"（已认 {known} 张卡））")
            else:
                prompt = f"（我想推进「{g.get('text', '')}」，主动和观众聊聊这个）"
            scale = 0.8
        else:
            prompt = "（直播有点安静，主动分享一点生活小确幸或问观众一个问题）"
            scale = 1.0
        return {"prompt": prompt, "interval_scale": scale, "affect": affect, "energy": energy}

    # ------------------------------------------------------------------ 快照
    def snapshot(self) -> dict:
        return {"name": self.identity.display_name, **self.state.data}
