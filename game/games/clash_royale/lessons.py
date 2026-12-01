"""语音教学 + 主动提问：让 bink 从你现场说的话里学怎么打，并主动问问题。

两块：

* :class:`LessonMemory` —— 把「你随口说的指导」解析成结构化经验（哪张牌、放哪、什么战术、
  要不要留），存到 ``memory/cr_lessons.json`` 并写进 **bink 长期记忆**（source=game_teach）。
* :class:`VoiceCoach` —— 挑「还没教过的牌」主动发问（“野猪你一般下哪？”），
  把你接下来的回答当成这张牌的答案记下来。

解析只做**关键词**匹配（不依赖 LLM），快且稳；LLM 只负责把它说成人话。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from loguru import logger

#: 经验落盘路径（相对 bink 根目录）
DEFAULT_LESSONS_PATH = "memory/cr_lessons.json"

#: 卡名别名：直接来自**生成的 139 卡中文名表**（数据，不是写死的那 8 张）。
from .vision.card_names_zh import EN2ZH as _EN2ZH  # noqa: E402

CARD_ALIASES: dict[str, list[str]] = {en: [zh] for en, zh in _EN2ZH.items()}

#: 常用**简称/口语别名**（用户平时只说一两个词；补在官方全名之外）。
SHORT_ALIASES: dict[str, list[str]] = {
    "royal_hogs": ["野猪", "皇家猪", "猪"],
    "hog_rider": ["猪骑", "野猪骑", "大猪"],
    "goblin_cage": ["牢笼", "哥布林笼", "笼子"],
    "royal_recruits": ["卫队", "皇家卫", "卫兵"],
    "zappies": ["电击车", "电击小队", "电磁车", "车小队"],
    "flying_machine": ["飞行器", "飞机", "飞行机"],
    "barbarian_barrel": ["滚桶", "野蛮桶", "木桶", "桶"],
    "goblin_barrel": ["哥布林桶", "哥桶"],
    "miner": ["矿工", "矿"],
    "goblin_giant": ["哥巨", "哥布林巨"],
    "electro_wizard": ["电法", "电男", "雷电法"],
    "mega_knight": ["超骑", "超级骑士"],
    "minion_horde": ["小苍蝇群", "苍蝇群"],
    "minions": ["小苍蝇", "苍蝇"],
    "witch": ["女巫"],
    "night_witch": ["夜巫", "暗夜女巫"],
    "wizard": ["法师", "火法"],
    "princess": ["公主"],
    "sparky": ["电磁炮", "电磁"],
    "x_bow": ["连弩", "叉弩"],
    "elite_barbarians": ["精锐", "精英野蛮人"],
    "giant": ["巨人"],
    "pekka": ["皮卡", "大皮卡"],
    "inferno_dragon": ["地狱龙"],
    "inferno_tower": ["地狱塔"],
    "tesla": ["电磁塔"],
    "cannon": ["加农炮", "炮"],
    "skeletons": ["骷髅"],
    "arrows": ["箭雨", "箭"],
    "fireball": ["火球"],
    "zap": ["电击", "闪电"],
    "log": ["滚木", "木"],
    "rage": ["狂暴"],
    "freeze": ["冰冻"],
    "poison": ["毒药", "毒"],
}
for _en, _al in SHORT_ALIASES.items():
    _cur = CARD_ALIASES.setdefault(_en, [])
    for _a in _al:
        if _a not in _cur:
            _cur.append(_a)


def _default_deck() -> list[str]:
    """默认卡组：优先用「认到的真实卡组」(memory/cr_deck.json)，否则全部已知卡。"""
    try:
        import json
        from pathlib import Path

        p = Path("memory/cr_deck.json")
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8")).get("deck") or []
            if d:
                return [str(c) for c in d]
    except Exception:
        pass
    return list(CARD_ALIASES.keys())

#: 位置关键词 -> (相对纵向 y)。y 越大越靠我方。
POSITION_KEYWORDS: list[tuple[str, float]] = [
    ("桥头", 0.56), ("桥", 0.56),
    ("塔前", 0.70), ("塔下", 0.72),
    ("国王塔", 0.95), ("老家", 0.95), ("底线", 0.93), ("家里", 0.90),
    ("中场", 0.50), ("中间", 0.50),
]

#: 左/右路 -> x
LANE_KEYWORDS: list[tuple[str, float]] = [
    ("左路", 0.20), ("左边", 0.20), ("左", 0.20),
    ("右路", 0.80), ("右边", 0.80), ("右", 0.80),
]

#: 战术关键词
TACTIC_KEYWORDS: list[tuple[str, str]] = [
    ("防守", "defend"), ("守", "defend"),
    ("进攻", "counter_push"), ("推", "counter_push"), ("冲", "counter_push"),
    ("过牌", "cycle"), ("过", "cycle"),
    ("法术", "spell_value"), ("清场", "spell_value"),
]

#: 「别放/留着」等否决词
HOLD_KEYWORDS = ["别放", "不要放", "留着", "先留", "留着别", "留着不用", "不要用"]


def _norm(text: str) -> str:
    return (text or "").strip()


def has_guidance(text: str) -> bool:
    """这句话里有没有可提取的指导信息（位置/路/战术/否决）。"""
    t = _norm(text)
    return (
        any(kw in t for kw, _ in POSITION_KEYWORDS)
        or any(kw in t for kw, _ in LANE_KEYWORDS)
        or any(kw in t for kw, _ in TACTIC_KEYWORDS)
        or any(kw in t for kw in HOLD_KEYWORDS)
    )


def parse_lesson(text: str) -> dict | None:
    """把一句中文指导解析成经验；认不出是哪张牌就返回 None。"""
    t = _norm(text)
    if not t:
        return None

    card = ""
    for cid, names in CARD_ALIASES.items():
        if any(n in t for n in names):
            card = cid
            break
    if not card:
        return None

    lesson: dict = {"card": card, "note": t, "ts": time.time()}

    for kw, y in POSITION_KEYWORDS:
        if kw in t:
            lesson["y"] = y
            break
    for kw, x in LANE_KEYWORDS:
        if kw in t:
            lesson["x"] = x
            break
    for kw, tactic in TACTIC_KEYWORDS:
        if kw in t:
            lesson["tactic"] = tactic
            break
    if any(kw in t for kw in HOLD_KEYWORDS):
        lesson["hold"] = True
    return lesson


class LessonMemory:
    """从语音指导里学到、并可被决策复用的经验库。"""

    def __init__(self, memory=None, path: str | Path = DEFAULT_LESSONS_PATH,
                 deck: list[str] | None = None, soul=None):
        self.memory = memory
        self.soul = soul
        self.path = Path(path)
        self.deck = list(deck or _default_deck())
        self.data = self._load()

    def _load(self) -> dict:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"cards": {}, "history": []}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ 学
    def learn(self, text: str, card_hint: str = "") -> dict | None:
        """学一条经验。``card_hint`` 用于「回答提问」时锁定是哪张牌。"""
        lesson = parse_lesson(text)
        if lesson is None and card_hint:
            # 回答提问：没点名，就用问题里那张牌，只解析位置/战术/否决。
            lesson = {"card": card_hint, "note": _norm(text), "ts": time.time()}
            for kw, y in POSITION_KEYWORDS:
                if kw in text:
                    lesson["y"] = y
                    break
            for kw, x in LANE_KEYWORDS:
                if kw in text:
                    lesson["x"] = x
                    break
            for kw, tactic in TACTIC_KEYWORDS:
                if kw in text:
                    lesson["tactic"] = tactic
                    break
            if any(kw in text for kw in HOLD_KEYWORDS):
                lesson["hold"] = True
        if lesson is None:
            return None

        card = lesson["card"]
        prev = self.data["cards"].get(card, {})
        prev.update({k: v for k, v in lesson.items() if k != "ts"})
        prev["ts"] = lesson["ts"]
        self.data["cards"][card] = prev
        self.data["history"].append(lesson)
        self.data["history"] = self.data["history"][-500:]
        self._save()
        self._remember(prev)
        if self.soul is not None:
            try:
                desc = self.describe_one(card)
                cn = (CARD_ALIASES.get(card) or [card])[0]
                desc = desc.replace(f"{card}：", f"{cn} ", 1)
                self.soul.note_experience("learn", desc, domain="clash_royale")
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[语音教学] 写自我模型失败：{e}")
        logger.info(f"[语音教学] 记住：{self.describe_one(card)}")
        return prev

    def advice(self, card: str) -> dict | None:
        return self.data["cards"].get(card)

    def position(self, card: str, default: tuple[float, float]) -> tuple[float, float]:
        """按经验覆盖落点（只覆盖学过的维度）。"""
        a = self.advice(card)
        if not a:
            return default
        x = a.get("x", default[0])
        y = a.get("y", default[1])
        return float(x), float(y)

    def is_hold(self, card: str) -> bool:
        a = self.advice(card)
        return bool(a and a.get("hold"))

    def untaught(self) -> list[str]:
        return [c for c in self.deck if c not in self.data["cards"]]

    # ------------------------------------------------------------------ 描述
    def describe_one(self, card: str) -> str:
        a = self.data["cards"].get(card)
        if not a:
            return f"还没教过我 {card}"
        bits = []
        if "x" in a:
            bits.append("左路" if a["x"] < 0.5 else "右路" if a["x"] > 0.5 else "中路")
        if "y" in a:
            # 取最接近的已知位置名，避免「中场」被说成「桥头」。
            y = float(a["y"])
            name = min([(0.56, "桥头"), (0.70, "塔前"), (0.95, "家里"), (0.50, "中场")],
                       key=lambda kv: abs(kv[0] - y))[1]
            bits.append(name)
        if a.get("tactic"):
            bits.append({"defend": "用来防守", "counter_push": "用来进攻",
                         "cycle": "用来过牌", "spell_value": "当法术清场"}.get(a["tactic"], ""))
        if a.get("hold"):
            bits.append("先留着别放")
        where = "、".join(b for b in bits if b)
        return f"{card}：{where}" if where else f"{card}：{a.get('note', '')}"

    def summary(self) -> str:
        if not self.data["cards"]:
            return ""
        return "；".join(self.describe_one(c) for c in self.deck if c in self.data["cards"])

    def _remember(self, lesson: dict) -> None:
        if self.memory is None:
            return
        try:
            self.memory.add(
                "assistant",
                f"你教我：{self.describe_one(lesson['card'])}（原话：{lesson.get('note', '')}）",
                source="game_teach",
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[语音教学] 写 bink 记忆失败：{e}")


class VoiceCoach:
    """主动提问：挑没教过的牌，**让 LLM 现场生成问题**（不写死问题模板）。"""

    def __init__(self, lessons: LessonMemory, interval: float = 120.0, ask_fn=None,
                 channel=None):
        self.lessons = lessons
        self.interval = max(60.0, float(interval))
        self.ask_fn = ask_fn  # 让它说出口（on_comment）
        self.channel = channel  # LLM 通道：用来生成自然的问题
        self._last_ask = 0.0
        self.pending = ""     # 正在等回答的牌
        self._asked: set[str] = set()
        self.enabled = True   # 总控可关掉主动提问

    def maybe_ask(self, in_match: bool = False) -> str | None:
        """该问就问。**对局中不打扰**（in_match 时直接返回）。"""
        if not self.enabled or in_match:
            return None
        now = time.time()
        if self.pending or (now - self._last_ask) < self.interval:
            return None
        # 优先问没教过的牌；都问过了就隔久一点确认
        pool = [c for c in self.lessons.untaught() if c not in self._asked] or self.lessons.untaught()
        if not pool:
            return None
        card = pool[0]
        q = self._question(card)
        if not q:
            return None            # 没有 LLM 就不硬编问题
        self.pending = card
        self._asked.add(card)
        self._last_ask = now
        if self.ask_fn is not None:
            try:
                self.ask_fn(q)
            except Exception:  # noqa: BLE001
                pass
        logger.info(f"[语音教练] 提问：{q}")
        return q

    _Q_SYSTEM = ("你是皇室战争玩家，正在直播。用一句简短、口语化的中文，向观众请教这张卡"
                 "该怎么用（放哪路 / 什么时候出 / 留不留）。只输出问题本身，不要引号或解释。")

    def _question(self, card: str) -> str:
        cn = self._cn(card)
        if self.channel is not None:
            try:
                q = self.channel.complete(self._Q_SYSTEM, f"卡牌：{cn}")
                q = (q or "").strip().strip('"').strip("“”").strip()
                if q:
                    return q
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[语音教练] 生成问题失败：{e}")
        return ""   # 没有 LLM 就不硬编问题

    def answer(self, text: str) -> dict | None:
        """用户回答 -> 记成 pending 那张牌的经验（没干货就当没答）。"""
        if not self.pending:
            return None
        card = self.pending
        self.pending = ""
        if not has_guidance(text):
            return None
        return self.lessons.learn(text, card_hint=card)

    @staticmethod
    def _cn(card: str) -> str:
        names = CARD_ALIASES.get(card)
        return names[0] if names else card
