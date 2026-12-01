"""OCR 驱动的自主探索器：让 bink 自己慢慢摸索复杂 UI。

思路（对标「agent 自己熟悉界面」）：

1. 每步 OCR 当前界面 -> 用 :func:`ui.screens.screen_of` 给界面命名；
2. 从界面文字里挑一个**安全的候选按钮**（排除购买/移除/退出等会花钱或破坏的动作）；
3. 点它 -> 观察结果界面 -> 把 ``(源界面, 动作文字) -> 结果界面`` 记进**界面图**；
4. 想办法回到源界面（返回/关闭；回不去就回大厅）；
5. 按界面的访问预算逐个试，界面图/元素/转移日志**落盘**，跨会话累积 -> 越用越熟。

安全约束：默认只点「开界面 / 看详情」类文字，绝不点会消费或破坏的按钮。
"""

from __future__ import annotations

import time

from loguru import logger

from ui.actions import Action

#: 绝不点击的危险文字（花钱 / 破坏 / 退出）。
EXCLUDE = [
    "购买", "宝石", "充值", "花费", "移除", "删除", "退出", "解锁", "升级",
    "确定购买", "立即购买", "兑换", "出售", "捐献",
]

#: 优先探索的「开界面 / 看」类文字。
PREFER = [
    "卡组", "收藏", "商店", "部落", "活动", "令牌", "信息", "详情", "回放",
    "对战记录", "历史", "排行", "赛季", "宝箱", "新闻", "公告", "设置", "更多",
]


def _load_from_data():
    """从数据文件 ``ui_data.json`` 覆盖（非写死）；找不到就用上面的兜底。"""
    try:
        import json
        from pathlib import Path

        p = (Path(__file__).resolve().parents[1] / "game" / "games"
             / "clash_royale" / "ui_data.json")
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            return d.get("explore_exclude"), d.get("explore_prefer")
    except Exception:
        pass
    return None, None


_e, _p = _load_from_data()
if _e:
    EXCLUDE = list(_e)
if _p:
    PREFER = list(_p)

#: 用来回到上一层的文字。
BACK_TEXTS = ["返回", "关闭", "取消", "返回大厅", "退出界面"]

#: 明显是状态/说明文字（不是按钮）的词，避免把目标定位到它们上。
_NOT_BUTTON = ["已", "：", ":", "剩余", "完成", "倒计时", "级", "/", "×", "胜率"]


class OcrExplorer:
    def __init__(self, observer, per_screen: int = 3, settle: float = 1.6,
                 exclude=None, prefer=None, max_text_len: int = 12, model=None,
                 ui_skills=None):
        self.obs = observer
        self.model = model
        self.ui_skills = ui_skills
        self.per_screen = per_screen
        self.settle = settle
        self.exclude = list(exclude or EXCLUDE)
        self.prefer = list(prefer or PREFER)
        self.max_text_len = max_text_len
        self.enabled = True
        self._phase = "idle"          # idle / observe / return
        self._pending = None          # (src_sid, text)
        self._src_sid = ""
        self._t = 0.0
        self._budget: dict[str, int] = {}
        self._tried: dict[str, set] = {}   # sid -> 已试过的文字
        self._returns = 0
        self.total = 0
        self.max_total = 300               # 全局上限，防失控
        #: 已经探过的界面（跨会话）：语义名 / sid -> 不再重复探。
        self._explored: set[str] = self._load_explored()

    # ------------------------------------------------------------------ 已探记录
    _EXPLORED_PATH = "memory/cr_explored.json"

    def _load_explored(self) -> set:
        try:
            import json
            from pathlib import Path

            p = Path(self._EXPLORED_PATH)
            if p.exists():
                return set(json.loads(p.read_text(encoding="utf-8")).get("screens", []))
        except Exception:
            pass
        return set()

    def _save_explored(self) -> None:
        try:
            import json
            from pathlib import Path

            p = Path(self._EXPLORED_PATH)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"screens": sorted(self._explored)},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _mark_explored(self, key: str) -> None:
        if key and key not in self._explored:
            self._explored.add(key)
            self._save_explored()
            logger.info(f"[探索] 界面「{key}」已探过，之后不再重复探。")

    def _key(self) -> str:
        """当前界面的稳定身份：优先**语义名**（同界面即使哈希漂移也算同一个）。"""
        cur = self.obs.current
        if cur is None:
            return ""
        return cur.name or cur.id

    # ------------------------------------------------------------------ 候选
    def _candidates(self) -> list:
        sid = self.obs.current.id if self.obs.current else ""
        tried = self._tried.setdefault(sid, set())
        # 已经在界面图里记录过的动作，不再重复试（跨会话也有效）。
        try:
            for e in self.obs.graph.edges_from(sid):
                if e.key.startswith("tap:"):
                    tried.add(e.key.split(":", 1)[1])
        except Exception:
            pass
        cands = []
        for t in self.obs.current_texts:
            text = (t.text or "").strip()
            if not text or text in tried:
                continue
            if any(x in text for x in self.exclude):
                continue
            if len(text) > self.max_text_len or text.isdigit():
                continue
            # 跳过纯数值/百分比/倒计时之类
            if sum(c.isdigit() for c in text) >= max(2, len(text) // 2):
                continue
            # 至少含一个中文字，过滤 OCR 误读的拉丁碎片（如「OL」）。
            if not any("\u4e00" <= ch <= "\u9fff" for ch in text):
                continue
            cands.append(t)
        # 排序：**你教过的步骤最优先**（自动复用），其次优先词。
        learned = self._learned_steps()
        cands.sort(key=lambda t: 0 if t.text in learned
                   else (1 if any(p in t.text for p in self.prefer) else 2))
        return cands

    def _learned_steps(self) -> set:
        """你（连麦）教过的 UI 步骤文字集合——探索时优先复用。"""
        try:
            sk = getattr(self.ui_skills, "data", {}).get("skills", {})
            return {s for v in sk.values() for s in v.get("steps", [])}
        except Exception:
            return set()

    # ------------------------------------------------------------------ 目标定位
    def _scan_goals(self) -> None:
        """在界面文字里找「目标动作」（领取/复制/回放/详情…），记下它所在的界面。

        这样世界模型会自己长出「某目标的操作在哪个界面」，任务执行器据此先导航过去。
        """
        if self.model is None or self.obs.current is None:
            return
        sid = self.obs.current.id
        try:
            goals = getattr(self.model, "goals", {}) or {}
        except Exception:
            return
        for gname, spec in goals.items():
            kws = [w for step in spec.get("steps", []) for w in step]
            if not kws:
                continue
            for t in self.obs.current_texts:
                text = (t.text or "").strip()
                # 目标按钮应短，且不是状态/说明文字。
                if not text or len(text) > 6 or any(b in text for b in _NOT_BUTTON):
                    continue
                if any(k in text for k in kws):
                    try:
                        self.model.remember(f"ui.goal.{gname}",
                                            {"screen": sid, "text": text})
                    except Exception:
                        pass
                    break

    # ------------------------------------------------------------------ 主步
    def step(self, frame=None, coarse_screen: str = "") -> bool:
        """返回 True 表示本 tick 由探索器接管。"""
        if not self.enabled or self.obs is None:
            return False
        if coarse_screen == "in_game":
            return False
        self._scan_goals()
        now = time.time()

        if self._phase == "idle":
            if self.total >= self.max_total:
                self.enabled = False
                return False
            sid = self.obs.current.id if self.obs.current else ""
            if not sid:
                return False
            key = self._key()
            # **已经探过的界面：不再重复探**（跨会话有效）。
            if key and key in self._explored:
                return False
            if self._budget.get(sid, 0) >= self.per_screen:
                self._mark_explored(key)
                return False
            cands = self._candidates()
            if not cands:
                self._mark_explored(key)
                return False
            tb = cands[0]
            self._tried.setdefault(sid, set()).add(tb.text)
            self._budget[sid] = self._budget.get(sid, 0) + 1
            self.total += 1
            self._pending = (sid, tb.text)
            self._src_sid = sid
            logger.info(f"[探索] 在 {self.obs.current.display()} 试点「{tb.text}」"
                        f"@({tb.cx:.2f},{tb.cy:.2f})")
            self.obs.act(Action(type="tap", x=tb.cx, y=tb.cy), source="explore")
            self._phase = "observe"
            self._t = now
            return True

        if self._phase == "observe":
            if now - self._t < self.settle:
                return True
            dst = self.obs.current.id if self.obs.current else ""
            src, text = self._pending or ("", "")
            if src and dst and dst != src:
                try:
                    self.obs.graph.observe_transition(src, f"tap:{text}", dst)
                    if self.model is not None:
                        self.model.note_transition(src, f"tap:{text}", dst)
                    logger.info(f"[探索] 学到转移：{src} --「{text}」--> {dst}")
                except Exception:
                    pass
                # 回源界面
                self._return()
            self._phase = "return"
            self._t = now
            return True

        if self._phase == "return":
            if now - self._t < self.settle:
                return True
            self._phase = "idle"
            self._pending = None
            return True
        return False

    def _return(self) -> None:
        """回到上一层：先试返回/关闭文字，再试底部导航回大厅。"""
        for kw in BACK_TEXTS:
            tb = self.obs.find_text([kw])
            if tb is not None:
                self.obs.act(Action(type="tap", x=tb.cx, y=tb.cy), source="explore")
                self._returns = 0
                return
        # 兜底：点底部「对战」回大厅
        tb = self.obs.find_text(["对战", "开始战斗"])
        if tb is not None:
            self.obs.act(Action(type="tap", x=tb.cx, y=tb.cy), source="explore")
            self._returns += 1
            if self._returns >= 3:
                logger.warning("[探索] 多次回不去，暂停探索")
                self.enabled = False

    def summary(self) -> dict:
        return {"explored": sum(self._budget.values()),
                "screens": len(self._budget), "enabled": self.enabled}
