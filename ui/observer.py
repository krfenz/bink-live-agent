"""UI 观察者：把屏幕感知 / 元素记忆 / 动作原语 / 转移日志组装成主循环可调的一块。

主循环每帧调用 :meth:`observe`（识别界面、更新元素）；要操作时调用 :meth:`act`。
动作会在下一次 ``observe`` 时与「结果界面」配成一条转移记录，供后续学习。

对局中的画面（竞技场动态）不参与屏幕聚类，避免每帧生成新界面。
"""

from __future__ import annotations

import time
from pathlib import Path

from loguru import logger

from ui.actions import Action, ActionSpace, action_key
from ui.elements import Element, ElementMemory, detect_salient
from ui.graph import ScreenGraph
from ui.ocr import OcrReader, shared_reader
from ui.perception import ScreenMemory, ScreenNode
from ui.screens import screen_of
from ui.transitions import Transition, TransitionLog


class UiObserver:
    def __init__(self, adb=None, calibration=None, device: tuple[int, int] = (1080, 2400),
                 dry_run: bool = True, detect_interval: float = 0.5,
                 graph: ScreenGraph | None = None,
                 screens_path: str | Path = "memory/ui_screens.json",
                 elements_path: str | Path = "memory/ui_elements.json",
                 transitions_path: str | Path = "memory/ui_transitions.jsonl"):
        self.screens = ScreenMemory(screens_path)
        self.elements = ElementMemory(elements_path)
        self.log = TransitionLog(transitions_path)
        self.graph = graph if graph is not None else ScreenGraph()
        self.space = ActionSpace(adb=adb, calibration=calibration, device=device,
                                 dry_run=dry_run)
        self.ocr = shared_reader()
        self.current_texts: list = []
        self.detect_interval = max(0.0, float(detect_interval))
        #: OCR 更省：界面没变时至少间隔这么久才重跑（RapidOCR 较重）。
        self.ocr_interval = 2.0
        self._last_ocr = 0.0
        self._last_detect = 0.0
        self._last_screen_id = ""
        self.current: ScreenNode | None = None
        self.current_elements: list[Element] = []
        self._pending: dict | None = None

    # ------------------------------------------------------------------ 观察
    def observe(self, frame, coarse_screen: str = "") -> ScreenNode | None:
        """识别当前界面；完成上一动作的转移记录。返回界面节点（对局中返回 None）。"""
        if frame is None or coarse_screen == "in_game":
            self.current = None
            self.current_elements = []
            return None
        node = self.screens.identify(frame)
        changed = node.id != self._last_screen_id
        self._last_screen_id = node.id
        self.current = node
        if coarse_screen in ("lobby", "result", "cards"):
            self.graph.mark(node.id, coarse_screen)
        now = time.time()
        if changed or now - self._last_detect >= self.detect_interval or not self.current_elements:
            self._last_detect = now
            try:
                dets = detect_salient(frame)
                self.elements.observe(node.id, dets)
                self.current_elements = self.elements.elements(node.id)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[UI] 元素检测失败：{e}")
                self.current_elements = []
            # OCR 语义：读界面文字 -> 给界面起有意义的名字（节流：界面没变时每 ocr_interval 秒一次）。
            if changed or (now - self._last_ocr) >= self.ocr_interval:
                self._last_ocr = now
                try:
                    texts = self.ocr.read(frame)
                    self.current_texts = texts
                    name = screen_of(texts)
                    if name and node.name != name:
                        self.screens.rename(node.id, name)
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"[UI] OCR 失败：{e}")
                    self.current_texts = []
        if self._pending is not None:
            p = self._pending
            self.log.append(Transition(
                screen=p["screen"],
                action=p["action"],
                target=p["target"],
                result_screen=node.id,
                success=True,
                source=p.get("source", "agent"),
            ))
            self.graph.observe_transition(p["screen"], p.get("key", p["action"]), node.id)
            self._pending = None
        return node

    # ------------------------------------------------------------------ 操作
    def act(self, action: Action, source: str = "agent") -> dict:
        screen = self.current.id if self.current else ""
        name = ""
        if action.target:
            for e in self.current_elements:
                if e.name == action.target or e.eid == action.target:
                    name = e.name or e.eid
                    break
        res = self.space.execute(action, self.current_elements)
        key = action_key(action, name)
        if res.get("ok"):
            self._pending = {"screen": screen, "action": action.type,
                             "target": action.target or f"{action.x},{action.y}",
                             "key": key, "source": source}
        else:
            # 执行失败：不要当成成功边写进界面图，记一次失败。
            self._pending = None
            try:
                self.graph.observe_failure(screen, key)
            except Exception:
                pass
        return res

    def tap(self, target: str, source: str = "agent") -> dict:
        return self.act(Action(type="tap", target=target), source=source)

    def tap_text(self, keywords, source: str = "agent") -> dict:
        """按界面上的文字（如「领取/确定/表情」）定位并点击。"""
        if isinstance(keywords, str):
            keywords = [keywords]
        tb = OcrReader.find(self.current_texts, list(keywords))
        if tb is None:
            return {"ok": False, "detail": "text-not-found"}
        return self.act(Action(type="tap", x=tb.cx, y=tb.cy), source=source)

    def find_text(self, keywords):
        """返回界面上的文字框（不点击）。"""
        if isinstance(keywords, str):
            keywords = [keywords]
        return OcrReader.find(self.current_texts, list(keywords))

    def scroll(self, direction: str = "down", distance: float = 0.4,
               region: list[float] | None = None, source: str = "agent") -> dict:
        return self.act(Action(type="scroll", direction=direction,
                               distance=distance, region=region), source=source)

    def back(self, source: str = "agent") -> dict:
        return self.act(Action(type="back"), source=source)

    # ------------------------------------------------------------------ 维护
    def summary(self) -> dict:
        g = self.graph.stats()
        return {
            "screens": self.screens.count(),
            "elements": self.elements.count(),
            "edges": g.get("edges", 0),
            "named": g.get("nodes_named", 0),
            "current": self.current.display() if self.current else "",
            "known": [n.display() for n in self.screens.known()[:10]],
            "texts": len(self.current_texts),
        }

    def close(self) -> None:
        for obj in (self.screens, self.elements, self.graph):
            try:
                obj.flush()
            except Exception:
                pass
