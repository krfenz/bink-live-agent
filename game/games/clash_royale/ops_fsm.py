"""皇室战争基本操作状态机（“肌肉记忆”）。

只负责**基本操作**：点对战、等匹配、进对局、结算回大厅。
按钮用 ``calibration.json`` 里的**固定坐标**，不靠识图定位——
识图只用来判断「现在处于哪个界面」。

    大厅  --点对战-->  匹配中  --检测到对局-->  对局中  --检测到结算-->  结算  --点关闭-->  大厅

对局里的「下牌」由决策树负责（同样用固定坐标），两者合起来就是肌肉记忆。
"""

from __future__ import annotations

import time

from loguru import logger


class OpsState:
    LOBBY = "lobby"
    MATCHMAKING = "matchmaking"
    IN_MATCH = "in_match"
    RESULT = "result"
    CARDS = "cards"
    UNKNOWN = "unknown"


class OpsFSM:
    def __init__(self, executor, calibration, click_interval: float = 6.0, popup_after: float = 10.0,
                 skills=None, explorer=None, deck_labeler=None, learn_cards: bool = False,
                 auto_battle: bool = True):
        self.executor = executor
        self.cal = calibration
        self.skills = skills
        self.explorer = explorer
        self.deck_labeler = deck_labeler
        self.learn_cards = learn_cards
        self.auto_battle = auto_battle
        self.click_interval = click_interval
        self.popup_after = popup_after
        self.state = OpsState.UNKNOWN
        self._last_click = 0.0
        self._last_known = time.time()
        self._popup_tries = 0
        self._cards_done = not learn_cards
        self._cards_phase = ""
        self._cards_t = 0.0
        self._last_popup = 0.0

    #: 常见弹窗/结算的「确定类」按钮文字（点掉它们回到正常界面）。
    POPUP_BUTTONS = ("确定", "领取", "继续", "好的", "关闭", "知道了")

    def dismiss_popup(self, frame=None, throttle: float = 2.0) -> bool:
        """认不出的界面（弹窗/奖励/结算）上，OCR 找「确定类」按钮点掉。

        不依赖具体弹窗版式——**所有界面都能自己回到正常流程**。节流避免每帧 OCR。
        """
        if frame is None:
            return False
        now = time.time()
        if now - self._last_popup < throttle:
            return False
        self._last_popup = now
        try:
            from ui.ocr import shared_reader

            texts = shared_reader().read(frame)
        except Exception:
            return False
        for want in self.POPUP_BUTTONS:
            for t in texts:
                if (t.text or "").strip() == want:
                    x, y = int(t.cx * 1080), int(t.cy * 2400)
                    if getattr(self.executor, "dry_run", False):
                        logger.info(f"[操作FSM干跑] 关弹窗点「{want}」({x},{y})")
                        return True
                    try:
                        self.executor.adb.tap(x, y)
                        logger.info(f"[操作FSM] 关弹窗：点「{want}」({x},{y})")
                        return True
                    except Exception:
                        return False
        return False

    def _can_click(self) -> bool:
        now = time.time()
        if now - self._last_click < self.click_interval:
            return False
        self._last_click = now
        return True

    def _tap(self, name: str, frame=None) -> bool:
        if self.skills is not None:
            x, y = self.skills.resolve(name)
        else:
            x, y = self.cal.px(self.cal.buttons[name])
        if getattr(self.executor, "dry_run", False):
            logger.info(f"[操作FSM干跑] 点「{name}」({x},{y})")
            return True
        try:
            self.executor.adb.tap(x, y)
            logger.info(f"[操作FSM] 点「{name}」({x},{y})")
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[操作FSM] 点「{name}」失败：{e}")
            return False

    def in_match(self) -> None:
        self.state = OpsState.IN_MATCH

    def on_match_end(self) -> None:
        self.state = OpsState.RESULT

    #: 对局内「表情」按钮（左下角气泡）与表情选项（1080×2400 归一化实测/待标定）
    EMOTE_BTN = (0.075, 0.815)
    EMOTE_PICK = [(0.17, 0.66), (0.31, 0.66), (0.45, 0.66), (0.59, 0.66),
                  (0.73, 0.66), (0.87, 0.66)]

    def emote(self, idx: int = 0) -> bool:
        """发表情：点左下角气泡打开表情栏 -> 选一个。"""
        if getattr(self.executor, "dry_run", False):
            logger.info(f"[操作FSM干跑] 发表情 idx={idx}")
            return True
        try:
            bx, by = self.cal.px(self.EMOTE_BTN)
            self.executor.adb.tap(bx, by)
            time.sleep(0.7)
            px, py = self.cal.px(self.EMOTE_PICK[idx % len(self.EMOTE_PICK)])
            self.executor.adb.tap(px, py)
            logger.info(f"[操作FSM] 发表情 idx={idx}")
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[操作FSM] 发表情失败：{e}")
            return False

    def _observe(self, name: str, frame) -> None:
        """没学会的按钮，每帧都识图学一次（加速自学习）。"""
        if self.skills is not None and not self.skills.is_learned(name):
            self.skills.resolve(name, frame)

    #: 底部导航「卡牌」坐标（1080×2400 实测）
    CARDS_NAV = (302, 2330)

    def _start_cards(self, frame=None) -> None:
        """开局：自己进配卡界面学卡牌。"""
        self.state = OpsState.CARDS
        self._cards_phase = "open"
        self._cards_t = time.time()
        if getattr(self.executor, "dry_run", False):
            logger.info("[操作FSM干跑] 进配卡界面学卡牌")
            return
        try:
            self.executor.adb.tap(*self.CARDS_NAV)
            logger.info(f"[操作FSM] 点「卡牌」{self.CARDS_NAV} 去学卡牌")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[操作FSM] 进配卡界面失败：{e}")

    def _tick_cards(self, frame) -> None:
        now = time.time()
        if self._cards_phase == "open":
            if now - self._cards_t >= 2.5:
                if self.deck_labeler is not None and frame is not None:
                    try:
                        self.deck_labeler.learn()
                    except Exception as e:  # noqa: BLE001
                        logger.warning(f"[操作FSM] 学卡牌失败：{e}")
                self._cards_phase = "back"
                self._cards_t = now
                self._tap("battle_nav", frame)
            return
        if self._cards_phase == "back" and now - self._cards_t >= 2.0:
            self._cards_done = True
            self.state = OpsState.MATCHMAKING
            self._last_known = now

    def update(self, screen: str, frame=None) -> None:
        """screen: 'lobby' / 'in_game' / 'result' / 'unknown'（只判状态，不定位）。

        传了 frame 时，若对应按钮还没学会，会顺带识图学习（见 SkillMemory）。
        """
        # 开局先学卡牌：自己进配卡界面记住卡组（优先于探索和对战）。
        if self.state == OpsState.CARDS:
            self._tick_cards(frame)
            return
        if screen == "lobby" and self.learn_cards and not self._cards_done:
            self._start_cards(frame)
            return

        # 探索器：闲暇时它自己点开各界面、记录并返回。
        if self.explorer is not None and self.explorer.step(screen, frame):
            return

        if screen in ("in_game", "lobby", "result"):
            self._popup_tries = 0

        if screen == "in_game":
            self.state = OpsState.IN_MATCH
            self._last_known = time.time()
            return

        if screen == "lobby":
            self.state = OpsState.MATCHMAKING
            self._last_known = time.time()
            self._observe("battle", frame)
            if self.auto_battle and self._can_click():
                self._tap("battle", frame)
            return

        if screen == "result":
            self.state = OpsState.RESULT
            self._last_known = time.time()
            self._observe("dismiss", frame)
            if self._can_click():
                self._tap("dismiss", frame)
            return

        # unknown：先 OCR 找「确定类」按钮把弹窗/结算点掉（认识所有界面）；再点导航回大厅。
        if self.dismiss_popup(frame):
            return
        if time.time() - self._last_known > self.popup_after and self._can_click():
            self._tap(["battle_nav", "dismiss", "popup_x"][self._popup_tries % 3], frame)
            self._popup_tries += 1
