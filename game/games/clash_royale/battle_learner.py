"""对局自学：自己打，边打边把卡面认全。

思路（自监督，不需要人工标注）：

* 对局里每帧读手牌，**认得出的卡**把该槽卡面存成样本 -> 样本够了取均值**精修模板**；
* **认不出的槽**存进 ``_unknown`` 池；卡组一共 8 张、已认出 7 张时，
  认不出的那张必然是卡组里缺的那张 -> 用它把未知池**自动命名**成缺的卡，补上模板。

于是 bink 自己打几局，就能把 8 张卡的对局模板都学齐，之后手牌全认得。
学到的写进 **bink 记忆**。
"""

from __future__ import annotations

import heapq
import os
import time
from pathlib import Path

import numpy as np
from loguru import logger

from common.resource_guard import guard

ROOT = Path(__file__).resolve().parents[3]  # bink/
DEFAULT_SAMPLES = ROOT / "game" / "io" / "card_samples"
CARDS_DIR = Path(__file__).resolve().parent / "vision" / "assets" / "cards"

#: 样本统一尺寸（与手牌 ROI 一致）
SAMPLE_SIZE = (200, 310)

#: 每个卡槽目录最多保留的样本数（防死机关键：有上限，不再无限增长）
MAX_SAMPLES_PER_DIR = 40
#: 重建时每类最多读取的样本数
MAX_LOAD_SAMPLES = 120


class BattleLearner:
    def __init__(self, deck, memory=None, samples_dir: str | Path | None = None,
                 min_samples: int = 6, distinct: float = 0.55, batch: int = 180,
                 max_per_dir: int = MAX_SAMPLES_PER_DIR, overwrite: bool = False):
        self.deck = list(deck)
        self.memory = memory
        self.dir = Path(samples_dir or DEFAULT_SAMPLES)
        self.min_samples = min_samples
        self.distinct = distinct
        self.batch = batch
        self.max_per_dir = max(1, int(max_per_dir))
        #: 是否用样本均值覆盖已有模板（默认否，防止错误样本污染好模板）。
        self.overwrite = overwrite
        self.enabled = True
        self._seen = 0
        self._prev_hand: list[str] = []
        self._guard_warned = False
        self._prune_existing()

    # ------------------------------------------------------------------ 清理
    def _prune_existing(self) -> None:
        """启动时清理历史堆积：每个目录只留最新 ``max_per_dir`` 张。"""
        try:
            if not self.dir.exists():
                return
            for d in self.dir.iterdir():
                if d.is_dir():
                    self._trim_to(d, self.max_per_dir)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[对战自学] 清理旧样本失败：{e}")

    @staticmethod
    def _recent_files(d: Path, limit: int) -> list[Path]:
        """取目录里最新的 limit 个文件（用小顶堆，不全量排序）。"""
        heap: list[tuple[float, str]] = []
        try:
            with os.scandir(d) as it:
                for entry in it:
                    if not entry.is_file() or not entry.name.endswith(".png"):
                        continue
                    try:
                        mt = entry.stat().st_mtime
                    except OSError:
                        continue
                    if len(heap) < limit:
                        heapq.heappush(heap, (mt, entry.path))
                    elif mt > heap[0][0]:
                        heapq.heapreplace(heap, (mt, entry.path))
        except OSError:
            return []
        return [Path(p) for _, p in sorted(heap, reverse=True)]

    def _trim_to(self, d: Path, keep_n: int) -> None:
        """只保留最新 keep_n 张，其余全删（一次全目录扫描，目录已很小）。"""
        keep = {str(p) for p in self._recent_files(d, max(0, keep_n))}
        try:
            with os.scandir(d) as it:
                for entry in it:
                    if not entry.is_file() or not entry.name.endswith(".png"):
                        continue
                    if entry.path in keep:
                        continue
                    try:
                        os.remove(entry.path)
                    except Exception:
                        pass
        except OSError:
            pass

    def _enforce_cap(self, d: Path) -> None:
        """写新样本前先腾位，保证目录数量不超上限。"""
        self._trim_to(d, self.max_per_dir - 1)

    # ------------------------------------------------------------------ 采集
    def observe(self, frame, hand) -> None:
        """对局里每帧调用：把 4 个手牌槽的卡面按「认得/认不出」分别存样本。"""
        if frame is None or not hand or not self.enabled:
            return
        if guard.should_pause_writes():
            if not self._guard_warned:
                logger.warning("[对战自学] 系统资源告急，已暂停写样本以防卡死。")
                self._guard_warned = True
            return
        self._guard_warned = False
        from PIL import Image

        from .vision.cards_ncc import DEFAULT_SLOTS, HAND_HALF_H, HAND_HALF_W, REF_WIDTH

        h, w = frame.shape[:2]
        scale = w / REF_WIDTH
        hw = max(2, int(round(HAND_HALF_W * scale)))
        hh = max(2, int(round(HAND_HALF_H * scale)))
        prev = self._prev_hand or []
        for i, (nx, ny) in enumerate(DEFAULT_SLOTS):
            card = hand[i] if i < len(hand) else "unknown"
            x, y = int(nx * w), int(ny * h)
            box = (x - hw, y - hh, x + hw, y + hh)
            if box[0] < 0 or box[1] < 0 or box[2] > w or box[3] > h:
                continue
            crop = frame[box[1]:box[3], box[0]:box[2]]
            # 防污染 1：纯色/背景（方差过低）不采。
            if crop.size == 0 or float(crop.std()) < 8.0:
                continue
            if card and card != "unknown":
                # 防污染 2：共识门控——连续两帧同槽同卡才认，避免误识别写错模板。
                if i < len(prev) and prev[i] != card:
                    continue
                name = card
            else:
                name = "_unknown"
            d = self.dir / name
            d.mkdir(parents=True, exist_ok=True)
            self._enforce_cap(d)
            Image.fromarray(crop).save(d / f"{int(time.time() * 1000)}_{i}.png")
            self._seen += 1
        self._prev_hand = list(hand)
        if self._seen >= self.batch:
            self._seen = 0
            self.rebuild()

    # ------------------------------------------------------------------ 重建
    def rebuild(self) -> dict:
        if not self.enabled or guard.critical:
            return {"updated": [], "learned": ""}
        from PIL import Image

        from .vision.cards_ncc import _ncc, _prep

        known = {}
        if CARDS_DIR.exists():
            for p in CARDS_DIR.glob("*.png"):
                try:
                    known[p.stem] = _prep(Image.open(p))
                except Exception:  # noqa: BLE001
                    pass

        updated = []
        # 1) 已知卡：样本均值 -> 精修模板
        recognized = set()
        for d in sorted(self.dir.glob("*")):
            if not d.is_dir() or d.name == "_unknown":
                continue
            samples = self._load(d)
            if len(samples) < self.min_samples:
                continue
            recognized.add(d.name)
            path = CARDS_DIR / f"{d.name}.png"
            # 防污染：默认不覆盖已有模板，只补新的（避免坏样本把好模板改坏）。
            if self.overwrite or not path.exists():
                self._save_mean(samples, path)
                updated.append(d.name)

        # 2) 未知池：挑出跟所有已知模板都不像的，若卡组只剩一张没在对局里认出过 -> 判为它
        learned = ""
        missing = [c for c in self.deck if c not in recognized]
        unk = self._load(self.dir / "_unknown")
        if len(unk) >= self.min_samples and len(missing) == 1:
            novel = []
            for s in unk:
                g = _prep(Image.fromarray(s.astype(np.uint8)))
                best = max((_ncc(g, t) for t in known.values()), default=-1.0)
                if best < self.distinct:
                    novel.append(s)
            if len(novel) >= self.min_samples:
                self._save_mean(np.stack(novel), CARDS_DIR / f"{missing[0]}.png")
                learned = missing[0]
                updated.append(learned)
                logger.info(f"[对战自学] 对局里唯一没认出的「{learned}」，用 {len(novel)} 个样本补上模板")
                self._remember(learned, len(novel))
                self._clear(self.dir / "_unknown")

        if updated:
            logger.info(f"[对战自学] 重建模板：{sorted(set(updated))}")
        return {"updated": sorted(set(updated)), "learned": learned}

    # ------------------------------------------------------------------ 工具
    def _load(self, d: Path) -> np.ndarray:
        from PIL import Image

        if not d.exists():
            return np.zeros((0, SAMPLE_SIZE[1], SAMPLE_SIZE[0], 3), dtype=np.float32)
        arrs = []
        for p in self._recent_files(d, MAX_LOAD_SAMPLES):
            try:
                im = Image.open(p).convert("RGB").resize(SAMPLE_SIZE, Image.BILINEAR)
                arrs.append(np.asarray(im, dtype=np.float32))
            except Exception:  # noqa: BLE001
                pass
        return np.stack(arrs) if arrs else np.zeros((0, *SAMPLE_SIZE[::-1], 3), dtype=np.float32)

    def _save_mean(self, samples: np.ndarray, path: Path) -> None:
        from PIL import Image

        mean = np.mean(samples, axis=0).astype(np.uint8)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mean).save(path)

    def _clear(self, d: Path) -> None:
        for p in d.glob("*.png"):
            try:
                p.unlink()
            except Exception:  # noqa: BLE001
                pass

    def stats(self) -> dict:
        out = {}
        for d in self.dir.glob("*"):
            if d.is_dir():
                out[d.name] = len(list(d.glob("*.png")))
        return out

    def _remember(self, card: str, n: int) -> None:
        if self.memory is None:
            return
        try:
            self.memory.add(
                "assistant",
                f"对局自学：用 {n} 个样本认出了「{card}」的对局卡面，已补进卡牌模板。",
                source="game_battle",
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[对战自学] 写 bink 记忆失败：{e}")
