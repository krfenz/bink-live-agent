"""场上单位检测（bink 自训 YOLOv8 ONNX，对标 KataCR 的 YOLOv8）。

类别 = 单位索引 × 2 + 阵营（0=我 / 1=敌），与 part2 标签一致；坐标归一化后经
:func:`geometry.norm_to_cell` 落到 18×32 网格。模型懒加载、可 ``release()``。

**未知单位**：模型是固定类别、没有"其它"类。于是：
* 最高类置信 **≥ ``known_conf``** → 判为该单位；
* ``min_conf`` ≤ 置信 < ``known_conf`` → 判为 ``unknown``（保留框，``meta.guess`` 记最像的类），
  并（可选）把卡面裁图落盘到 ``unknown_dir``，供后续打标/重训（自学习）。
这样"看到有个东西但认不出"不会被静默丢弃。
"""

from __future__ import annotations

import time
from pathlib import Path

from ...geometry import norm_to_cell
from ..types import Observation
from .base import BaseDetector

#: 自训检测器（train_cr.py 导出）
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "vision" / "assets" / "cr_det.onnx"
#: 未知单位裁图落盘目录（bink/game/io/unknown_units）
DEFAULT_UNKNOWN_DIR = Path(__file__).resolve().parents[4] / "io" / "unknown_units"

#: UI / 非战斗类（归一化名）：不当成单位输出（圣水、时钟、文字、表情…）
UI_CLASSES = {
    "bar_level", "clock", "elixir", "text", "emote", "dirt",
    "evolution_symbol", "ice_spirit_evolution_symbol",
}

#: 血条类：**单独作为 kind="bar" 输出**（对齐参考 `StateBuilder.BarItem`：用检测到的
#: 血条框裁 bar1/bar2 图像，而不是在单位框上方猜一条带）。
BAR_CLASSES = {
    "bar", "king_tower_bar", "tower_bar",
    "dagger_duchess_tower_bar", "skeleton_king_bar",
}

#: 竞技场纵向/横向范围（归一化，含少量余量）。范围外是手牌条 / 底部导航 / 弹窗等 UI，
#: 模型偶发把它们误检成单位——直接丢弃，避免污染敌我单位计数与决策。
ARENA_X = (0.02, 0.98)
ARENA_Y = (0.06, 0.79)


class YoloUnitDetector(BaseDetector):
    name = "yolo_units"

    def __init__(self, model_path: str | Path | None = None, min_conf: float = 0.20,
                 iou: float = 0.45, known_conf: float = 0.50,
                 save_unknown: bool = True, unknown_dir: str | Path | None = None,
                 unknown_min_interval: float = 0.5):
        self._model_path = str(model_path or DEFAULT_MODEL)
        self.min_conf = float(min_conf)
        self.iou = float(iou)
        #: 置信 ≥ 此值才敢报"确定是某单位"；否则报 unknown。
        self.known_conf = float(known_conf)
        self.save_unknown = bool(save_unknown)
        self.unknown_dir = Path(unknown_dir or DEFAULT_UNKNOWN_DIR)
        self._unknown_last = 0.0
        self._unknown_min_interval = float(unknown_min_interval)
        self.unit_list: list[str] = []
        self._det = None
        self._failed = False

    def load(self) -> None:
        if self._det is not None or self._failed:
            return
        from ... import katacr_data
        from ...vision.katacr_gen.label_list import unit_list
        from ...vision.yolo.yolo_onnx import YoloOnnx

        # 统一到 bink 命名（连字符->下划线、进化单位归一、别名对齐），
        # 与 crbot 后端 / sar.unit_index 完全一致，两套检测器可互换。
        self.unit_list = [katacr_data.norm_unit(n) for n in unit_list]
        self._det = YoloOnnx(self._model_path, conf=self.min_conf, iou=self.iou)

    def detect(self, frame) -> list[Observation]:
        if self._failed:
            return []
        if self._det is None:
            try:
                self.load()
            except Exception:
                self._failed = True
                return []
        try:
            dets = self._det.detect(frame)
        except Exception:
            return []
        out: list[Observation] = []
        for cls, conf, (x0, y0, x1, y1) in dets:
            idx = cls // 2
            if not (0 <= idx < len(self.unit_list)):
                continue
            name = self.unit_list[idx]
            if name in UI_CLASSES:
                continue
            team = "ally" if cls % 2 == 0 else "enemy"
            bbox = (round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3))
            if name in BAR_CLASSES:
                # 血条框：单独输出，供 fuse 按参考方式裁 bar1/bar2。
                out.append(Observation(kind="bar", value=name, conf=round(conf, 2),
                                       bbox=bbox, team=team, source=self.name))
                continue
            known = conf >= self.known_conf
            nx, ny = (x0 + x1) / 2, (y0 + y1) / 2
            if not (ARENA_X[0] <= nx <= ARENA_X[1] and ARENA_Y[0] <= ny <= ARENA_Y[1]):
                # 竞技场外（手牌条/导航/UI）不是场上单位，丢掉。
                continue
            obs = Observation(
                kind="unit",
                value=name if known else "unknown",
                conf=round(conf, 2),
                bbox=(round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)),
                team=team, source=self.name,
                grid=norm_to_cell(nx, ny),
                meta={"x": round(nx, 4), "y": round(ny, 4),
                      "guess": name, "known": known},
            )
            out.append(obs)
            if not known and self.save_unknown:
                self._save_unknown(frame, obs)
        return out

    def _save_unknown(self, frame, obs: Observation) -> None:
        """把"认不出"的单位裁图落盘（节流），供后续人工/自动打标。"""
        now = time.time()
        if now - self._unknown_last < self._unknown_min_interval:
            return
        self._unknown_last = now
        try:
            from PIL import Image

            x0, y0, x1, y1 = obs.bbox
            H, W = frame.shape[:2]
            crop = frame[max(0, int(y0 * H)):int(y1 * H), max(0, int(x0 * W)):int(x1 * W)]
            if crop.size == 0:
                return
            self.unknown_dir.mkdir(parents=True, exist_ok=True)
            guess = obs.meta.get("guess", "?")
            Image.fromarray(crop).save(
                self.unknown_dir / f"unk_{int(now * 1000)}_{obs.team}_{guess}_{obs.conf}.png")
        except Exception:
            pass

    def release(self) -> None:
        self._det = None


__all__ = ["YoloUnitDetector", "DEFAULT_MODEL", "UI_CLASSES"]
