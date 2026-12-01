"""用 part2 真实帧训练 YOLOv8 单位/塔检测器（对标 KataCR 的 YOLOv8）。

* 数据：``game/io/datasets/cr_yolo``（由 ``prepare_part2.py`` 从 part2 真实帧生成，阵营折进类别）
* 模型：``yolov8s``（预训练迁移；外网可达时用 ``.pt``，否则回退 ``.yaml`` 从零）
* 超参：参照 KataCR ``yolov8/ClashRoyale.yaml``（mosaic=0 / degrees=5 / scale=0.2 / rect）
* 产出：``runs/detect/.../weights/best.pt`` + 导出 ``vision/assets/cr_det.onnx``

用法::

    python -m game.games.clash_royale.vision.yolo.train_cr --epochs 80
"""

from __future__ import annotations

from pathlib import Path

from loguru import logger

ROOT = Path(__file__).resolve().parents[5]          # bink/
DATA_YAML = ROOT / "game" / "io" / "datasets" / "cr_yolo" / "data.yaml"
RUNS_DIR = ROOT / "game" / "io" / "datasets" / "cr_yolo" / "runs"
ONNX_OUT = Path(__file__).resolve().parent.parent / "assets" / "cr_det.onnx"


def train(epochs: int = 80, imgsz: int = 640, batch: int = 16, model: str = "yolov8s.pt",
          device: str = "0", workers: int = 4, resume: bool = False) -> dict:
    from ultralytics import YOLO

    if not DATA_YAML.exists():
        return {"ok": False, "detail": f"缺数据配置 {DATA_YAML}，先跑 prepare_part2"}
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    yolo = YOLO(model)
    yolo.train(
        data=str(DATA_YAML), epochs=epochs, imgsz=imgsz, batch=batch, device=device,
        workers=workers, project=str(RUNS_DIR), name="cr_units", exist_ok=True, resume=resume,
        # 参照 KataCR 的检测增强（真实帧，不用 mosaic 拼图）。
        rect=True, mosaic=0.0, degrees=5.0, translate=0.05, scale=0.2,
        fliplr=0.5, patience=15, seed=0, deterministic=True,
    )
    best = RUNS_DIR / "cr_units" / "weights" / "best.pt"
    ok = best.exists()
    if ok:
        try:
            export_onnx(best)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[YOLO] 导出 ONNX 失败：{e}")
    return {"ok": ok, "best": str(best), "onnx": str(ONNX_OUT) if ONNX_OUT.exists() else ""}


def export_onnx(weights: Path, imgsz: int = 640) -> Path:
    from ultralytics import YOLO

    ONNX_OUT.parent.mkdir(parents=True, exist_ok=True)
    YOLO(str(weights)).export(format="onnx", imgsz=imgsz, opset=17, simplify=True,
                              dynamic=False)
    src = Path(weights).with_suffix(".onnx")
    if src.exists():
        src.replace(ONNX_OUT)
    logger.info(f"[YOLO] ONNX -> {ONNX_OUT}")
    return ONNX_OUT


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="训练 CR 单位/塔检测器 (YOLOv8)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    print(train(epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, model=a.model,
                device=a.device, workers=a.workers, resume=a.resume))


if __name__ == "__main__":
    main()
