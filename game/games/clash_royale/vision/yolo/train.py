"""训练/微调 YOLO（需要 ``ultralytics``）。

    pip install ultralytics
    python -m game.games.clash_royale.vision.yolo.train

会读取 ``game/io/yolo`` 下 collect.py 采集的数据训练，权重输出到 ``game/io/yolo/runs``。
训练好的 ``best.pt`` 可导出 ONNX 替换 crbot 的老师模型。
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
YOLO_DIR = ROOT / "game" / "io" / "yolo"


def write_dataset_yaml() -> Path:
    from ..crbot.constants import DETECTOR_UNITS

    names = [u.name for u in DETECTOR_UNITS]
    yaml_path = YOLO_DIR / "dataset.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"path: {YOLO_DIR.as_posix()}",
        "train: images",
        "val: images",
        f"nc: {len(names)}",
        "names:",
    ]
    lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def main():
    data = write_dataset_yaml()
    print("dataset:", data)
    try:
        from ultralytics import YOLO  # type: ignore
    except Exception as e:  # noqa: BLE001
        raise SystemExit("未安装 ultralytics：pip install ultralytics") from e
    model = YOLO("yolov8n.pt")
    model.train(data=str(data), epochs=50, imgsz=640, project=str(YOLO_DIR / "runs"))


if __name__ == "__main__":
    main()
