"""YOLOv8 ONNX 推理（onnxruntime / DirectML，运行时不依赖 ultralytics）。

给感知层用：把 bink 自训的 ``cr_det.onnx``（310 类 = 155 单位 × 2 阵营）跑在 GPU 上，
输出**归一化框** + 类别 + 置信度。含 letterbox 预处理与 numpy NMS。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def letterbox(img: np.ndarray, new_shape: tuple[int, int] = (640, 640),
              color: int = 114) -> tuple[np.ndarray, float, tuple[int, int]]:
    """等比缩放 + 居中填充（YOLO 口径），返回 ``(图, 比例, (左,上) 填充)``。"""
    from PIL import Image

    h, w = img.shape[:2]
    nw, nh = new_shape
    r = min(nw / w, nh / h)
    uw, uh = int(round(w * r)), int(round(h * r))
    if (uw, uh) != (w, h):
        img = np.asarray(Image.fromarray(img).resize((uw, uh), Image.BILINEAR))
    dw, dh = (nw - uw) / 2, (nh - uh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = np.full((nh, nw, 3), color, np.uint8)
    out[top:top + uh, left:left + uw] = img
    return out, r, (left, top)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    idxs = scores.argsort()[::-1]
    keep: list[int] = []
    while idxs.size:
        i = int(idxs[0])
        keep.append(i)
        if idxs.size == 1:
            break
        rest = idxs[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ai = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        aj = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (ai + aj - inter + 1e-9)
        idxs = rest[iou <= iou_thr]
    return keep


class YoloOnnx:
    """YOLOv8 检测：``detect(frame_rgb) -> [(cls, conf, (x0,y0,x1,y1))]``（归一化框）。"""

    def __init__(self, model_path: str | Path, conf: float = 0.3, iou: float = 0.45,
                 imgsz: int = 640):
        from common.ort_runtime import create_session

        self.sess = create_session(str(model_path))
        self.inp = self.sess.get_inputs()[0].name
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)

    def detect(self, frame: np.ndarray) -> list[tuple[int, float, tuple[float, float, float, float]]]:
        if frame is None:
            return []
        h, w = frame.shape[:2]
        img, r, (dw, dh) = letterbox(frame, (self.imgsz, self.imgsz))
        x = img.astype(np.float32) / 255.0
        x = x.transpose(2, 0, 1)[None, ...]
        out = np.asarray(self.sess.run(None, {self.inp: x})[0])
        if out.ndim == 3:
            out = out[0]
        if out.shape[0] < out.shape[1]:        # (4+nc, N) -> (N, 4+nc)
            out = out.T
        boxes = out[:, :4]
        scores = out[:, 4:]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(cls)), cls]
        m = conf >= self.conf
        boxes, cls, conf = boxes[m], cls[m], conf[m]
        if len(boxes) == 0:
            return []
        cx, cy, bw, bh = boxes.T
        xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        offset = cls.astype(np.float32) * 4096.0     # 分类别 NMS
        keep = _nms(xyxy + offset[:, None], conf, self.iou)
        xyxy, cls, conf = xyxy[keep], cls[keep], conf[keep]
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - dw) / r / w
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - dh) / r / h
        return [(int(c), float(p), tuple(float(v) for v in b))
                for c, p, b in zip(cls, conf, xyxy)]


__all__ = ["YoloOnnx", "letterbox"]
