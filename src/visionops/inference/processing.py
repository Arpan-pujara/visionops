"""Pre/post-processing for YOLO11 detection heads (Ultralytics export format).

YOLO11 ONNX/TensorRT output: ``(B, 4 + num_classes, num_anchors)`` - cx, cy, w, h followed by
per-class sigmoid scores (no separate objectness term, unlike YOLOv5).

Everything here is pure numpy so it runs identically against ONNX Runtime, TensorRT and Triton,
and is unit-testable without a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from visionops.schemas import Detections


@dataclass(slots=True)
class LetterboxMeta:
    scale: float
    pad_x: float
    pad_y: float
    orig_w: int
    orig_h: int


def letterbox(
    image: np.ndarray, size: int = 640, color: int = 114
) -> tuple[np.ndarray, LetterboxMeta]:
    """Resize keeping aspect ratio and pad to ``size x size``. Returns HxWx3 uint8 + meta."""
    import cv2

    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (size - nw) / 2, (size - nh) / 2
    top, left = round(pad_y - 0.1), round(pad_x - 0.1)
    out = np.full((size, size, 3), color, dtype=np.uint8)
    out[top : top + nh, left : left + nw] = resized
    return out, LetterboxMeta(scale, left, top, w, h)


def to_tensor(images: list[np.ndarray], fp16: bool = False) -> np.ndarray:
    """BGR HxWx3 uint8 list -> NCHW RGB float in [0,1]."""
    batch = np.stack(images)[..., ::-1]  # BGR->RGB
    batch = np.ascontiguousarray(batch.transpose(0, 3, 1, 2))
    dtype = np.float16 if fp16 else np.float32
    return batch.astype(dtype) / dtype(255.0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy NMS. boxes (N,4) xyxy. Returns kept indices sorted by score desc."""
    if boxes.size == 0:
        return np.zeros((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes.T
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def decode_yolo11(
    output: np.ndarray,
    meta: LetterboxMeta,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    max_det: int = 300,
) -> Detections:
    """Decode a single image's raw head output ``(4+nc, A)`` into pixel-space detections."""
    preds = output.astype(np.float32, copy=False).T  # (A, 4+nc)
    cls_scores = preds[:, 4:]
    class_ids = cls_scores.argmax(axis=1)
    scores = cls_scores[np.arange(len(preds)), class_ids]
    keep = scores >= conf_threshold
    if not keep.any():
        return Detections.empty()
    preds, scores, class_ids = preds[keep], scores[keep], class_ids[keep]

    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)

    # Class-aware NMS in one pass: offset boxes per class so different classes never overlap.
    offsets = class_ids[:, None].astype(np.float32) * 7680.0
    idx = nms(boxes + offsets, scores, iou_threshold)[:max_det]
    boxes, scores, class_ids = boxes[idx], scores[idx], class_ids[idx]

    # Undo letterbox.
    boxes[:, [0, 2]] -= meta.pad_x
    boxes[:, [1, 3]] -= meta.pad_y
    boxes /= meta.scale
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, meta.orig_w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, meta.orig_h)
    return Detections(
        boxes.astype(np.float32), scores.astype(np.float32), class_ids.astype(np.int32)
    )
