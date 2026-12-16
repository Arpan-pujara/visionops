import numpy as np

from visionops.analytics.geometry import point_in_polygon, points_in_polygon
from visionops.inference.processing import LetterboxMeta, decode_yolo11, letterbox, nms, to_tensor

SQUARE = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
L_SHAPE = np.array([[0, 0], [10, 0], [10, 4], [4, 4], [4, 10], [0, 10]], dtype=float)


def test_point_in_polygon_square():
    assert point_in_polygon(5, 5, SQUARE)
    assert not point_in_polygon(11, 5, SQUARE)
    assert not point_in_polygon(-1, -1, SQUARE)


def test_point_in_concave_polygon():
    assert point_in_polygon(2, 8, L_SHAPE)
    assert not point_in_polygon(8, 8, L_SHAPE)  # the notch


def test_points_in_polygon_vectorised_and_empty():
    pts = np.array([[5, 5], [20, 20], [1, 9]], dtype=float)
    assert points_in_polygon(pts, SQUARE).tolist() == [True, False, True]
    assert points_in_polygon(np.zeros((0, 2)), SQUARE).shape == (0,)


def test_letterbox_shape_and_meta():
    img = np.zeros((720, 1280, 3), np.uint8)
    out, meta = letterbox(img, 640)
    assert out.shape == (640, 640, 3)
    assert meta.scale == 0.5
    assert meta.pad_x == 0 and meta.pad_y == 140
    t = to_tensor([out])
    assert t.shape == (1, 3, 640, 640) and t.dtype == np.float32 and t.max() <= 1.0
    assert to_tensor([out], fp16=True).dtype == np.float16


def test_nms_suppresses_overlaps():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    assert nms(boxes, scores, 0.5).tolist() == [0, 2]
    assert nms(np.zeros((0, 4)), np.zeros(0), 0.5).size == 0


def _head(entries, nc=3, anchors=50):
    """Build a fake YOLO11 head output (4+nc, A) with given (cx,cy,w,h,cls,score) entries."""
    out = np.zeros((4 + nc, anchors), np.float32)
    for i, (cx, cy, w, h, c, s) in enumerate(entries):
        out[:4, i] = [cx, cy, w, h]
        out[4 + c, i] = s
    return out


def test_decode_undoes_letterbox():
    meta = LetterboxMeta(scale=0.5, pad_x=0, pad_y=140, orig_w=1280, orig_h=720)
    # Object at original (200..400, 100..500) -> letterboxed (100..200, 190..390)
    head = _head([(150, 290, 100, 200, 0, 0.9), (150, 290, 100, 200, 0, 0.5)])
    dets = decode_yolo11(head, meta, conf_threshold=0.25, iou_threshold=0.45)
    assert len(dets) == 1  # duplicate suppressed
    np.testing.assert_allclose(dets.boxes[0], [200, 100, 400, 500], atol=1e-3)
    assert dets.class_ids[0] == 0 and abs(dets.scores[0] - 0.9) < 1e-6


def test_decode_class_aware_nms_and_threshold():
    meta = LetterboxMeta(1.0, 0, 0, 640, 640)
    head = _head(
        [(100, 100, 50, 50, 0, 0.9), (100, 100, 50, 50, 1, 0.8), (300, 300, 20, 20, 2, 0.1)]
    )
    dets = decode_yolo11(head, meta, conf_threshold=0.25)
    assert sorted(dets.class_ids.tolist()) == [0, 1]  # same box, different classes: both kept
    assert len(decode_yolo11(head, meta, conf_threshold=0.95)) == 0
