import numpy as np

from visionops.schemas import Detections
from visionops.tracking.bytetrack import ByteTracker, iou_matrix


def dets(*rows):
    if not rows:
        return Detections.empty()
    a = np.array(rows, dtype=np.float32)
    return Detections(a[:, :4], a[:, 4], a[:, 5].astype(np.int32))


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    np.testing.assert_allclose(iou_matrix(a, b)[0], [1.0, 1 / 3, 0.0], atol=1e-6)


def test_two_objects_keep_ids_while_moving():
    tr = ByteTracker(frame_rate=10)
    seen: dict[int, list[float]] = {}
    for f in range(20):
        a = (100 + 5 * f, 100, 140 + 5 * f, 200, 0.9, 0)
        b = (400 - 5 * f, 300, 440 - 5 * f, 400, 0.85, 0)
        for t in tr.update(dets(a, b)):
            seen.setdefault(t.track_id, []).append(float(t.box[0]))
    assert len(seen) == 2
    xs = sorted(seen.values(), key=lambda v: v[0])
    assert xs[0][-1] > xs[0][0]  # left object moved right
    assert xs[1][-1] < xs[1][0]  # right object moved left


def test_low_score_detection_rescues_track_through_occlusion():
    tr = ByteTracker(frame_rate=10)
    ids = set()
    for f in range(15):
        score = 0.3 if 5 <= f < 10 else 0.9  # partially occluded: score drops below high thresh
        out = tr.update(dets((100 + 3 * f, 100, 140 + 3 * f, 200, score, 0)))
        ids.update(t.track_id for t in out)
        assert len(out) == 1, f"track lost at frame {f}"
    assert ids == {1}


def test_track_survives_short_gap_and_expires_after_buffer():
    tr = ByteTracker(frame_rate=30)
    for _ in range(5):
        tr.update(dets((100, 100, 140, 200, 0.9, 0)))
    for _ in range(3):
        assert tr.update(dets()) == []
    out = tr.update(dets((100, 100, 140, 200, 0.9, 0)))
    assert [t.track_id for t in out] == [1]  # re-found with same ID
    for _ in range(40):
        tr.update(dets())
    assert tr.lost == []  # expired


def test_classes_never_swap_ids():
    tr = ByteTracker(frame_rate=10)
    tr.update(dets((100, 100, 140, 200, 0.9, 0)))
    tr.update(dets((100, 100, 140, 200, 0.9, 0)))
    out = tr.update(dets((100, 100, 140, 200, 0.9, 1)))  # same place, different class
    assert all(t.track_id != 1 or t.class_id == 0 for t in out)
