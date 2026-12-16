"""ByteTrack multi-object tracker (Zhang et al., 2022).

Key idea: don't throw away low-confidence detections. Associate high-score detections with
tracks first, then use the leftover *low*-score detections to rescue tracks that were occluded
(their detector score drops but the box is still there). This sharply reduces ID switches in
crowded scenes, which matters for loitering: an ID switch resets the dwell timer.

Self-contained (numpy + scipy) so it runs the same inside the pipeline and in unit tests.
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np
from scipy.optimize import linear_sum_assignment

from visionops.config import TrackerConfig
from visionops.schemas import Detections, TrackState
from visionops.tracking.kalman import KalmanFilterXYAH


class State(IntEnum):
    NEW = 0
    TRACKED = 1
    LOST = 2
    REMOVED = 3


def xyxy_to_xyah(b: np.ndarray) -> np.ndarray:
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h], dtype=np.float64)


def xyah_to_xyxy(m: np.ndarray) -> np.ndarray:
    cx, cy, a, h = m[:4]
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def linear_assignment(cost: np.ndarray, thresh: float):
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    rows, cols = linear_sum_assignment(cost)
    matches = [(r, c) for r, c in zip(rows, cols, strict=True) if cost[r, c] <= thresh]
    mr = {r for r, _ in matches}
    mc = {c for _, c in matches}
    return (
        matches,
        [r for r in range(cost.shape[0]) if r not in mr],
        [c for c in range(cost.shape[1]) if c not in mc],
    )


class STrack:
    kf = KalmanFilterXYAH()

    def __init__(self, box: np.ndarray, score: float, class_id: int):
        self._init_box = box.astype(np.float32)
        self.score = score
        self.class_id = class_id
        self.mean: np.ndarray | None = None
        self.cov: np.ndarray | None = None
        self.state = State.NEW
        self.is_activated = False
        self.track_id = 0
        self.frame_id = 0
        self.start_frame = 0

    @property
    def box(self) -> np.ndarray:
        return self._init_box.copy() if self.mean is None else xyah_to_xyxy(self.mean)

    def activate(self, frame_id: int, track_id: int) -> None:
        self.track_id = track_id
        self.mean, self.cov = self.kf.initiate(xyxy_to_xyah(self._init_box))
        self.state = State.TRACKED
        self.is_activated = frame_id == 1
        self.frame_id = self.start_frame = frame_id

    def update(self, det: STrack, frame_id: int, reactivate: bool = False) -> None:
        self.mean, self.cov = self.kf.update(self.mean, self.cov, xyxy_to_xyah(det._init_box))
        self.state = State.TRACKED
        self.is_activated = True
        self.score = det.score
        self.class_id = det.class_id
        self.frame_id = frame_id

    @staticmethod
    def multi_predict(tracks: list[STrack]) -> None:
        if not tracks:
            return
        means = np.stack([t.mean.copy() for t in tracks])
        covs = np.stack([t.cov for t in tracks])
        for i, t in enumerate(tracks):
            if t.state != State.TRACKED:
                means[i, 7] = 0  # freeze height velocity for lost tracks
        means, covs = STrack.kf.multi_predict(means, covs)
        for t, m, c in zip(tracks, means, covs, strict=True):
            t.mean, t.cov = m, c


class ByteTracker:
    def __init__(self, cfg: TrackerConfig | None = None, frame_rate: float = 15.0):
        self.cfg = cfg or TrackerConfig()
        self.max_time_lost = max(1, int(frame_rate / 30.0 * self.cfg.track_buffer))
        self.frame_id = 0
        self._next_id = 0
        self.tracked: list[STrack] = []
        self.lost: list[STrack] = []

    def _new_id(self) -> int:
        self._next_id += 1
        return self._next_id

    @staticmethod
    def _iou_cost(tracks: list[STrack], dets: list[STrack], fuse_score: bool) -> np.ndarray:
        a = np.array([t.box for t in tracks]) if tracks else np.zeros((0, 4))
        b = np.array([d.box for d in dets]) if dets else np.zeros((0, 4))
        sim = iou_matrix(a, b)
        if fuse_score and sim.size:
            sim = sim * np.array([d.score for d in dets])[None, :]
        cost = 1.0 - sim
        # Never associate across classes.
        if cost.size:
            tc = np.array([t.class_id for t in tracks])[:, None]
            dc = np.array([d.class_id for d in dets])[None, :]
            cost[tc != dc] = 1.0
        return cost

    def update(self, dets: Detections) -> list[TrackState]:
        self.frame_id += 1
        cfg = self.cfg
        scores = dets.scores
        hi = scores >= cfg.track_high_thresh
        lo = (scores > cfg.track_low_thresh) & ~hi
        det_hi = [
            STrack(dets.boxes[i], float(scores[i]), int(dets.class_ids[i])) for i in np.where(hi)[0]
        ]
        det_lo = [
            STrack(dets.boxes[i], float(scores[i]), int(dets.class_ids[i])) for i in np.where(lo)[0]
        ]

        unconfirmed = [t for t in self.tracked if not t.is_activated]
        confirmed = [t for t in self.tracked if t.is_activated]
        pool = confirmed + self.lost
        STrack.multi_predict(pool)

        activated, refound, lost_now, removed = [], [], [], []

        # 1st association: high-score dets <-> all confirmed + lost tracks
        matches, u_trk, u_det = linear_assignment(
            self._iou_cost(pool, det_hi, fuse_score=True), cfg.match_thresh
        )
        for ti, di in matches:
            t, d = pool[ti], det_hi[di]
            if t.state == State.TRACKED:
                t.update(d, self.frame_id)
                activated.append(t)
            else:
                t.update(d, self.frame_id, reactivate=True)
                refound.append(t)

        # 2nd association: low-score dets <-> remaining *tracked* tracks (occlusion rescue)
        remain = [pool[i] for i in u_trk if pool[i].state == State.TRACKED]
        matches, u_trk2, _ = linear_assignment(self._iou_cost(remain, det_lo, False), 0.5)
        for ti, di in matches:
            remain[ti].update(det_lo[di], self.frame_id)
            activated.append(remain[ti])
        for i in u_trk2:
            t = remain[i]
            if t.state != State.LOST:
                t.state = State.LOST
                lost_now.append(t)

        # Unconfirmed tracks (seen once) get one more chance with leftover high dets
        leftover = [det_hi[i] for i in u_det]
        matches, u_unc, u_det = linear_assignment(self._iou_cost(unconfirmed, leftover, True), 0.7)
        for ti, di in matches:
            unconfirmed[ti].update(leftover[di], self.frame_id)
            activated.append(unconfirmed[ti])
        for i in u_unc:
            unconfirmed[i].state = State.REMOVED
            removed.append(unconfirmed[i])

        # New tracks
        for i in u_det:
            d = leftover[i]
            if d.score >= cfg.new_track_thresh:
                d.activate(self.frame_id, self._new_id())
                activated.append(d)

        # Expire long-lost tracks
        for t in self.lost:
            if self.frame_id - t.frame_id > self.max_time_lost:
                t.state = State.REMOVED
                removed.append(t)

        self.tracked = [t for t in self.tracked if t.state == State.TRACKED]
        ids = {id(t) for t in self.tracked}
        self.tracked += [t for t in activated + refound if id(t) not in ids]
        tracked_ids = {id(t) for t in self.tracked}
        self.lost = [
            t for t in self.lost + lost_now if t.state == State.LOST and id(t) not in tracked_ids
        ]
        # dedupe lost list
        seen: set[int] = set()
        self.lost = [t for t in self.lost if not (id(t) in seen or seen.add(id(t)))]

        return [
            TrackState(t.track_id, t.box, t.score, t.class_id)
            for t in self.tracked
            if t.is_activated
        ]
