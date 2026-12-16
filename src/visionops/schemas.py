"""Shared data types passed between pipeline stages and over the event bus."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from enum import Enum

import numpy as np
from pydantic import BaseModel, Field


@dataclass(slots=True)
class Detections:
    """Batch of detections for one frame, in absolute pixel xyxy."""

    boxes: np.ndarray  # (N, 4) float32 xyxy
    scores: np.ndarray  # (N,) float32
    class_ids: np.ndarray  # (N,) int32

    @classmethod
    def empty(cls) -> Detections:
        return cls(
            np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)
        )

    def __len__(self) -> int:
        return int(self.boxes.shape[0])

    def filter(self, mask: np.ndarray) -> Detections:
        return Detections(self.boxes[mask], self.scores[mask], self.class_ids[mask])


@dataclass(slots=True)
class TrackState:
    track_id: int
    box: np.ndarray  # xyxy, absolute pixels
    score: float
    class_id: int

    @property
    def foot_point(self) -> tuple[float, float]:
        """Bottom-centre of the box: the ground contact point, used for zone tests."""
        x1, _, x2, y2 = self.box
        return float((x1 + x2) / 2.0), float(y2)


@dataclass(slots=True)
class Frame:
    camera_id: str
    image: np.ndarray  # HxWx3 BGR uint8
    ts: float  # wall clock, seconds
    seq: int


class EventType(str, Enum):
    ZONE_INTRUSION = "zone_intrusion"
    LOITERING = "loitering"
    CAMERA_OFFLINE = "camera_offline"
    CAMERA_ONLINE = "camera_online"


class Event(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    type: EventType
    camera_id: str
    zone_id: str | None = None
    zone_name: str | None = None
    track_id: int | None = None
    class_name: str | None = None
    confidence: float | None = None
    bbox: list[float] | None = None  # normalised xyxy
    dwell_seconds: float | None = None
    ts: float = Field(default_factory=time.time)
    site_id: str = "default"
    snapshot_key: str | None = None
