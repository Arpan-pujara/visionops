from __future__ import annotations

import numpy as np
import pytest

from visionops.config import CameraConfig, ZoneRule
from visionops.schemas import TrackState


@pytest.fixture
def dock_zone() -> ZoneRule:
    # Right half of the frame.
    return ZoneRule(
        id="dock",
        name="Dock",
        polygon=[(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)],
        classes=["person"],
        intrusion=True,
        loiter_seconds=5.0,
        cooldown_seconds=30.0,
    )


@pytest.fixture
def camera(dock_zone) -> CameraConfig:
    return CameraConfig(id="cam1", url="rtsp://example/stream", target_fps=10, zones=[dock_zone])


def make_track(tid: int, cx: float, cy_bottom: float, cls: int = 0, w=40, h=100, score=0.9):
    box = np.array([cx - w / 2, cy_bottom - h, cx + w / 2, cy_bottom], dtype=np.float32)
    return TrackState(tid, box, score, cls)
