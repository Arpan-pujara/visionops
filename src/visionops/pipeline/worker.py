"""Per-camera processing loop: read -> detect -> track -> rules -> publish."""

from __future__ import annotations

import contextlib
import json
import threading
import time
from collections import deque

import redis

from visionops.analytics.rules import RuleEngine
from visionops.config import CameraConfig, Settings, TrackerConfig
from visionops.events.bus import EventPublisher
from visionops.events.snapshots import SnapshotStore
from visionops.inference.detector import Detector
from visionops.ingest.stream import StreamReader
from visionops.logs import get_logger
from visionops.metrics import ACTIVE_TRACKS, FRAMES_PROCESSED, PIPELINE_LATENCY, PROCESSING_FPS
from visionops.schemas import Event, EventType
from visionops.tracking.bytetrack import ByteTracker

log = get_logger(__name__)

HEARTBEAT_TTL = 15


class CameraWorker(threading.Thread):
    def __init__(
        self,
        camera: CameraConfig,
        detector: Detector,
        publisher: EventPublisher,
        settings: Settings,
        tracker_cfg: TrackerConfig,
        site_id: str,
        snapshots: SnapshotStore | None = None,
        reader: StreamReader | None = None,
    ) -> None:
        super().__init__(name=f"worker-{camera.id}", daemon=True)
        self.camera = camera
        self.detector = detector
        self.publisher = publisher
        self.settings = settings
        self.site_id = site_id
        self.snapshots = snapshots
        self.tracker = ByteTracker(tracker_cfg, frame_rate=camera.target_fps)
        self.rules = RuleEngine(camera, settings.class_names, site_id=site_id)
        self.reader = reader or StreamReader(
            camera.id, camera.url, camera.target_fps, on_status_change=self._on_status
        )
        self._stop = threading.Event()
        self._times: deque[float] = deque(maxlen=60)
        self._last_hb = 0.0
        self.last_frame_at = 0.0
        self.fps = 0.0

    def _on_status(self, camera_id: str, up: bool) -> None:
        etype = EventType.CAMERA_ONLINE if up else EventType.CAMERA_OFFLINE
        self.publisher.publish([Event(type=etype, camera_id=camera_id, site_id=self.site_id)])

    def stop(self) -> None:
        self._stop.set()
        self.reader.stop()

    def _heartbeat(self, n_tracks: int) -> None:
        now = time.time()
        if now - self._last_hb < 2.0:
            return
        self._last_hb = now
        payload = {
            "camera_id": self.camera.id,
            "name": self.camera.name,
            "connected": self.reader.connected,
            "fps": round(self.fps, 2),
            "active_tracks": n_tracks,
            "last_frame_at": self.last_frame_at,
            "zones": [z.id for z in self.camera.zones],
        }
        with contextlib.suppress(redis.RedisError):
            self.publisher.r.set(
                f"visionops:camera:{self.camera.id}", json.dumps(payload), ex=HEARTBEAT_TTL
            )

    def process_frame(self, frame) -> list[Event]:
        h, w = frame.image.shape[:2]
        dets = self.detector.detect([frame.image])[0]
        tracks = self.tracker.update(dets)
        events = self.rules.process(tracks, frame.ts, w, h)
        if events and self.snapshots:
            for ev in events:
                ev.snapshot_key = self.snapshots.save(ev, frame.image)
        self.publisher.publish(events)

        now = time.time()
        self._times.append(now)
        if len(self._times) > 1:
            self.fps = (len(self._times) - 1) / (self._times[-1] - self._times[0] + 1e-9)
        cam = self.camera.id
        FRAMES_PROCESSED.labels(cam).inc()
        PROCESSING_FPS.labels(cam).set(self.fps)
        ACTIVE_TRACKS.labels(cam).set(len(tracks))
        PIPELINE_LATENCY.labels(cam).observe(now - frame.ts)
        self.last_frame_at = now
        self._heartbeat(len(tracks))
        return events

    def run(self) -> None:
        log.info("worker_start", camera=self.camera.id, url=_redact(self.camera.url))
        self.reader.start()
        while not self._stop.is_set():
            frame = self.reader.read(timeout=1.0)
            if frame is None:
                self._heartbeat(0)
                continue
            try:
                self.process_frame(frame)
            except Exception:  # keep the camera alive; one bad frame must not kill the worker
                log.exception("frame_failed", camera=self.camera.id, seq=frame.seq)
        log.info("worker_stop", camera=self.camera.id)


def _redact(url: str) -> str:
    """Hide credentials in rtsp://user:pass@host URLs before logging."""
    if "@" in url and "://" in url:
        scheme, rest = url.split("://", 1)
        return f"{scheme}://***@{rest.split('@', 1)[1]}"
    return url
