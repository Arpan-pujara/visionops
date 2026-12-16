"""API + end-to-end pipeline tests against an in-memory Redis (fakeredis)."""

import time

import fakeredis
import numpy as np
import pytest
from fastapi.testclient import TestClient

from visionops.api.app import create_app
from visionops.config import Settings, TrackerConfig
from visionops.events.bus import EventPublisher
from visionops.inference.detector import Detector
from visionops.pipeline.worker import CameraWorker
from visionops.schemas import Detections, Event, EventType, Frame

STREAM = "test:events"


@pytest.fixture
def server():
    return fakeredis.FakeServer()


@pytest.fixture
def publisher(server):
    return EventPublisher(fakeredis.FakeRedis(server=server, decode_responses=True), STREAM)


def make_client(server, api_keys=()):
    settings = Settings(events_stream=STREAM, api_keys=list(api_keys))
    aredis = fakeredis.FakeAsyncRedis(server=server, decode_responses=True)
    return TestClient(create_app(settings, redis_client=aredis))


def test_health_and_metrics(server):
    with make_client(server) as c:
        assert c.get("/healthz").json()["status"] == "ok"
        assert c.get("/readyz").status_code == 200
        assert "visionops_frames_read_total" in c.get("/metrics").text


def test_event_query_filters_and_pagination(server, publisher):
    evs = []
    for i in range(30):
        evs.append(
            Event(
                type=EventType.ZONE_INTRUSION if i % 2 else EventType.LOITERING,
                camera_id="cam-a" if i < 20 else "cam-b",
                zone_id="dock",
                track_id=i,
            )
        )
    publisher.publish(evs)
    with make_client(server) as c:
        page = c.get("/v1/events", params={"limit": 10}).json()
        assert len(page["items"]) == 10 and page["next_cursor"]
        assert page["items"][0]["track_id"] == 29  # newest first
        page2 = c.get("/v1/events", params={"limit": 10, "cursor": page["next_cursor"]}).json()
        assert page2["items"][0]["track_id"] == 19
        only_b = c.get("/v1/events", params={"camera_id": "cam-b", "limit": 100}).json()
        assert len(only_b["items"]) == 10 and only_b["next_cursor"] is None
        loiter = c.get("/v1/events", params={"type": "loitering", "limit": 100}).json()
        assert len(loiter["items"]) == 15
        assert c.get("/v1/events", params={"type": "bogus"}).status_code == 422


def test_api_key_auth(server):
    with make_client(server, api_keys=["k1"]) as c:
        assert c.get("/v1/events").status_code == 401
        assert c.get("/v1/events", headers={"X-API-Key": "k1"}).status_code == 200
        assert c.get("/healthz").status_code == 200  # ops endpoints stay open


class ScriptedDetector(Detector):
    """Returns one person walking left->right across a 1000x1000 frame."""

    backend = "fake"

    def __init__(self):
        super().__init__(input_size=640, conf=0.25, iou=0.45)
        self.step = 0

    def _infer(self, batch):  # unused
        raise NotImplementedError

    def detect(self, images):
        x = min(100 + 10 * self.step, 800)  # walks right, then stands still
        self.step += 1
        box = np.array([[x - 20, 400, x + 20, 600]], np.float32)
        return [Detections(box, np.array([0.9], np.float32), np.array([0], np.int32))]


def test_end_to_end_worker_emits_events_visible_in_api(server, publisher, camera):
    settings = Settings(events_stream=STREAM, class_names=["person"])
    worker = CameraWorker(
        camera, ScriptedDetector(), publisher, settings, TrackerConfig(), "site-1", reader=object()
    )  # reader unused: we drive frames directly
    worker.reader = type("R", (), {"connected": True})()
    img = np.zeros((1000, 1000, 3), np.uint8)
    t0 = time.time()
    emitted = []
    for i in range(150):  # 15 s at 10 fps; crosses x=500 at step 40, then loiters
        emitted += worker.process_frame(Frame("cam1", img, t0 + i * 0.1, i))
    types = [e.type for e in emitted]
    assert EventType.ZONE_INTRUSION in types
    assert EventType.LOITERING in types

    with make_client(server) as c:
        items = c.get("/v1/events", params={"camera_id": "cam1"}).json()["items"]
        assert {i["type"] for i in items} == {"zone_intrusion", "loitering"}
        assert items[0]["site_id"] == "site-1"
        cams = c.get("/v1/cameras").json()
        assert cams[0]["camera_id"] == "cam1" and cams[0]["online"] is True
        assert c.get("/v1/cameras/nope").status_code == 404


def test_dashboard_and_snapshots(server, tmp_path):
    (tmp_path / "cam1").mkdir()
    (tmp_path / "cam1" / "e.jpg").write_bytes(b"\xff\xd8jpeg")
    settings = Settings(events_stream=STREAM, snapshot_dir=str(tmp_path))
    aredis = fakeredis.FakeAsyncRedis(server=server, decode_responses=True)
    with TestClient(create_app(settings, redis_client=aredis)) as c:
        page = c.get("/")
        assert page.status_code == 200 and "VisionOps" in page.text
        r = c.get("/v1/snapshots/cam1/e.jpg")
        assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
        assert c.get("/v1/snapshots/cam1/missing.jpg").status_code == 404
        assert c.get("/v1/snapshots/..%2F..%2Fetc%2Fpasswd").status_code == 404
