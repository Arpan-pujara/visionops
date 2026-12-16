import time

import numpy as np
import pytest
from pydantic import ValidationError

from visionops.config import CameraConfig, SiteConfig, ZoneRule
from visionops.ingest.stream import StreamReader
from visionops.pipeline.main import shard_cameras
from visionops.pipeline.worker import _redact


class FakeCapture:
    def __init__(self, n_frames: int, fail_open: bool = False):
        self.n = n_frames
        self.i = 0
        self.fail_open = fail_open

    def isOpened(self):  # noqa: N802 - mirrors cv2.VideoCapture
        return not self.fail_open

    def read(self):
        if self.i >= self.n:
            return False, None
        self.i += 1
        time.sleep(0.002)
        return True, np.full((48, 64, 3), self.i % 255, np.uint8)

    def release(self):
        pass


def test_reader_yields_latest_frames_and_reconnects():
    opens = []
    status = []

    def factory(url):
        opens.append(url)
        return FakeCapture(n_frames=20)  # stream "drops" after 20 frames -> reconnect

    r = StreamReader(
        "cam",
        "rtsp://x",
        target_fps=200,
        capture_factory=factory,
        on_status_change=lambda c, up: status.append(up),
        max_backoff=0.01,
    )
    r.start()
    seqs = []
    deadline = time.time() + 3
    while time.time() < deadline and len(opens) < 3:
        f = r.read(timeout=0.5)
        if f is not None:
            seqs.append(f.seq)
            assert f.image.shape == (48, 64, 3)
    r.stop()
    assert len(opens) >= 2, "reader should reconnect after stream loss"
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs), "frames strictly newer"
    assert True in status and False in status


def test_reader_backoff_when_open_fails():
    calls = []

    def factory(url):
        calls.append(time.time())
        return FakeCapture(0, fail_open=True)

    r = StreamReader("cam", "rtsp://x", capture_factory=factory, max_backoff=0.05).start()
    time.sleep(0.3)
    r.stop()
    assert len(calls) >= 2
    assert r.read(timeout=0.05) is None


def test_site_config_yaml_env_expansion(tmp_path, monkeypatch):
    monkeypatch.setenv("CAM_PW", "s3cret")
    p = tmp_path / "site.yaml"
    p.write_text("site_id: s1\ncameras:\n  - id: a\n    url: rtsp://u:${CAM_PW}@10.0.0.5/stream\n")
    site = SiteConfig.from_yaml(p)
    assert site.cameras[0].url == "rtsp://u:s3cret@10.0.0.5/stream"
    assert _redact(site.cameras[0].url) == "rtsp://***@10.0.0.5/stream"


def test_repo_example_config_is_valid():
    site = SiteConfig.from_yaml("configs/cameras.yaml")
    assert len(site.cameras) >= 1


def test_config_validation():
    with pytest.raises(ValidationError):
        ZoneRule(id="z", name="z", polygon=[(0, 0), (2, 0), (1, 1)])  # not normalised
    with pytest.raises(ValidationError):
        ZoneRule(id="z", name="z", polygon=[(0, 0), (1, 0)])  # < 3 points
    z = ZoneRule(id="z", name="z", polygon=[(0, 0), (1, 0), (1, 1)])
    with pytest.raises(ValidationError):
        CameraConfig(id="c", url="x", zones=[z, z])
    with pytest.raises(ValidationError):
        SiteConfig(cameras=[CameraConfig(id="c", url="x"), CameraConfig(id="c", url="y")])


def test_sharding_is_complete_disjoint_and_skips_disabled():
    cams = [CameraConfig(id=f"cam-{i}", url="x", enabled=i != 3) for i in range(50)]
    shards = [shard_cameras(cams, i, 4) for i in range(4)]
    ids = [c.id for s in shards for c in s]
    assert len(ids) == len(set(ids)) == 49
    assert "cam-3" not in ids
    assert shard_cameras(cams, 1, 4) == shards[1]  # deterministic
