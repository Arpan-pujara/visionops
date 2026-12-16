"""Pipeline entrypoint: one process, one shared detector, one worker thread per camera.

Scaling model: a process handles the cameras in its site config. On ECS, run one task per GPU
and shard cameras across tasks with ``--shard i/n`` (cameras are assigned by stable hash), so
adding a GPU instance adds capacity without reconfiguring cameras.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import signal
import threading
import time
from pathlib import Path

from prometheus_client import start_http_server

from visionops.config import CameraConfig, SiteConfig, get_settings
from visionops.events.bus import EventPublisher
from visionops.events.snapshots import SnapshotStore
from visionops.inference.detector import build_detector
from visionops.logs import configure_logging, get_logger
from visionops.pipeline.worker import CameraWorker

HEARTBEAT_FILE = Path(os.environ.get("VISIONOPS_HEARTBEAT_FILE", "/tmp/visionops_heartbeat"))
log = get_logger(__name__)


def shard_cameras(cameras: list[CameraConfig], index: int, total: int) -> list[CameraConfig]:
    def bucket(cid: str) -> int:
        return int(hashlib.sha1(cid.encode()).hexdigest(), 16) % total

    return [c for c in cameras if c.enabled and bucket(c.id) == index]


def run(shard: tuple[int, int] = (0, 1)) -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    site = SiteConfig.from_yaml(settings.site_config)
    cameras = shard_cameras(site.cameras, *shard)
    log.info(
        "pipeline_start", site=site.site_id, shard=f"{shard[0]}/{shard[1]}", cameras=len(cameras)
    )

    start_http_server(settings.metrics_port)
    detector = build_detector(settings)
    detector.warmup()
    publisher = EventPublisher.from_url(
        settings.redis_url, settings.events_stream, settings.events_stream_maxlen
    )
    snapshots = SnapshotStore(settings.snapshot_dir) if settings.snapshot_dir else None

    workers = [
        CameraWorker(cam, detector, publisher, settings, site.tracker, site.site_id, snapshots)
        for cam in cameras
    ]
    for w in workers:
        w.start()

    stop = threading.Event()

    def _shutdown(signum, _frame):
        log.info("shutdown_signal", signal=signum)
        stop.set()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    while not stop.is_set():
        # Liveness: the container healthcheck fails if this file goes stale or workers die.
        if all(w.is_alive() for w in workers):
            HEARTBEAT_FILE.write_text(str(time.time()))
        stop.wait(5.0)

    for w in workers:
        w.stop()
    for w in workers:
        w.join(timeout=10)
    if snapshots:
        snapshots.close()
    log.info("pipeline_stopped")


def healthcheck(max_age: float = 30.0) -> int:
    try:
        age = time.time() - float(HEARTBEAT_FILE.read_text())
    except (OSError, ValueError):
        return 1
    return 0 if age < max_age else 1


def cli() -> None:
    p = argparse.ArgumentParser("visionops-pipeline")
    p.add_argument("--shard", default=os.environ.get("VISIONOPS_SHARD", "0/1"), help="i/n")
    p.add_argument("--healthcheck", action="store_true")
    args = p.parse_args()
    if args.healthcheck:
        raise SystemExit(healthcheck())
    i, n = (int(x) for x in args.shard.split("/"))
    run((i, n))


if __name__ == "__main__":
    cli()
