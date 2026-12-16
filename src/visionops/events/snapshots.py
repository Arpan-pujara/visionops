"""Evidence snapshots for events: annotated JPEG saved locally or to S3."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from visionops.logs import get_logger
from visionops.schemas import Event

log = get_logger(__name__)


class SnapshotStore:
    """Writes are offloaded to a small thread pool so JPEG encode + upload never block video."""

    def __init__(self, target: str) -> None:
        self.target = target
        self._s3 = None
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="snapshot")
        self._lock = threading.Lock()
        if target.startswith("s3://"):
            import boto3

            self._s3 = boto3.client("s3")
            self._bucket, _, self._prefix = target[5:].partition("/")
        else:
            Path(target).mkdir(parents=True, exist_ok=True)

    def key_for(self, ev: Event) -> str:
        return f"{ev.camera_id}/{int(ev.ts)}_{ev.type.value}_{ev.id[:8]}.jpg"

    def save(self, ev: Event, image: np.ndarray) -> str:
        key = self.key_for(ev)
        self._pool.submit(self._write, key, image.copy(), ev.bbox)
        return key

    def _write(self, key: str, image: np.ndarray, bbox: list[float] | None) -> None:
        import cv2

        try:
            if bbox:
                h, w = image.shape[:2]
                p1 = (int(bbox[0] * w), int(bbox[1] * h))
                p2 = (int(bbox[2] * w), int(bbox[3] * h))
                cv2.rectangle(image, p1, p2, (0, 0, 255), 2)
            ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                return
            if self._s3 is not None:
                self._s3.put_object(
                    Bucket=self._bucket,
                    Key=f"{self._prefix.rstrip('/')}/{key}".lstrip("/"),
                    Body=buf.tobytes(),
                    ContentType="image/jpeg",
                )
            else:
                path = Path(self.target) / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(buf.tobytes())
        except Exception as exc:
            log.warning("snapshot_failed", key=key, error=str(exc))

    def close(self) -> None:
        self._pool.shutdown(wait=True)
