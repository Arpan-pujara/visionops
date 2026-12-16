"""RTSP / file stream reader.

Design:
  * One background thread per camera continuously ``grab()``s frames so the decoder buffer
    never backs up (the classic "RTSP lag grows over time" bug).
  * Only the *latest* frame is kept (single-slot mailbox). If the consumer is slower than the
    camera, older frames are dropped and counted - real-time analytics prefers fresh frames
    over complete ones.
  * The consumer is rate-limited to ``target_fps`` so a 30 FPS camera doesn't burn GPU when
    15 FPS is enough for tracking.
  * Disconnects trigger reconnect with exponential backoff + jitter, and up/down transitions
    are surfaced via a callback so the pipeline can emit camera_online/offline events.
"""

from __future__ import annotations

import os
import random
import threading
import time
from collections.abc import Callable

import numpy as np

from visionops.logs import get_logger
from visionops.metrics import CAMERA_UP, FRAMES_DROPPED, FRAMES_READ, RECONNECTS
from visionops.schemas import Frame

# Force TCP for RTSP: UDP drops packets on lossy networks and produces smeared frames.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")

log = get_logger(__name__)

CaptureFactory = Callable[[str], "object"]


def _default_capture_factory(url: str):  # pragma: no cover - needs a real stream
    import cv2

    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class StreamReader:
    def __init__(
        self,
        camera_id: str,
        url: str,
        target_fps: float = 15.0,
        capture_factory: CaptureFactory | None = None,
        on_status_change: Callable[[str, bool], None] | None = None,
        max_backoff: float = 30.0,
        loop_file: bool = True,
    ) -> None:
        self.camera_id = camera_id
        self.url = url
        self.min_interval = 1.0 / target_fps
        self._factory = capture_factory or _default_capture_factory
        self._on_status = on_status_change
        self._max_backoff = max_backoff
        self._is_file = not url.startswith(("rtsp://", "rtsps://", "http://", "https://"))
        self._loop_file = loop_file

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest: np.ndarray | None = None
        self._latest_ts = 0.0
        self._seq = 0
        self._consumed_seq = 0
        self._stop = threading.Event()
        self._connected = False
        self._thread: threading.Thread | None = None
        self._last_yield = 0.0

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> StreamReader:
        self._thread = threading.Thread(
            target=self._run, name=f"reader-{self.camera_id}", daemon=True
        )
        self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout)

    @property
    def connected(self) -> bool:
        return self._connected

    # ------------------------------------------------------------------ producer
    def _set_connected(self, value: bool) -> None:
        if value != self._connected:
            self._connected = value
            CAMERA_UP.labels(self.camera_id).set(1 if value else 0)
            log.info("stream_status", camera=self.camera_id, connected=value)
            if self._on_status:
                self._on_status(self.camera_id, value)

    def _run(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            cap = self._factory(self.url)
            if cap is None or not cap.isOpened():
                self._set_connected(False)
                RECONNECTS.labels(self.camera_id).inc()
                sleep = min(backoff, self._max_backoff) * (0.8 + 0.4 * random.random())
                log.warning("stream_open_failed", camera=self.camera_id, retry_in=round(sleep, 1))
                self._stop.wait(sleep)
                backoff *= 2
                continue

            backoff = 1.0
            self._set_connected(True)
            file_interval = self.min_interval if self._is_file else 0.0
            try:
                while not self._stop.is_set():
                    ok, img = cap.read()
                    if not ok or img is None:
                        if self._is_file and self._loop_file:
                            break  # reopen and loop the file
                        raise ConnectionError("read failed")
                    FRAMES_READ.labels(self.camera_id).inc()
                    with self._cond:
                        if self._seq > self._consumed_seq:
                            FRAMES_DROPPED.labels(self.camera_id).inc()
                        self._latest = img
                        self._latest_ts = time.time()
                        self._seq += 1
                        self._cond.notify()
                    if file_interval:
                        # Files decode faster than real time; pace them like a live camera.
                        self._stop.wait(file_interval)
            except ConnectionError:
                self._set_connected(False)
                RECONNECTS.labels(self.camera_id).inc()
                log.warning("stream_lost", camera=self.camera_id)
            finally:
                cap.release()

    # ------------------------------------------------------------------ consumer
    def read(self, timeout: float = 5.0) -> Frame | None:
        """Block until a frame newer than the last one returned is available (rate limited)."""
        wait = self.min_interval - (time.monotonic() - self._last_yield)
        if wait > 0:
            self._stop.wait(wait)
        with self._cond:
            ok = self._cond.wait_for(
                lambda: self._stop.is_set() or self._seq > self._consumed_seq, timeout
            )
            if not ok or self._stop.is_set() or self._latest is None:
                return None
            self._consumed_seq = self._seq
            frame = Frame(self.camera_id, self._latest, self._latest_ts, self._seq)
        self._last_yield = time.monotonic()
        return frame
