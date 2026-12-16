"""Event bus on Redis Streams.

Why Streams (not pub/sub): events are durable and replayable, consumers can lag or restart and
resume from their last ID, and consumer groups let several downstream services (alerting,
archival, dashboards) each get every event exactly once per group. ``MAXLEN ~`` caps memory.
"""

from __future__ import annotations

import json
from collections.abc import Iterable

import redis

from visionops.logs import get_logger
from visionops.metrics import EVENTS_EMITTED
from visionops.schemas import Event

log = get_logger(__name__)


class EventPublisher:
    def __init__(self, client: redis.Redis, stream: str, maxlen: int = 100_000) -> None:
        self.r = client
        self.stream = stream
        self.maxlen = maxlen

    @classmethod
    def from_url(cls, url: str, stream: str, maxlen: int = 100_000) -> EventPublisher:
        return cls(redis.Redis.from_url(url, decode_responses=True), stream, maxlen)

    def publish(self, events: Iterable[Event]) -> int:
        events = list(events)
        if not events:
            return 0
        pipe = self.r.pipeline(transaction=False)
        for ev in events:
            pipe.xadd(
                self.stream,
                {"data": ev.model_dump_json(), "type": ev.type.value, "camera_id": ev.camera_id},
                maxlen=self.maxlen,
                approximate=True,
            )
            # Per-camera "latest" hash for cheap dashboard reads.
            pipe.hset(f"{self.stream}:last:{ev.camera_id}", ev.type.value, ev.model_dump_json())
        try:
            pipe.execute()
        except redis.RedisError as exc:  # never crash the video loop on a Redis blip
            log.error("event_publish_failed", error=str(exc), n=len(events))
            return 0
        for ev in events:
            EVENTS_EMITTED.labels(ev.camera_id, ev.type.value).inc()
        return len(events)


def decode_entry(fields: dict[str, str]) -> dict:
    return json.loads(fields["data"])
