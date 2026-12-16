"""Event & camera API.

GET /healthz                 liveness
GET /readyz                  readiness (Redis reachable)
GET /metrics                 Prometheus
GET /v1/cameras              live camera status (from pipeline heartbeats)
GET /v1/cameras/{id}
GET /v1/events               query recent events (filters + cursor pagination)
GET /v1/events/stream        Server-Sent Events, resumable via Last-Event-ID
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import redis.asyncio as aioredis
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from visionops import __version__
from visionops.config import Settings, get_settings
from visionops.schemas import Event, EventType

STATIC = Path(__file__).parent / "static"


class EventPage(BaseModel):
    items: list[Event]
    next_cursor: str | None


class CameraStatus(BaseModel):
    camera_id: str
    name: str = ""
    online: bool
    connected: bool = False
    fps: float = 0.0
    active_tracks: int = 0
    last_frame_at: float | None = None
    zones: list[str] = []


def get_redis(request: Request) -> aioredis.Redis:
    return request.app.state.redis


# Module-level so FastAPI can resolve it under `from __future__ import annotations`.
Redis = Annotated[aioredis.Redis, Depends(get_redis)]


def create_app(
    settings: Settings | None = None, redis_client: aioredis.Redis | None = None
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.redis = redis_client or aioredis.Redis.from_url(
            settings.redis_url, decode_responses=True
        )
        yield
        if redis_client is None:
            await app.state.redis.aclose()

    app = FastAPI(
        title="VisionOps API",
        version=__version__,
        lifespan=lifespan,
        description=(
            "Real-time video analytics events. Zone-intrusion and loitering events are produced by "
            "the YOLO11 + ByteTrack pipeline and stored in Redis Streams. Query them with filters "
            "and cursor paging, or subscribe to the resumable SSE stream."
        ),
        openapi_tags=[
            {"name": "events", "description": "Query and stream analytics events"},
            {"name": "cameras", "description": "Live camera status from pipeline heartbeats"},
        ],
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    async def require_api_key(
        x_api_key: Annotated[str | None, Header()] = None,
        api_key: Annotated[str | None, Query(include_in_schema=False)] = None,  # for EventSource
    ) -> None:
        if not settings.api_keys:
            return
        if (x_api_key or api_key) not in settings.api_keys:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing API key")

    auth = [Depends(require_api_key)]
    stream = settings.events_stream

    # ------------------------------------------------------------------ dashboard
    @app.get("/", include_in_schema=False)
    async def dashboard() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get(
        "/v1/snapshots/{key:path}",
        dependencies=auth,
        tags=["events"],
        summary="Event evidence JPEG",
    )
    async def snapshot(key: str):
        target = settings.snapshot_dir
        if not target or ".." in key:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "snapshots not configured")
        if target.startswith("s3://"):
            import boto3

            bucket, _, prefix = target[5:].partition("/")
            url = boto3.client("s3").generate_presigned_url(
                "get_object",
                Params={"Bucket": bucket, "Key": f"{prefix.rstrip('/')}/{key}".lstrip("/")},
                ExpiresIn=300,
            )
            return RedirectResponse(url)
        path = Path(target) / key
        if not path.is_file():
            raise HTTPException(status.HTTP_404_NOT_FOUND, "snapshot not found")
        return FileResponse(path, media_type="image/jpeg")

    # ------------------------------------------------------------------ ops
    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz", include_in_schema=False)
    async def readyz(r: Redis) -> dict:
        try:
            await r.ping()
        except Exception as exc:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"redis: {exc}") from exc
        return {"status": "ready"}

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # ------------------------------------------------------------------ cameras
    async def _camera(r: aioredis.Redis, cid: str) -> CameraStatus | None:
        raw = await r.get(f"visionops:camera:{cid}")
        if raw is None:
            return None
        return CameraStatus(online=True, **json.loads(raw))

    @app.get("/v1/cameras", response_model=list[CameraStatus], dependencies=auth, tags=["cameras"])
    async def list_cameras(r: Redis) -> list[CameraStatus]:
        out = []
        async for key in r.scan_iter(match="visionops:camera:*", count=200):
            cam = await _camera(r, key.rsplit(":", 1)[1])
            if cam:
                out.append(cam)
        return sorted(out, key=lambda c: c.camera_id)

    @app.get(
        "/v1/cameras/{camera_id}", response_model=CameraStatus, dependencies=auth, tags=["cameras"]
    )
    async def get_camera(camera_id: str, r: Redis) -> CameraStatus:
        cam = await _camera(r, camera_id)
        if cam is None:
            # Heartbeat expired: camera is configured-but-down or unknown.
            raise HTTPException(status.HTTP_404_NOT_FOUND, "camera offline or unknown")
        return cam

    # ------------------------------------------------------------------ events
    @app.get(
        "/v1/events",
        response_model=EventPage,
        dependencies=auth,
        tags=["events"],
        summary="Query events (newest first, cursor paging)",
    )
    async def list_events(
        r: Redis,
        camera_id: str | None = None,
        type: EventType | None = None,
        zone_id: str | None = None,
        since: float | None = Query(None, description="unix seconds"),
        cursor: str | None = Query(None, description="stream id from previous page"),
        limit: int = Query(50, ge=1, le=500),
    ) -> EventPage:
        # Newest first. Scan in chunks, filter server-side; cursor is an exclusive stream id.
        items: list[Event] = []
        max_id = f"({cursor}" if cursor else "+"
        min_id = f"{int(since * 1000)}-0" if since else "-"
        last_id = None
        while len(items) < limit:
            batch = await r.xrevrange(stream, max=max_id, min=min_id, count=max(limit * 2, 100))
            if not batch:
                last_id = None
                break
            for entry_id, fields in batch:
                last_id = entry_id
                if camera_id and fields.get("camera_id") != camera_id:
                    continue
                if type and fields.get("type") != type.value:
                    continue
                ev = Event.model_validate_json(fields["data"])
                if zone_id and ev.zone_id != zone_id:
                    continue
                items.append(ev)
                if len(items) >= limit:
                    break
            max_id = f"({last_id}"
        return EventPage(items=items, next_cursor=last_id if len(items) >= limit else None)

    @app.get(
        "/v1/events/stream",
        dependencies=auth,
        tags=["events"],
        summary="Live event stream (SSE, resumable via Last-Event-ID)",
    )
    async def stream_events(
        request: Request,
        r: Redis,
        camera_id: str | None = None,
        type: EventType | None = None,
        last_event_id: Annotated[str | None, Header()] = None,
    ):
        async def gen() -> AsyncIterator[dict]:
            cursor = last_event_id or "$"
            while not await request.is_disconnected():
                resp = await r.xread({stream: cursor}, block=5000, count=100)
                if not resp:
                    yield {"comment": "keepalive"}
                    continue
                for entry_id, fields in resp[0][1]:
                    cursor = entry_id
                    if camera_id and fields.get("camera_id") != camera_id:
                        continue
                    if type and fields.get("type") != type.value:
                        continue
                    yield {
                        "id": entry_id,
                        "event": fields.get("type", "event"),
                        "data": fields["data"],
                    }
                await asyncio.sleep(0)

        return EventSourceResponse(gen(), ping=15)

    return app
