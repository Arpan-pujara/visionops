"""Prometheus metrics shared by pipeline workers and the API."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

FRAMES_READ = Counter("visionops_frames_read_total", "Frames read from source", ["camera"])
FRAMES_DROPPED = Counter(
    "visionops_frames_dropped_total", "Frames dropped (stale/backpressure)", ["camera"]
)
FRAMES_PROCESSED = Counter("visionops_frames_processed_total", "Frames processed", ["camera"])
INFER_LATENCY = Histogram(
    "visionops_inference_seconds",
    "Detector latency per frame (pre+infer+post)",
    ["backend"],
    buckets=(0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64),
)
PIPELINE_LATENCY = Histogram(
    "visionops_pipeline_seconds",
    "End-to-end latency capture->events",
    ["camera"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6),
)
PROCESSING_FPS = Gauge("visionops_processing_fps", "Rolling processing FPS", ["camera"])
ACTIVE_TRACKS = Gauge("visionops_active_tracks", "Active tracks", ["camera"])
CAMERA_UP = Gauge("visionops_camera_up", "1 if stream is connected", ["camera"])
EVENTS_EMITTED = Counter("visionops_events_total", "Events emitted", ["camera", "type"])
RECONNECTS = Counter("visionops_stream_reconnects_total", "Stream reconnect attempts", ["camera"])
