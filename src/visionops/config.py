"""Runtime configuration.

Two layers:
  * ``Settings``   - process-level settings from env vars (12-factor), prefix ``VISIONOPS_``.
  * ``SiteConfig`` - cameras, zones and rules, loaded from a YAML file (``configs/cameras.yaml``).
"""

from __future__ import annotations

import os
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DetectorBackend(str, Enum):
    ONNX = "onnx"
    TRITON = "triton"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VISIONOPS_", env_file=".env", extra="ignore")

    env: Literal["dev", "staging", "prod"] = "dev"
    log_level: str = "INFO"
    log_json: bool = False

    site_config: str = "configs/cameras.yaml"  # local path or s3://bucket/key

    # Inference
    detector_backend: DetectorBackend = DetectorBackend.ONNX
    onnx_model_path: Path = Path("models/yolo11s.onnx")
    onnx_providers: list[str] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    triton_url: str = "localhost:8001"
    triton_model_name: str = "yolo11"
    triton_model_version: str = ""
    input_size: int = 640
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    class_names: list[str] = ["person", "vehicle", "bag"]

    # Events
    redis_url: str = "redis://localhost:6379/0"
    events_stream: str = "visionops:events"
    events_stream_maxlen: int = 100_000

    # Pipeline
    metrics_port: int = 9100
    snapshot_dir: str | None = None  # local dir or s3://bucket/prefix

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_keys: list[str] = []  # empty -> auth disabled (dev only)
    cors_origins: list[str] = ["*"]


@lru_cache
def get_settings() -> Settings:
    return Settings()


# --------------------------------------------------------------------------- site config


class ZoneRule(BaseModel):
    """A polygon in normalised [0,1] image coordinates plus the rules that apply to it."""

    id: str
    name: str
    polygon: list[tuple[float, float]] = Field(min_length=3)
    classes: list[str] = ["person"]
    intrusion: bool = True
    loiter_seconds: float | None = Field(default=None, gt=0)
    cooldown_seconds: float = Field(default=30.0, ge=0)

    @field_validator("polygon")
    @classmethod
    def _normalised(cls, v: list[tuple[float, float]]) -> list[tuple[float, float]]:
        for x, y in v:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError("polygon points must be normalised to [0, 1]")
        return v


class CameraConfig(BaseModel):
    id: str
    name: str = ""
    url: str  # rtsp://..., or a file path / http URL for testing
    enabled: bool = True
    target_fps: float = Field(default=15.0, gt=0)
    zones: list[ZoneRule] = []

    @model_validator(mode="after")
    def _unique_zone_ids(self) -> CameraConfig:
        ids = [z.id for z in self.zones]
        if len(ids) != len(set(ids)):
            raise ValueError(f"camera {self.id}: duplicate zone ids")
        return self


class TrackerConfig(BaseModel):
    track_high_thresh: float = 0.5
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.6
    match_thresh: float = 0.8
    track_buffer: int = 30


class SiteConfig(BaseModel):
    site_id: str = "default"
    tracker: TrackerConfig = TrackerConfig()
    cameras: list[CameraConfig]

    @model_validator(mode="after")
    def _unique_camera_ids(self) -> SiteConfig:
        ids = [c.id for c in self.cameras]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate camera ids")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> SiteConfig:
        # ${VAR} placeholders are expanded from the environment, so RTSP credentials can be
        # injected as ECS secrets instead of living in the YAML.
        path = str(path)
        if path.startswith("s3://"):  # on ECS the site config lives in S3, not in the image
            import boto3

            bucket, _, key = path[5:].partition("/")
            raw = boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read().decode()
        else:
            raw = Path(path).read_text()
        text = os.path.expandvars(raw)
        return cls.model_validate(yaml.safe_load(text))
