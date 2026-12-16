<div align="center">

# VisionOps

**Real-time multi-camera video analytics: detect, track, and alert on zone intrusion and loitering.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO11-detection-00FFFF)
![TensorRT](https://img.shields.io/badge/TensorRT-FP16-76B900?logo=nvidia&logoColor=white)
![Triton](https://img.shields.io/badge/Triton-Inference%20Server-76B900?logo=nvidia&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-Streams-DC382D?logo=redis&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-ECS%20GPU-FF9900?logo=amazonaws&logoColor=white)
![Terraform](https://img.shields.io/badge/IaC-Terraform-7B42BC?logo=terraform&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-blue)

<img src="docs/media/demo.gif" alt="VisionOps tracking people, flagging a restricted zone and timing loiterers" width="900">

</div>

VisionOps ingests RTSP camera streams, detects people and vehicles with a fine-tuned **YOLO11**
model, tracks them across frames with **ByteTrack**, and raises **zone-intrusion** and
**loitering** events in real time. Events go to **Redis Streams** and are exposed through a
**FastAPI** service (REST + live Server-Sent Events) and a web console.

Models are exported to **ONNX** and **TensorRT FP16** and served by **NVIDIA Triton** with
dynamic batching across cameras. The system deploys to **AWS ECS on GPU instances** with
Terraform. A **continuous retraining loop** (CVAT → DVC → MLflow → evaluation gate → TensorRT
export → reviewed promotion) keeps the model improving as new labelled data arrives.

---

## Highlights

- **End-to-end system, not a notebook.** Stream ingestion, inference serving, tracking, business
  rules, event bus, API, web console, infrastructure as code, CI/CD and an MLOps loop.
- **Built for production video.** RTSP over TCP, a latest-frame buffer so latency never grows,
  automatic reconnect with backoff, per-camera health heartbeats, and graceful shutdown.
- **Alerts people can trust.** Zone checks use the person's foot point, not the box centre.
  Entries are debounced over several frames, brief exits within a grace window are ignored, and
  repeat alerts for the same person are cooled down. These remove the usual sources of alert spam.
- **GPU-efficient serving.** A TensorRT FP16 engine in Triton, with requests from all camera
  workers merged into GPU batches. Cameras are hash-sharded across GPUs, so capacity scales by
  adding instances.
- **Safe model updates.** Each candidate must clear absolute accuracy floors *and* match or beat
  the production model on the same held-out test split before a human-reviewed promotion. Triton
  hot-loads the new version from S3 with no downtime and keeps the previous one for rollback.
- **Tested.** 32 unit and integration tests (tracker, rules, decoding, stream reconnects, API,
  end-to-end worker), 82% coverage. The ONNX detection path was checked against Ultralytics'
  reference output (box IoU ≥ 0.94).

## Screenshots

| Live pipeline output | Web console |
|---|---|
| ![Live detection](docs/media/01-live-detection.png) | ![Web console](docs/media/03-dashboard.png) |
| Track IDs and trails, a restricted zone (red), a loitering zone with dwell timers (amber), and the live event feed | Camera health, KPIs, events per minute, hotspots by zone, and an event feed with zoomed evidence crops, updated live over SSE |

| REST API | Test suite |
|---|---|
| ![API response](docs/media/06-api-response.png) | ![Tests](docs/media/07-tests.png) |

## Architecture

![Architecture](docs/media/04-architecture.png)

1. **Ingest:** one reader thread per camera keeps only the newest frame, so a slow consumer
   drops stale frames instead of falling behind.
2. **Infer:** frames are letterboxed and sent to Triton over gRPC. Decoding and class-aware NMS
   run in NumPy, so the same code serves ONNX Runtime, TensorRT and Triton.
3. **Track:** ByteTrack's two-stage association uses low-confidence detections to keep IDs
   through partial occlusion. An ID switch would reset a loitering timer.
4. **Decide:** a per-zone state machine turns tracks into intrusion and loitering events, with
   evidence snapshots saved to S3.
5. **Serve:** events are written to Redis Streams (durable and replayable). FastAPI provides
   filtered queries with cursor paging and a resumable SSE stream.

The design rationale is in [docs/architecture.md](docs/architecture.md).

## Tech stack

| Area | Tools |
|---|---|
| Vision | YOLO11 (Ultralytics), ByteTrack (own implementation), OpenCV |
| Inference | ONNX Runtime, TensorRT FP16, NVIDIA Triton Inference Server (dynamic batching) |
| Backend | FastAPI, Server-Sent Events, Redis Streams, Pydantic |
| MLOps | MLflow (tracking + registry), DVC (data versioning on S3), CVAT (labelling) |
| Infrastructure | AWS ECS (EC2 GPU g5 + Fargate), ALB, ElastiCache, S3, ECR, Secrets Manager, Terraform |
| CI/CD | GitHub Actions: lint/test/build, OIDC deploy to ECS, scheduled retraining, gated promotion |
| Observability | Prometheus metrics, Grafana dashboard, CloudWatch alarms, structured JSON logs |

## Quick start (runs on a laptop, no GPU needed)

```bash
python3 -m venv .venv && source .venv/bin/activate
make install                  # dependencies + pre-commit hooks
make test                     # 32 tests
make model                    # downloads YOLO11s and exports models/yolo11s.onnx
./scripts/get_sample.sh       # downloads a public sample clip to data/samples/
make demo                     # Docker: RTSP simulator, pipeline, API, Redis, MLflow, Grafana
```

| Service | URL |
|---|---|
| Web console | http://localhost:8000 |
| API docs (OpenAPI) | http://localhost:8000/docs |
| Grafana | http://localhost:3000 |
| MLflow | http://localhost:5000 |

Cameras, zones and rules are configured in [`configs/cameras.yaml`](configs/cameras.yaml).
Polygons use normalised coordinates, so they work at any resolution.

To render an annotated video and stills from your own footage:

```bash
python scripts/render_demo.py --video data/samples/your_clip.mp4 \
    --zones configs/demo_zones.yaml --imgsz 1280 --out docs/media
```

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/v1/events` | Query events: filter by camera, type, zone, time; cursor pagination |
| `GET` | `/v1/events/stream` | Live Server-Sent Events, resumable with `Last-Event-ID` |
| `GET` | `/v1/cameras` | Live camera status from pipeline heartbeats |
| `GET` | `/v1/snapshots/{key}` | Evidence image for an event |
| `GET` | `/healthz` · `/readyz` · `/metrics` | Liveness, readiness, Prometheus |

```json
{
  "type": "loitering", "camera_id": "cam-gate-01", "zone_name": "Loading dock",
  "track_id": 42, "class_name": "person", "confidence": 0.87, "dwell_seconds": 20.1,
  "bbox": [0.61, 0.40, 0.68, 0.83], "snapshot_key": "cam-gate-01/1765862400_loitering_ab12cd34.jpg"
}
```

API keys are enabled with `VISIONOPS_API_KEYS='["..."]'` and sent in the `X-API-Key` header.

## Training and continuous retraining

```bash
dvc repro                                  # prepare → train → evaluate → export (ONNX)
python training/evaluate.py --enforce      # promotion gate
python training/export.py --tensorrt       # TensorRT FP16 engine + Triton model repo (GPU)
python training/benchmark.py --backend triton --concurrency 8
```

The [`retrain`](.github/workflows/retrain.yml) workflow runs weekly:

1. Pulls newly completed CVAT labelling jobs and versions them with DVC.
2. Trains on a GPU runner and logs everything to MLflow, tagged with the git SHA and the data hash.
3. Evaluates on a content-hash-stable test split against the current production model.
4. Builds the TensorRT FP16 engine and registers it as `staging`.
5. Opens a pull request with the metric diff for review.

The [`promote`](.github/workflows/promote.yml) workflow, which requires reviewer approval, moves
it to `production`. Triton then picks it up from S3 without a restart.

## Deploying to AWS

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars
terraform init -backend-config="bucket=<state-bucket>" -backend-config="region=ap-south-1"
terraform apply
```

This provisions a VPC, an ECS cluster with a GPU capacity provider (one Triton + pipeline task
per GPU), the API on Fargate behind an ALB, ElastiCache Redis, S3 buckets (models, evidence,
DVC), ECR, Secrets Manager, CloudWatch alarms, and a GitHub OIDC role. CI then builds images and
rolls them out with automatic rollback on failed deployments.

## Project structure

```
src/visionops/
├── ingest/       RTSP reader: latest-frame buffer, TCP, reconnect, FPS limiter
├── inference/    letterbox, YOLO11 decode, NMS; ONNX Runtime and Triton backends
├── tracking/     ByteTrack + Kalman filter
├── analytics/    zone geometry, intrusion/loitering state machine
├── events/       Redis Streams publisher, evidence snapshots (local/S3)
├── pipeline/     per-camera workers, sharding, health checks, metrics
└── api/          FastAPI service and web console
training/         CVAT pull, dataset prep, training, evaluation gate, export, registry, benchmark
infra/terraform/  AWS infrastructure
docker/           API, pipeline, Triton and training images
.github/          CI, deploy, retrain and promote workflows
tests/            unit and integration tests
```

## Roadmap

- NVDEC hardware video decoding to offload H.264/H.265 decode from the CPU
- Multi-camera re-identification for tracking people across views
- Line-crossing counts and occupancy analytics
- Alert routing (Slack, email, webhooks) as a Redis consumer group

## License

[MIT](LICENSE)
