# VisionOps architecture

## Runtime data flow

```
 RTSP cameras ──► StreamReader (thread/cam) ──► CameraWorker ──gRPC──► Triton (TensorRT FP16)
                  latest-frame mailbox          letterbox/NMS         dynamic batching across
                  reconnect + backoff           ByteTrack             all camera workers
                  fps limiter                   RuleEngine
                                                    │
                                                    ▼
                                        Redis Streams  visionops:events ──► FastAPI
                                        (+ camera heartbeats)                /v1/events, SSE stream
                                                    │                        /v1/cameras
                                        S3 snapshots (evidence JPEGs)
```

One **inference task** = one GPU = Triton + pipeline containers sharing `localhost`.
Cameras are hash-sharded across tasks (`VISIONOPS_SHARD=i/n`), so adding a GPU = adding a shard.

## Why each piece exists

| Concern | Decision | Reason |
|---|---|---|
| RTSP lag | Background `grab()` loop, single-slot mailbox | OpenCV buffers frames; reading slower than the camera makes latency grow without bound. Dropping stale frames keeps latency flat. |
| RTSP transport | Forced TCP | UDP loses packets on real networks -> smeared frames -> false detections. |
| Throughput | TensorRT FP16 engine in Triton, dynamic batching (2 ms queue) | Single-frame requests from N cameras get merged into GPU batches. FP16 roughly doubles throughput over FP32 on Ampere with negligible mAP loss. |
| Pre/post on CPU | numpy letterbox + NMS, shared by every backend | Same code path for ONNX/TensorRT/Triton, so backends can be swapped and tested without a GPU. |
| Tracking | ByteTrack (two-stage association) | Low-confidence detections rescue occluded tracks, cutting ID switches. An ID switch resets the loitering timer, so this matters more than raw MOTA. |
| False alarms | Foot point, N-frame debounce, exit grace, per-(zone, track) cooldown | Boundary flicker and one person walking in/out repeatedly are the main sources of alert spam. |
| Event bus | Redis Streams (not pub/sub) | Durable, replayable, consumer groups; SSE clients resume with `Last-Event-ID`. |
| Liveness | Heartbeat file + Redis heartbeat keys (TTL 15 s) | ECS restarts wedged workers; the API reports camera status without talking to the pipeline. |

## MLOps loop

```
CVAT (completed jobs) ─► cvat_pull.py ─► data/raw (DVC, S3) ─► prepare (content-hash splits)
   ─► train (YOLO11, MLflow) ─► evaluate (gate: floors + no regression vs production)
   ─► export (ONNX ─► TensorRT FP16, Triton repo) ─► register (MLflow alias "staging", S3 staging/)
   ─► PR with `dvc metrics diff` ─► human review ─► promote.yml (alias "production", S3 production/)
   ─► Triton polls S3, hot-loads the new version (previous one kept for rollback)
```

* **Stable splits:** images are assigned to train/val/test by content hash, so the test set only
  grows and never leaks into training across retrains; metrics stay comparable between versions.
* **Fair comparison:** the gate re-evaluates the production model on the *current* test split.
* **Reproducibility:** each MLflow run is tagged with the git SHA and the DVC data hash.
* **TensorRT portability:** engines are tied to the GPU architecture and TensorRT version. The training image
  and Triton image share the 24.08 NGC release, and the GPU runner is the same family as
  production (A10G / `g5`).

## Production checklist (before real cameras)

- Cameras reach the VPC through site VPN / Direct Connect; never expose RTSP publicly.
- Put RTSP passwords and API keys in the Secrets Manager secret (`VISIONOPS_API_KEYS` is a JSON list).
- Upload the site config: `aws s3 cp configs/cameras.yaml s3://<models_bucket>/configs/cameras.yaml`.
- Set an ACM certificate (`certificate_arn`) so the ALB serves HTTPS.
- Calibrate `conf_threshold` and zone rules per site from a week of footage; review alert precision.
- Privacy: retention on the snapshots bucket is 90 days; adjust to local law (e.g. India's DPDP Act).
