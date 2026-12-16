"""Throughput benchmark: PyTorch vs ONNX Runtime vs Triton/TensorRT FP16.

    python training/benchmark.py --backend torch  --weights artifacts/best.pt
    python training/benchmark.py --backend onnx   --model artifacts/export/model.onnx
    python training/benchmark.py --backend triton --url localhost:8001 --concurrency 8

Reports end-to-end FPS (pre + infer + post) per GPU. ``--concurrency`` simulates N camera
workers hitting Triton at once, which is what lets the dynamic batcher form batches - single-
stream numbers understate Triton's multi-camera throughput.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from visionops.inference.detector import OnnxDetector, TritonDetector


def frames(n: int, h: int = 1080, w: int = 1920) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(n)]


def bench_detector(det, imgs, concurrency: int, seconds: float) -> dict:
    det.warmup(10)
    lat: list[float] = []

    def worker(i: int) -> int:
        n, end = 0, time.perf_counter() + seconds
        while time.perf_counter() < end:
            t0 = time.perf_counter()
            det.detect([imgs[(i + n) % len(imgs)]])
            lat.append(time.perf_counter() - t0)
            n += 1
        return n

    t0 = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as ex:
        total = sum(ex.map(worker, range(concurrency)))
    wall = time.perf_counter() - t0
    lat.sort()
    return {
        "fps": round(total / wall, 1),
        "p50_ms": round(statistics.median(lat) * 1000, 2),
        "p99_ms": round(lat[int(len(lat) * 0.99) - 1] * 1000, 2),
        "concurrency": concurrency,
    }


def bench_torch(weights: str, imgs, seconds: float) -> dict:
    from ultralytics import YOLO

    m = YOLO(weights)
    for im in imgs[:10]:
        m.predict(im, verbose=False)
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        m.predict(imgs[n % len(imgs)], verbose=False)
        n += 1
    return {"fps": round(n / (time.perf_counter() - t0), 1), "concurrency": 1}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["torch", "onnx", "triton"], required=True)
    ap.add_argument("--weights", default="artifacts/best.pt")
    ap.add_argument("--model", default="artifacts/export/model.onnx")
    ap.add_argument("--url", default="localhost:8001")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=20)
    args = ap.parse_args()

    imgs = frames(32)
    kw = dict(input_size=640, conf=0.25, iou=0.45)
    if args.backend == "torch":
        res = bench_torch(args.weights, imgs, args.seconds)
    elif args.backend == "onnx":
        det = OnnxDetector(
            Path(args.model), ["CUDAExecutionProvider", "CPUExecutionProvider"], **kw
        )
        res = bench_detector(det, imgs, args.concurrency, args.seconds)
    else:
        det = TritonDetector(args.url, "yolo11", **kw)
        res = bench_detector(det, imgs, args.concurrency, args.seconds)
    print({"backend": args.backend, **res})


if __name__ == "__main__":
    main()
