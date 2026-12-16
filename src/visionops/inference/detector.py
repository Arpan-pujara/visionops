"""Detector backends.

* ``OnnxDetector``   - ONNX Runtime (CUDA EP on GPU, CPU EP on a laptop). Used for local dev and
                       as a fallback when Triton is unavailable.
* ``TritonDetector`` - NVIDIA Triton over gRPC, serving the TensorRT FP16 engine. Triton's
                       dynamic batcher merges concurrent requests from all camera workers into GPU
                       batches, which is where most of the multi-camera throughput comes from.

Both share the same numpy pre/post-processing so results are backend-independent.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from visionops.config import DetectorBackend, Settings
from visionops.inference.processing import decode_yolo11, letterbox, to_tensor
from visionops.logs import get_logger
from visionops.metrics import INFER_LATENCY
from visionops.schemas import Detections

log = get_logger(__name__)


class Detector(ABC):
    backend: str = "base"

    def __init__(self, input_size: int, conf: float, iou: float, fp16_input: bool = False):
        self.input_size = input_size
        self.conf = conf
        self.iou = iou
        self.fp16_input = fp16_input

    @abstractmethod
    def _infer(self, batch: np.ndarray) -> np.ndarray:
        """NCHW float batch -> raw head output (B, 4+nc, A)."""

    def warmup(self, n: int = 3) -> None:
        dummy = np.zeros((self.input_size, self.input_size, 3), np.uint8)
        for _ in range(n):
            self.detect([dummy])

    def detect(self, images: list[np.ndarray]) -> list[Detections]:
        start = time.perf_counter()
        boxed, metas = zip(*(letterbox(im, self.input_size) for im in images), strict=True)
        raw = self._infer(to_tensor(list(boxed), fp16=self.fp16_input))
        out = [decode_yolo11(raw[i], metas[i], self.conf, self.iou) for i in range(len(images))]
        INFER_LATENCY.labels(self.backend).observe((time.perf_counter() - start) / len(images))
        return out


class OnnxDetector(Detector):
    backend = "onnx"

    def __init__(self, model_path: Path, providers: list[str], **kw):
        import onnxruntime as ort

        available = set(ort.get_available_providers())
        chosen = [p for p in providers if p in available] or ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_path), opts, providers=chosen)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        super().__init__(fp16_input=inp.type == "tensor(float16)", **kw)
        log.info("onnx_detector_ready", model=str(model_path), providers=chosen)

    def _infer(self, batch: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: batch})[0]


class TritonDetector(Detector):
    backend = "triton"

    def __init__(self, url: str, model_name: str, model_version: str = "", **kw):
        import tritonclient.grpc as grpcclient

        self._grpc = grpcclient
        self.client = grpcclient.InferenceServerClient(url=url)
        self.model_name = model_name
        self.model_version = model_version
        md = self.client.get_model_metadata(model_name, model_version)
        self.input_name = md.inputs[0].name
        self.input_dtype = md.inputs[0].datatype  # "FP16" or "FP32"
        self.output_name = md.outputs[0].name
        super().__init__(fp16_input=self.input_dtype == "FP16", **kw)
        log.info("triton_detector_ready", url=url, model=model_name, dtype=self.input_dtype)

    def _infer(self, batch: np.ndarray) -> np.ndarray:
        inp = self._grpc.InferInput(self.input_name, list(batch.shape), self.input_dtype)
        inp.set_data_from_numpy(batch)
        out = self._grpc.InferRequestedOutput(self.output_name)
        res = self.client.infer(
            self.model_name, [inp], model_version=self.model_version, outputs=[out]
        )
        return res.as_numpy(self.output_name)


def build_detector(settings: Settings) -> Detector:
    common = dict(
        input_size=settings.input_size, conf=settings.conf_threshold, iou=settings.iou_threshold
    )
    if settings.detector_backend == DetectorBackend.TRITON:
        return TritonDetector(
            settings.triton_url, settings.triton_model_name, settings.triton_model_version, **common
        )
    return OnnxDetector(settings.onnx_model_path, settings.onnx_providers, **common)
