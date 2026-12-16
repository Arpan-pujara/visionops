"""Export best.pt -> ONNX -> TensorRT FP16 and lay out a Triton model repository.

    python training/export.py               # ONNX only (any machine)
    python training/export.py --tensorrt    # + TensorRT engine (needs an NVIDIA GPU)

IMPORTANT: a TensorRT engine is tied to the GPU architecture and TensorRT version that built it.
Build it inside nvcr.io/nvidia/tensorrt:<TAG> where <TAG> matches the Triton image
(docker/triton.Dockerfile), on the same GPU family as production (e.g. g5 = A10G, sm_86).
The retrain workflow does this on a GPU runner; see .github/workflows/retrain.yml.

Output:
    artifacts/export/model.onnx
    artifacts/model_repository/yolo11/config.pbtxt
    artifacts/model_repository/yolo11/<version>/model.plan   (TensorRT)  or  model.onnx
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path

import onnx
from ultralytics import YOLO

from common import ARTIFACTS, ROOT, load_params, write_json

TEMPLATE = ROOT / "triton" / "config.pbtxt.tmpl"


def export_onnx(ep: dict, imgsz: int) -> Path:
    path = Path(
        YOLO(str(ARTIFACTS / "best.pt")).export(
            format="onnx",
            imgsz=imgsz,
            opset=ep["opset"],
            dynamic=ep["dynamic"],
            simplify=ep["simplify"],
            half=False,
        )
    )
    out = ARTIFACTS / "export" / "model.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(path, out)
    onnx.checker.check_model(str(out))
    return out


def build_engine(onnx_path: Path, ep: dict, imgsz: int) -> Path:
    engine = onnx_path.with_suffix(".plan")
    shape = lambda b: f"images:{b}x3x{imgsz}x{imgsz}"  # noqa: E731
    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine}",
        f"--minShapes={shape(ep['trt_min_batch'])}",
        f"--optShapes={shape(ep['trt_opt_batch'])}",
        f"--maxShapes={shape(ep['trt_max_batch'])}",
        f"--memPoolSize=workspace:{ep['trt_workspace_mb']}M",
    ]
    if ep["trt_fp16"]:
        cmd.append("--fp16")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    return engine


def write_model_repo(
    model_file: Path, ep: dict, imgsz: int, num_classes: int, version: int
) -> Path:
    repo = ARTIFACTS / "model_repository" / "yolo11"
    vdir = repo / str(version)
    vdir.mkdir(parents=True, exist_ok=True)
    is_trt = model_file.suffix == ".plan"
    shutil.copy2(model_file, vdir / ("model.plan" if is_trt else "model.onnx"))
    anchors = sum((imgsz // s) ** 2 for s in (8, 16, 32))  # 8400 at 640
    cfg = TEMPLATE.read_text().format(
        platform="tensorrt_plan" if is_trt else "onnxruntime_onnx",
        max_batch=ep["trt_max_batch"],
        imgsz=imgsz,
        out_ch=4 + num_classes,
        anchors=anchors,
    )
    (repo / "config.pbtxt").write_text(cfg)
    return repo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tensorrt", action="store_true")
    ap.add_argument("--version", type=int, default=int(time.time()))
    args = ap.parse_args()

    params = load_params()
    ep, imgsz = params["export"], params["train"]["imgsz"]
    onnx_path = export_onnx(ep, imgsz)
    model_file = build_engine(onnx_path, ep, imgsz) if args.tensorrt else onnx_path
    repo = write_model_repo(model_file, ep, imgsz, len(params["data"]["classes"]), args.version)
    write_json(
        ARTIFACTS / "export" / "manifest.json",
        {
            "version": args.version,
            "format": model_file.suffix.lstrip("."),
            "fp16": bool(args.tensorrt and ep["trt_fp16"]),
            "repo": str(repo),
        },
    )
    print(f"model repository ready: {repo}")


if __name__ == "__main__":
    main()
