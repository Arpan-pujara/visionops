"""VisionOps: try-it demo (Hugging Face Spaces, CPU).

Runs the project's real pipeline code (YOLO11 ONNX detector -> ByteTrack -> zone rule engine ->
renderer) on a short video and returns the annotated result with its event log.

Privacy: uploads and results live in temporary storage only, are never logged or kept, and are
deleted after processing / within 10 minutes (Gradio cache cleanup).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "src"), str(HERE / "vendor")]

from render_demo import COCO_HEAD, Renderer  # noqa: E402  (the project's own renderer)
from visionops.analytics.rules import RuleEngine  # noqa: E402
from visionops.config import CameraConfig, TrackerConfig  # noqa: E402
from visionops.inference.detector import OnnxDetector  # noqa: E402
from visionops.schemas import EventType  # noqa: E402
from visionops.tracking.bytetrack import ByteTracker  # noqa: E402

from phanova_theme import ABOUT, CSS, FOOTER, HEAD, JS, LAB_CSS, PRIVACY_NOTE, header, theme  # noqa: E402

MODEL = HERE / "models" / "yolo11s.onnx"
SAMPLE = HERE / "samples" / "concourse.mp4"

MAX_SECONDS = float(os.getenv("VO_MAX_SECONDS", "12"))  # longest stretch of video analysed
TARGET_FPS = float(os.getenv("VO_TARGET_FPS", "8"))  # frames analysed per second of video
MAX_UPLOAD_MB = int(os.getenv("VO_MAX_UPLOAD_MB", "40"))
OUT_WIDTH = 960  # rendered video width (before the sidebar)

# Zone presets in normalised coordinates (x, y), so they fit any resolution.
SAMPLE_ZONES = [
    dict(id="restricted-dock", name="Loading dock", polygon=[[0.64, 0.58], [0.99, 0.58], [0.99, 0.99], [0.64, 0.99]],
         intrusion=True, cooldown_seconds=60),
    dict(id="meeting-point", name="Meeting point", polygon=[[0.12, 0.38], [0.32, 0.38], [0.32, 0.70], [0.12, 0.70]],
         intrusion=False, cooldown_seconds=60),
]
PRESETS = {
    "Right side restricted · centre loiter watch": [
        dict(id="restricted", name="Restricted area", polygon=[[0.66, 0.35], [0.99, 0.35], [0.99, 0.99], [0.66, 0.99]],
             intrusion=True, cooldown_seconds=60),
        dict(id="loiter", name="Watch area", polygon=[[0.30, 0.40], [0.62, 0.40], [0.62, 0.95], [0.30, 0.95]],
             intrusion=False, cooldown_seconds=60),
    ],
    "Left side restricted · centre loiter watch": [
        dict(id="restricted", name="Restricted area", polygon=[[0.01, 0.35], [0.34, 0.35], [0.34, 0.99], [0.01, 0.99]],
             intrusion=True, cooldown_seconds=60),
        dict(id="loiter", name="Watch area", polygon=[[0.38, 0.40], [0.70, 0.40], [0.70, 0.95], [0.38, 0.95]],
             intrusion=False, cooldown_seconds=60),
    ],
    "Bottom half restricted": [
        dict(id="restricted", name="Restricted area", polygon=[[0.01, 0.55], [0.99, 0.55], [0.99, 0.99], [0.01, 0.99]],
             intrusion=True, cooldown_seconds=60),
    ],
    "Whole frame loiter watch": [
        dict(id="loiter", name="Watch area", polygon=[[0.02, 0.05], [0.98, 0.05], [0.98, 0.98], [0.02, 0.98]],
             intrusion=False, cooldown_seconds=60),
    ],
}

RESULT_TTL_SECONDS = 600  # results are deleted after 10 minutes, as the privacy note promises
RESULT_DIR = Path(tempfile.gettempdir()) / "visionops-results"
RESULT_DIR.mkdir(exist_ok=True)


def sweep_results() -> int:
    """Delete rendered results older than RESULT_TTL_SECONDS. Returns how many were removed."""
    now, removed = time.time(), 0
    for f in RESULT_DIR.glob("*.mp4"):
        try:
            if now - f.stat().st_mtime > RESULT_TTL_SECONDS:
                f.unlink()
                removed += 1
        except FileNotFoundError:
            pass
    return removed


def _sweeper() -> None:
    while True:
        time.sleep(60)
        sweep_results()


threading.Thread(target=_sweeper, daemon=True, name="result-sweeper").start()

_detector: OnnxDetector | None = None
_detector_lock = threading.Lock()


def detector() -> OnnxDetector:
    global _detector
    with _detector_lock:
        if _detector is None:
            _detector = OnnxDetector(MODEL, ["CPUExecutionProvider"], input_size=640, conf=0.25, iou=0.45)
            _detector.warmup(1)
        return _detector


def camera_for(zones: list[dict], loiter_seconds: float, name: str) -> CameraConfig:
    zs = []
    for z in zones:
        z = dict(z, classes=["person"])
        if not z["intrusion"]:
            z["loiter_seconds"] = loiter_seconds
        zs.append(z)
    return CameraConfig(id="demo-cam", name=name, url="upload", zones=zs)


def _ffmpeg_writer(path: Path, w: int, h: int, fps: float) -> subprocess.Popen:
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}",
         "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE,
    )


def analyse(source: str, upload: str | None, preset: str, loiter_seconds: float, progress=gr.Progress()):
    """Run detector -> tracker -> rules -> renderer on up to MAX_SECONDS of video."""
    if source == "Sample clip":
        video, zones, cam_name = SAMPLE, SAMPLE_ZONES, "Concourse (sample)"
    else:
        if not upload:
            raise gr.Error("Upload a short video first, or choose the sample clip.")
        if Path(upload).stat().st_size > MAX_UPLOAD_MB * 1024 * 1024:
            raise gr.Error(f"Please upload a video under {MAX_UPLOAD_MB} MB.")
        video, zones, cam_name = Path(upload), PRESETS[preset], "Your video"

    workdir = Path(tempfile.mkdtemp(prefix="visionops-"))
    try:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise gr.Error("Couldn't read that video. Try an MP4 (H.264) clip.")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or int(MAX_SECONDS * src_fps)
        stride = max(1, round(src_fps / TARGET_FPS))
        eff_fps = src_fps / stride
        n_out = min(n_src // stride, int(MAX_SECONDS * eff_fps))

        camera = camera_for(zones, loiter_seconds, cam_name)
        det = detector()
        tracker = ByteTracker(TrackerConfig(), frame_rate=eff_fps)
        engine = RuleEngine(camera, COCO_HEAD, site_id="demo")
        t0 = time.time()
        renderer = None
        writer = None
        events, latencies, counts = [], [], []
        out_path = workdir / "visionops_result.mp4"

        i = kept = 0
        progress(0, desc="Analysing video…")
        while kept < n_out:
            ok, frame = cap.read()
            if not ok:
                break
            if i % stride:
                i += 1
                continue
            ts = t0 + kept / eff_fps
            start = time.perf_counter()
            dets = det.detect([frame])[0]
            dets = dets.filter(dets.class_ids == 0)  # people only
            tracks = tracker.update(dets)
            new = engine.process(tracks, ts, frame.shape[1], frame.shape[0])
            latencies.append((time.perf_counter() - start) * 1000)
            events += new
            counts.append(len(tracks))
            if renderer is None:
                renderer = Renderer(camera, OUT_WIDTH / frame.shape[1], 360, "ONNX CPU", show_latency=True)
            img = renderer.draw(frame, tracks, engine, events, new, ts, t0, {"infer_ms": float(np.median(latencies[-30:]))})
            if writer is None:
                h, w = img.shape[:2]
                writer = _ffmpeg_writer(out_path, w - (w % 2), h - (h % 2), eff_fps)
            writer.stdin.write(np.ascontiguousarray(img[: img.shape[0] - img.shape[0] % 2, : img.shape[1] - img.shape[1] % 2]).tobytes())
            kept += 1
            i += 1
            progress(kept / max(1, n_out), desc=f"Frame {kept} of {n_out}")
        cap.release()
        if writer is None:
            raise gr.Error("No frames could be read from that video.")
        writer.stdin.close()
        writer.wait()

        rows = [
            [f"{e.ts - t0:5.1f} s", "Intrusion" if e.type == EventType.ZONE_INTRUSION else "Loitering", e.zone_name,
             f"#{e.track_id}", f"{e.dwell_seconds:.1f} s" if e.dwell_seconds else "", f"{(e.confidence or 0):.2f}"]
            for e in events
        ]
        n_int = sum(e.type == EventType.ZONE_INTRUSION for e in events)
        summary = (
            f"**{kept} frames** analysed ({kept / eff_fps:.1f} s of video at {eff_fps:.0f} fps) · "
            f"detector **{np.median(latencies):.0f} ms**/frame on CPU · up to **{max(counts)} people** tracked · "
            f"**{n_int} intrusion{'s' if n_int != 1 else ''}**, **{len(events) - n_int} loitering**"
        )
        # Our working files are removed right away. The result is swept after 10 minutes, and Gradio
        # clears its own copy via delete_cache.
        final = RESULT_DIR / f"visionops-{os.urandom(6).hex()}.mp4"
        shutil.move(out_path, final)
        return str(final), rows, summary
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        if upload and source != "Sample clip":
            Path(upload).unlink(missing_ok=True)  # the uploaded original is deleted straight away


def build() -> gr.Blocks:
    with gr.Blocks(title="VisionOps · Phanova Lab", fill_width=True, delete_cache=(300, 600)) as demo:
        gr.HTML(header())
        with gr.Row(equal_height=True, elem_classes="px-row"):
            with gr.Column(scale=3, elem_classes="px-card"):
                result = gr.Video(value=str(HERE / "samples" / "preview.mp4"), label="Result", autoplay=True,
                                  loop=True, elem_classes="px-video", buttons=["download"])
                summary = gr.Markdown("Above: a full-quality render of the sample clip. Run it yourself on the right (about a minute on a free CPU).")
                events = gr.Dataframe(headers=["Time", "Event", "Zone", "Person", "Dwell", "Confidence"],
                                      label="Events", interactive=False, elem_classes="px-events", wrap=True)
            with gr.Column(scale=1, min_width=300, elem_classes=["px-card", "px-side"]):
                gr.HTML("<h4>Try it</h4>")
                source = gr.Radio(["Sample clip", "Upload your own"], value="Sample clip", label="Video")
                upload = gr.Video(sources=["upload"], label="Your video", visible=False)
                upload_hint = gr.Markdown(f"MP4 under {MAX_UPLOAD_MB} MB. The first {MAX_SECONDS:.0f} seconds are analysed.", visible=False)
                preset = gr.Dropdown(list(PRESETS), value=list(PRESETS)[0], label="Zones", visible=False)
                loiter = gr.Slider(2, 10, value=4, step=1, label="Loitering alert after (seconds)")
                run = gr.Button("Run VisionOps", variant="primary")
                gr.HTML(PRIVACY_NOTE)
                gr.HTML(ABOUT)
        gr.HTML(FOOTER)

        source.change(lambda s: (gr.update(visible=s != "Sample clip"),) * 3, source, [upload, upload_hint, preset])
        run.click(analyse, [source, upload, preset, loiter], [result, events, summary], concurrency_limit=1)
    return demo


if __name__ == "__main__":
    build().queue(max_size=8).launch(
        theme=theme(), css=CSS + LAB_CSS, head=HEAD, js=JS,
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("PORT", "7860")),
        max_file_size=f"{MAX_UPLOAD_MB}mb",
    )
