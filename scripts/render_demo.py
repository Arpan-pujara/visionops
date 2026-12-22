"""Render an annotated demo video + stills from the real pipeline components.

Runs the same code path as production (detector -> ByteTrack -> RuleEngine) on a video file and
draws zones, tracks, trails, dwell timers, and a live event sidebar. Use it for README/portfolio
media and for eyeballing zone placement on a new camera.

    python scripts/render_demo.py --video data/samples/concourse.mp4 \
        --model models/yolo11s.onnx --zones configs/demo_zones.yaml --out docs/media

    # on a GPU box, against Triton:
    python scripts/render_demo.py --backend triton --triton-url localhost:8001 ...

Outputs: demo.mp4, demo.gif, frame_*.png, events.json, run_stats.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from visionops.analytics.rules import RuleEngine
from visionops.config import CameraConfig, TrackerConfig
from visionops.events.snapshots import SnapshotStore
from visionops.inference.detector import OnnxDetector, TritonDetector
from visionops.schemas import EventType
from visionops.tracking.bytetrack import ByteTracker

COCO_HEAD = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck"]

# Palette (RGB)
# Phanova "Nightglow" palette (phanova.in). RED/AMBER stay semantic: intrusion / loitering.
BG = (13, 8, 24)
PANEL = (26, 18, 48)
BORDER = (44, 33, 69)
TEXT = (244, 238, 255)
MUTED = (154, 143, 181)
TEAL = (185, 140, 255)  # tracks (lilac)
RED = (255, 107, 129)
AMBER = (245, 185, 66)
BLUE = (247, 168, 216)  # pink accent

FONT_CANDIDATES = {
    "regular": [
        "/usr/share/fonts/opentype/inter/Inter-Medium.otf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "DejaVuSans.ttf",
    ],
    "bold": [
        "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "DejaVuSans-Bold.ttf",
    ],
    "mono": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "DejaVuSansMono.ttf",
    ],
}


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES[kind]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def hex_alpha(img: np.ndarray, poly: np.ndarray, color_bgr, alpha: float) -> None:
    overlay = img.copy()
    cv2.fillPoly(overlay, [poly], color_bgr, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)


def bgr(rgb):
    return rgb[::-1]


def rounded(draw: ImageDraw.ImageDraw, box, fill, r=8, outline=None):
    draw.rounded_rectangle(box, radius=r, fill=fill, outline=outline)


class Renderer:
    def __init__(
        self,
        camera: CameraConfig,
        scale: float,
        sidebar_w: int,
        backend_label: str,
        show_latency: bool = True,
    ):
        self.show_latency = show_latency
        self.camera = camera
        self.scale = scale
        self.sidebar_w = sidebar_w
        self.backend_label = backend_label
        self.f_sm = font("regular", 13)
        self.f_md = font("regular", 15)
        self.f_lg = font("bold", 18)
        self.f_xl = font("bold", 30)
        self.f_mono = font("mono", 13)
        self.trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=18))
        self.flash: dict[int, tuple[EventType, int]] = {}  # track -> (type, frames left)
        self.banner: tuple[str, tuple, int] | None = None

    def zone_style(self, z):
        return (RED, "RESTRICTED") if z.intrusion else (AMBER, "LOITER WATCH")

    def draw(self, frame, tracks, engine, events_all, new_events, ts, t0, stats):
        s = self.scale
        h0, w0 = frame.shape[:2]
        W, H = int(w0 * s), int(h0 * s)
        img = cv2.resize(frame, (W, H), interpolation=cv2.INTER_CUBIC)
        img = cv2.convertScaleAbs(img, alpha=0.85, beta=-5)  # dim so overlays pop

        # zones
        for z in self.camera.zones:
            color, _ = self.zone_style(z)
            poly = (np.array(z.polygon) * [W, H]).astype(np.int32)
            hex_alpha(img, poly, bgr(color), 0.16)
            cv2.polylines(img, [poly], True, bgr(color), 2, cv2.LINE_AA)

        loiter_fired = {
            (zs.rule.id, tid)
            for zs in engine.zones
            for tid, p in zs.presence.items()
            if p.loiter_fired
        }
        for ev in new_events:
            if ev.track_id is not None:
                self.flash[ev.track_id] = (ev.type, 18)
                verb = "entered" if ev.type == EventType.ZONE_INTRUSION else "loitering in"
                col = RED if ev.type == EventType.ZONE_INTRUSION else AMBER
                self.banner = (f"#{ev.track_id} {verb} {ev.zone_name}", col, 36)

        dwell_labels = []
        colors: dict[int, tuple] = {}
        for t in tracks:
            x1, y1, x2, y2 = (t.box * s).astype(int)
            fx, fy = (x1 + x2) // 2, y2
            self.trails[t.track_id].append((fx, fy))
            color = TEAL
            for zs in engine.zones:
                p = zs.presence.get(t.track_id)
                if p and p.confirmed:
                    color = RED if zs.rule.intrusion else AMBER
                    if zs.rule.loiter_seconds and p.entered_at is not None:
                        dwell_labels.append(
                            (
                                fx,
                                y2 + 4,
                                ts - p.entered_at,
                                (zs.rule.id, t.track_id) in loiter_fired,
                            )
                        )
            pts = list(self.trails[t.track_id])
            for i in range(1, len(pts)):
                cv2.line(img, pts[i - 1], pts[i], bgr(color), 1 + (2 * i) // len(pts), cv2.LINE_AA)
            thick = 2
            if t.track_id in self.flash:
                et, left = self.flash[t.track_id]
                thick = 4 if left % 6 < 3 else 2
                color = RED if et == EventType.ZONE_INTRUSION else AMBER
            cv2.rectangle(img, (x1, y1), (x2, y2), bgr(color), thick, cv2.LINE_AA)
            cv2.circle(img, (fx, fy), 3, bgr(color), -1, cv2.LINE_AA)
            colors[t.track_id] = color
        self.flash = {k: (et, n - 1) for k, (et, n) in self.flash.items() if n > 1}

        # canvas with sidebar
        canvas = np.full((H, W + self.sidebar_w, 3), bgr(BG), np.uint8)
        canvas[:, :W] = img
        pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)

        # track labels
        for t in tracks:
            x1, y1, _, _ = (t.box * s).astype(int)
            label = f"#{t.track_id}"
            tw = d.textlength(label, font=self.f_sm)
            rounded(d, (x1, y1 - 18, x1 + tw + 8, y1 - 2), colors[t.track_id], r=4)
            d.text((x1 + 4, y1 - 18), label, font=self.f_sm, fill=BG)
        for x, y, dwell, fired in dwell_labels:
            label = f"{dwell:4.1f}s"
            tw = d.textlength(label, font=self.f_mono)
            col = AMBER if fired else (255, 255, 255)
            rounded(d, (x - tw / 2 - 5, y, x + tw / 2 + 5, y + 17), (0, 0, 0), r=4, outline=col)
            d.text((x - tw / 2, y + 1), label, font=self.f_mono, fill=col)

        # zone chips
        for z in self.camera.zones:
            color, kind = self.zone_style(z)
            px, py = int(min(p[0] for p in z.polygon) * W), int(min(p[1] for p in z.polygon) * H)
            text = f"{kind} · {z.name}"
            tw = d.textlength(text, font=self.f_sm)
            rounded(d, (px + 6, py + 6, px + tw + 22, py + 28), color, r=5)
            d.text((px + 14, py + 9), text, font=self.f_sm, fill=BG)

        # HUD
        hud = f"{self.camera.name}   ·   {len(tracks)} tracks"
        if self.show_latency:
            hud += f"   ·   {self.backend_label} {stats['infer_ms']:.0f} ms"
        tw = d.textlength(hud, font=self.f_md)
        rounded(d, (14, 14, 94 + tw + 16, 46), (0, 0, 0), r=8)
        d.ellipse((26, 25, 36, 35), fill=RED)
        d.text((44, 21), "LIVE", font=self.f_lg, fill=TEXT)
        d.text((94, 22), hud, font=self.f_md, fill=TEXT)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))
        sw = d.textlength(stamp, font=self.f_mono)
        rounded(d, (W - sw - 30, 14, W - 14, 46), (0, 0, 0), r=8)
        d.text((W - sw - 22, 22), stamp, font=self.f_mono, fill=TEXT)

        # banner
        if self.banner:
            text, col, n = self.banner
            bw = d.textlength(text, font=self.f_lg) + 120
            bx = (W - bw) / 2
            rounded(d, (bx, H - 66, bx + bw, H - 22), (0, 0, 0), r=10, outline=col)
            kind = "INTRUSION" if col == RED else "LOITERING"
            rounded(d, (bx + 10, H - 58, bx + 102, H - 30), col, r=6)
            d.text((bx + 16, H - 55), kind, font=self.f_sm, fill=BG)
            d.text((bx + 112, H - 56), text, font=self.f_lg, fill=TEXT)
            self.banner = (text, col, n - 1) if n > 1 else None

        self._sidebar(d, W, H, events_all, len(tracks), t0, ts, stats)
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

    def _sidebar(self, d, x0, H, events, n_tracks, t0, ts, stats):
        x, w = x0 + 20, self.sidebar_w - 40
        d.text((x, 20), "VisionOps", font=self.f_xl, fill=TEXT)
        d.text(
            (x + 2, 58), f"{self.camera.id}  ·  site warehouse-ahm-01", font=self.f_sm, fill=MUTED
        )

        n_int = sum(e.type == EventType.ZONE_INTRUSION for e in events)
        n_loi = sum(e.type == EventType.LOITERING for e in events)
        tiles = [
            ("Active tracks", str(n_tracks), TEAL),
            ("Intrusions", str(n_int), RED),
            ("Loitering", str(n_loi), AMBER),
            ("Detector", f"{stats['infer_ms']:.0f} ms", BLUE)
            if self.show_latency
            else ("Events", str(len(events)), BLUE),
        ]
        tw_, th_ = (w - 12) / 2, 74
        for i, (label, val, col) in enumerate(tiles):
            tx = x + (i % 2) * (tw_ + 12)
            ty = 92 + (i // 2) * (th_ + 12)
            rounded(d, (tx, ty, tx + tw_, ty + th_), PANEL, r=10, outline=BORDER)
            d.rectangle((tx, ty + 12, tx + 3, ty + th_ - 12), fill=col)
            d.text((tx + 16, ty + 12), label, font=self.f_sm, fill=MUTED)
            d.text((tx + 16, ty + 32), val, font=self.f_xl, fill=TEXT)

        y = 92 + 2 * (th_ + 12) + 14
        d.text((x, y), "Event feed", font=self.f_lg, fill=TEXT)
        d.text((x + w - 120, y + 3), "Rule engine ●", font=self.f_sm, fill=TEAL)
        y += 32
        for ev in list(reversed(events))[: max(0, int((H - y - 10) / 58))]:
            col = RED if ev.type == EventType.ZONE_INTRUSION else AMBER
            kind = "INTRUSION" if ev.type == EventType.ZONE_INTRUSION else "LOITERING"
            rounded(d, (x, y, x + w, y + 50), PANEL, r=8, outline=BORDER)
            rounded(d, (x + 10, y + 9, x + 92, y + 27), col, r=4)
            d.text((x + 16, y + 10), kind, font=self.f_sm, fill=BG)
            d.text((x + 102, y + 9), f"track #{ev.track_id}", font=self.f_md, fill=TEXT)
            ago = ts - ev.ts
            d.text((x + w - 62, y + 10), f"{ago:4.1f}s ago", font=self.f_sm, fill=MUTED)
            detail = ev.zone_name or ""
            if ev.dwell_seconds:
                detail += f"  ·  dwell {ev.dwell_seconds:.1f}s"
            detail += f"  ·  conf {ev.confidence:.2f}"
            d.text((x + 10, y + 30), detail, font=self.f_sm, fill=MUTED)
            y += 58


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--zones", required=True, help="YAML with one camera entry (id, name, zones)")
    ap.add_argument("--model", default="models/yolo11s.onnx")
    ap.add_argument("--backend", choices=["onnx", "triton"], default="onnx")
    ap.add_argument("--triton-url", default="localhost:8001")
    ap.add_argument("--out", default="docs/media")
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--sidebar", type=int, default=420)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--stills", default="0.35,0.6,0.85", help="fractions of the video to save")
    ap.add_argument("--start-ts", type=float, default=time.time())
    ap.add_argument("--imgsz", type=int, default=640, help="1280 helps small/distant people")
    ap.add_argument(
        "--hide-latency", action="store_true", help="omit ms (e.g. offline CPU renders)"
    )
    ap.add_argument("--gif-seconds", type=float, default=10)
    ap.add_argument("--snapshots", default=None, help="dir to write per-event evidence JPEGs")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    camera = CameraConfig.model_validate(yaml.safe_load(Path(args.zones).read_text()))
    kw = dict(input_size=args.imgsz, conf=args.conf, iou=0.45)
    if args.backend == "triton":
        det = TritonDetector(args.triton_url, "yolo11", **kw)
        label = "Triton TRT"
    else:
        det = OnnxDetector(
            Path(args.model), ["CUDAExecutionProvider", "CPUExecutionProvider"], **kw
        )
        label = "ONNX " + ("GPU" if "CUDA" in det.session.get_providers()[0] else "CPU")
    det.warmup(2)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tracker = ByteTracker(TrackerConfig(), frame_rate=fps)
    engine = RuleEngine(camera, COCO_HEAD, site_id="warehouse-ahm-01")
    renderer = Renderer(camera, args.scale, args.sidebar, label, not args.hide_latency)
    stills = {int(float(f) * n_frames) for f in args.stills.split(",")}

    snaps = SnapshotStore(args.snapshots) if args.snapshots else None
    ffmpeg = None
    events, latencies, track_counts = [], [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts = args.start_ts + i / fps
        t0 = time.perf_counter()
        dets = det.detect([frame])[0]
        dets = dets.filter(dets.class_ids == 0)  # people only for this demo
        tracks = tracker.update(dets)
        new = engine.process(tracks, ts, frame.shape[1], frame.shape[0])
        latencies.append((time.perf_counter() - t0) * 1000)
        if snaps:
            for ev in new:
                ev.snapshot_key = snaps.save(ev, frame)
        events += new
        track_counts.append(len(tracks))
        stats = {"infer_ms": float(np.median(latencies[-30:]))}
        img = renderer.draw(frame, tracks, engine, events, new, ts, args.start_ts, stats)
        if ffmpeg is None:
            h, w = img.shape[:2]
            ffmpeg = subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-s",
                    f"{w}x{h}",
                    "-r",
                    str(fps),
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(out / "demo.mp4"),
                ],
                stdin=subprocess.PIPE,
            )
        ffmpeg.stdin.write(img.tobytes())
        if i in stills:
            cv2.imwrite(str(out / f"frame_{i:04d}.png"), img)
        i += 1
    ffmpeg.stdin.close()
    ffmpeg.wait()
    if snaps:
        snaps.close()

    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-t",
            str(args.gif_seconds),
            "-i",
            str(out / "demo.mp4"),
            "-vf",
            "fps=10,scale=850:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];"
            "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
            str(out / "demo.gif"),
        ],
        check=True,
    )
    (out / "events.json").write_text(
        json.dumps([json.loads(e.model_dump_json()) for e in events], indent=2)
    )
    run = {
        "frames": i,
        "video_fps": fps,
        "backend": label,
        "latency_ms_p50": round(float(np.percentile(latencies, 50)), 1),
        "latency_ms_p95": round(float(np.percentile(latencies, 95)), 1),
        "max_tracks": int(max(track_counts)),
        "events": len(events),
        "intrusions": sum(e.type == EventType.ZONE_INTRUSION for e in events),
        "loitering": sum(e.type == EventType.LOITERING for e in events),
    }
    (out / "run_stats.json").write_text(json.dumps(run, indent=2))
    print(run)


if __name__ == "__main__":
    main()
