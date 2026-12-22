"""Quick checks for the Space app (run from space/dist after build_space.sh): python -m pytest -q test_space.py"""

import os
import time
from pathlib import Path

import app


def test_sample_clip_end_to_end():
    video, rows, summary = app.analyse("Sample clip", None, list(app.PRESETS)[0], 4, progress=lambda *a, **k: None)
    assert Path(video).exists() and Path(video).stat().st_size > 50_000
    assert "frames" in summary and rows, "expected at least one event on the sample clip"
    assert {r[1] for r in rows} <= {"Intrusion", "Loitering"}


def test_upload_is_deleted_after_processing(tmp_path):
    src = tmp_path / "upload.mp4"
    src.write_bytes(app.SAMPLE.read_bytes())
    app.analyse("Upload your own", str(src), list(app.PRESETS)[2], 4, progress=lambda *a, **k: None)
    assert not src.exists()


def test_old_results_are_swept():
    old = app.RESULT_DIR / "visionops-old.mp4"
    old.write_bytes(b"x")
    past = time.time() - app.RESULT_TTL_SECONDS - 5
    os.utime(old, (past, past))
    assert app.sweep_results() >= 1 and not old.exists()
