"""Pull newly labelled data from CVAT as an Ultralytics-YOLO export.

    python training/cvat_pull.py --project-id 12 --since 2026-12-01T00:00:00Z

Uses the CVAT v2 REST API (export -> poll request -> download). Only *completed* jobs are pulled,
so half-labelled work never leaks into training. The export lands in data/raw/cvat/<project>/
which DVC tracks; `dvc add` + `dvc push` happen in CI after this script.
"""

from __future__ import annotations

import argparse
import io
import os
import time
import zipfile
from pathlib import Path

import requests

from common import DATA, write_json

FORMAT = "Ultralytics YOLO Detection 1.0"


class CVAT:
    def __init__(self, url: str, token: str) -> None:
        self.url = url.rstrip("/")
        self.s = requests.Session()
        self.s.headers["Authorization"] = f"Token {token}"

    def get(self, path: str, **kw):
        r = self.s.get(f"{self.url}{path}", timeout=60, **kw)
        r.raise_for_status()
        return r

    def completed_task_ids(self, project_id: int, since: str | None) -> list[int]:
        ids, page = [], 1
        while True:
            data = self.get(
                "/api/jobs", params={"project_id": project_id, "page": page, "page_size": 100}
            ).json()
            for job in data["results"]:
                if job["state"] == "completed" and (since is None or job["updated_date"] >= since):
                    ids.append(job["task_id"])
            if not data.get("next"):
                break
            page += 1
        return sorted(set(ids))

    def export_task(self, task_id: int, out_dir: Path) -> None:
        r = self.s.post(
            f"{self.url}/api/tasks/{task_id}/dataset/export",
            params={"format": FORMAT, "save_images": True},
            timeout=60,
        )
        r.raise_for_status()
        rq_id = r.json()["rq_id"]
        for _ in range(360):  # up to 30 min
            req = self.get(f"/api/requests/{rq_id}").json()
            if req["status"] == "finished":
                blob = self.get(req["result_url"].replace(self.url, ""), stream=True).content
                zipfile.ZipFile(io.BytesIO(blob)).extractall(out_dir / f"task_{task_id}")
                return
            if req["status"] == "failed":
                raise RuntimeError(f"CVAT export failed for task {task_id}: {req.get('message')}")
            time.sleep(5)
        raise TimeoutError(f"CVAT export timed out for task {task_id}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--project-id", type=int, default=int(os.environ.get("CVAT_PROJECT_ID", 0)))
    p.add_argument("--since", default=None, help="ISO timestamp; only jobs completed after")
    args = p.parse_args()

    cvat = CVAT(os.environ["CVAT_URL"], os.environ["CVAT_TOKEN"])
    out = DATA / "raw" / "cvat" / f"project_{args.project_id}"
    out.mkdir(parents=True, exist_ok=True)

    tasks = cvat.completed_task_ids(args.project_id, args.since)
    already = {d.name for d in out.iterdir() if d.is_dir()}
    new = [t for t in tasks if f"task_{t}" not in already]
    print(f"completed tasks: {len(tasks)}, new: {len(new)}")
    for t in new:
        print(f"exporting task {t} ...")
        cvat.export_task(t, out)

    # Consumed by the retrain workflow to decide whether retraining is worth running.
    write_json(DATA / "raw" / "cvat" / "pull_summary.json", {"new_tasks": new, "total": len(tasks)})


if __name__ == "__main__":
    main()
