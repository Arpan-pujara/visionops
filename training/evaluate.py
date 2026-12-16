"""Evaluate the candidate on the held-out test split and apply the promotion gate.

Gate (params.yaml:evaluate):
  1. absolute floors: mAP50-95 >= min_map50_95, person recall >= min_person_recall
  2. no regression: candidate mAP50-95 >= production mAP50-95 - max_regression,
     where production = MLflow registered model alias "production", re-evaluated on the
     *same* test split (so the comparison is apples to apples as the test set grows).

Writes metrics/eval.json and artifacts/gate.json; exits 1 if the gate fails so CI stops.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

import mlflow
from mlflow.tracking import MlflowClient
from ultralytics import YOLO

from common import ARTIFACTS, DATA, ROOT, load_params, write_json

MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "visionops-yolo11")


def evaluate(weights: str, ep: dict, classes: list[str]) -> dict:
    m = YOLO(weights).val(
        data=str(DATA / "processed" / "dataset.yaml"),
        split="test",
        conf=ep["conf"],
        iou=ep["iou"],
        plots=False,
        verbose=False,
    )
    per_class_recall = {classes[i]: float(m.box.r[j]) for j, i in enumerate(m.box.ap_class_index)}
    return {
        "map50_95": float(m.box.map),
        "map50": float(m.box.map50),
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "person_recall": per_class_recall.get("person", 0.0),
        "per_class_recall": per_class_recall,
    }


def production_weights() -> str | None:
    client = MlflowClient()
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, "production")
    except Exception:
        return None
    path = client.download_artifacts(mv.run_id, "weights/best.pt", tempfile.mkdtemp())
    return path


def main() -> None:
    params = load_params()
    ep, classes = params["evaluate"], params["data"]["classes"]
    run_id = json.loads((ARTIFACTS / "run.json").read_text())["run_id"]

    cand = evaluate(str(ARTIFACTS / "best.pt"), ep, classes)
    prod_path = production_weights()
    prod = evaluate(prod_path, ep, classes) if prod_path else None

    reasons = []
    if cand["map50_95"] < ep["min_map50_95"]:
        reasons.append(f"mAP50-95 {cand['map50_95']:.4f} < floor {ep['min_map50_95']}")
    if cand["person_recall"] < ep["min_person_recall"]:
        reasons.append(
            f"person recall {cand['person_recall']:.4f} < floor {ep['min_person_recall']}"
        )
    if prod and cand["map50_95"] < prod["map50_95"] - ep["max_regression"]:
        reasons.append(f"regression vs production: {cand['map50_95']:.4f} < {prod['map50_95']:.4f}")

    gate = {"passed": not reasons, "reasons": reasons, "candidate": cand, "production": prod}
    write_json(
        ROOT / "metrics" / "eval.json", {k: v for k, v in cand.items() if k != "per_class_recall"}
    )
    write_json(ARTIFACTS / "gate.json", gate)

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({f"test_{k}": v for k, v in cand.items() if isinstance(v, float)})
        if prod:
            mlflow.log_metrics(
                {f"prod_test_{k}": v for k, v in prod.items() if isinstance(v, float)}
            )
        mlflow.set_tag("gate_passed", str(gate["passed"]).lower())
        mlflow.log_dict(gate, "gate.json")

    print(json.dumps(gate, indent=2))
    # Under `dvc repro` we always succeed so outputs are cached; CI enforces with --enforce.
    if "--enforce" in sys.argv and not gate["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
