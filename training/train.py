"""Fine-tune YOLO11 on the prepared dataset and log everything to MLflow.

    MLFLOW_TRACKING_URI=http://mlflow:5000 python training/train.py

Logged per run: all params.yaml values, git SHA, DVC data hash, per-epoch metrics, final
weights, and the Ultralytics results plots. The run id is written to artifacts/run.json so the
downstream DVC stages (evaluate/export/register) attach to the same run.
"""

from __future__ import annotations

import os
import shutil

import mlflow
from ultralytics import YOLO
from ultralytics import settings as ul_settings

from common import ARTIFACTS, DATA, dvc_data_hash, git_sha, load_params, write_json

EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT", "visionops-detector")


def main() -> None:
    params = load_params()
    tp = params["train"]
    ul_settings.update({"mlflow": False})  # we log explicitly; avoid duplicate auto-runs

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"yolo11-{git_sha()[:7]}") as run:
        mlflow.set_tags(
            {
                "git_sha": git_sha(),
                "data_md5": dvc_data_hash() or "n/a",
                "base_model": tp["base_model"],
            }
        )
        mlflow.log_params({f"train.{k}": v for k, v in tp.items()})
        mlflow.log_params({f"data.{k}": v for k, v in params["data"].items() if k != "class_map"})
        mlflow.log_artifact(str(DATA / "processed" / "dataset.yaml"))

        model = YOLO(tp["base_model"])

        def on_fit_epoch_end(trainer):
            metrics = {
                k.replace("(", "_").replace(")", "").replace("/", "_"): float(v)
                for k, v in trainer.metrics.items()
            }
            metrics.update(
                {
                    f"train_{k}": float(v)
                    for k, v in trainer.label_loss_items(trainer.tloss, prefix="loss").items()
                }
            )
            mlflow.log_metrics(metrics, step=trainer.epoch)

        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        train_kw = {k: v for k, v in tp.items() if k != "base_model"}
        results = model.train(
            data=str(DATA / "processed" / "dataset.yaml"),
            project=str(ARTIFACTS / "runs"),
            name="train",
            exist_ok=True,
            seed=params["data"]["seed"],
            deterministic=True,
            **train_kw,
        )

        save_dir = results.save_dir
        best = ARTIFACTS / "best.pt"
        shutil.copy2(save_dir / "weights" / "best.pt", best)
        mlflow.log_artifact(str(best), artifact_path="weights")
        for plot in ("results.png", "confusion_matrix_normalized.png", "PR_curve.png"):
            if (save_dir / plot).exists():
                mlflow.log_artifact(str(save_dir / plot), artifact_path="plots")

        final = {
            "map50_95": float(results.box.map),
            "map50": float(results.box.map50),
            "precision": float(results.box.mp),
            "recall": float(results.box.mr),
        }
        mlflow.log_metrics({f"final_{k}": v for k, v in final.items()})
        write_json(ARTIFACTS / "run.json", {"run_id": run.info.run_id, "experiment": EXPERIMENT})
        write_json(ARTIFACTS.parent / "metrics" / "train.json", final)
        print(f"run {run.info.run_id}: {final}")


if __name__ == "__main__":
    main()
