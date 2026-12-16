"""Register a gated model in MLflow and publish its Triton model repo to S3.

    python training/register.py --bucket my-visionops-models --alias staging
    python training/register.py --promote <version>          # staging -> production

Triton on ECS loads from s3://<bucket>/model_repository (see infra/terraform). Triton polls the
repository, so a new version directory goes live without restarting containers; the
version_policy keeps the previous version loaded for instant rollback.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import boto3
import mlflow
from mlflow.tracking import MlflowClient

from common import ARTIFACTS

MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "visionops-yolo11")


def upload_dir(local: Path, bucket: str, prefix: str) -> None:
    s3 = boto3.client("s3")
    for f in local.rglob("*"):
        if f.is_file():
            key = f"{prefix}/{f.relative_to(local).as_posix()}"
            s3.upload_file(str(f), bucket, key)
            print(f"s3://{bucket}/{key}")


def register(bucket: str, alias: str) -> None:
    gate = json.loads((ARTIFACTS / "gate.json").read_text())
    if not gate["passed"]:
        raise SystemExit(f"refusing to register: gate failed {gate['reasons']}")
    run_id = json.loads((ARTIFACTS / "run.json").read_text())["run_id"]
    manifest = json.loads((ARTIFACTS / "export" / "manifest.json").read_text())

    with mlflow.start_run(run_id=run_id):
        mlflow.log_artifacts(str(ARTIFACTS / "model_repository"), artifact_path="model_repository")
    mv = mlflow.register_model(f"runs:/{run_id}/model_repository", MODEL_NAME)
    client = MlflowClient()
    client.set_model_version_tag(MODEL_NAME, mv.version, "triton_version", str(manifest["version"]))
    client.set_model_version_tag(MODEL_NAME, mv.version, "format", manifest["format"])
    client.set_registered_model_alias(MODEL_NAME, alias, mv.version)

    upload_dir(ARTIFACTS / "model_repository", bucket, f"{alias}/model_repository")
    print(f"registered {MODEL_NAME} v{mv.version} as '{alias}'")


def promote(version: str, bucket: str) -> None:
    """Copy a staging model version into the production repository and move the alias."""
    client = MlflowClient()
    mv = client.get_model_version(MODEL_NAME, version)
    triton_version = mv.tags["triton_version"]
    s3 = boto3.client("s3")
    src = f"staging/model_repository/yolo11/{triton_version}/"
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=src):
        for obj in page.get("Contents", []):
            dst = obj["Key"].replace("staging/", "production/", 1)
            s3.copy_object(Bucket=bucket, Key=dst, CopySource={"Bucket": bucket, "Key": obj["Key"]})
    s3.copy_object(
        Bucket=bucket,
        Key="production/model_repository/yolo11/config.pbtxt",
        CopySource={"Bucket": bucket, "Key": "staging/model_repository/yolo11/config.pbtxt"},
    )
    client.set_registered_model_alias(MODEL_NAME, "production", version)
    print(f"promoted {MODEL_NAME} v{version} (triton {triton_version}) to production")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default=os.environ.get("MODEL_BUCKET"))
    ap.add_argument("--alias", default="staging")
    ap.add_argument("--promote", metavar="VERSION")
    args = ap.parse_args()
    if args.promote:
        promote(args.promote, args.bucket)
    else:
        register(args.bucket, args.alias)


if __name__ == "__main__":
    main()
