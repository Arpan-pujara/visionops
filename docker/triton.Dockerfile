# Triton Inference Server. Keep this tag in lockstep with docker/training.Dockerfile:
# TensorRT engines only load on the TensorRT version that built them.
FROM nvcr.io/nvidia/tritonserver:24.08-py3
ENV MODEL_REPOSITORY=/models
EXPOSE 8000 8001 8002
HEALTHCHECK --interval=15s --timeout=3s --start-period=120s --retries=5 \
  CMD curl -sf localhost:8000/v2/health/ready || exit 1
# MODEL_REPOSITORY can be s3://bucket/production/model_repository on ECS (IAM task role auth).
# Poll mode picks up new version dirs pushed by training/register.py without a restart.
CMD ["sh", "-c", "tritonserver --model-repository=${MODEL_REPOSITORY} --model-control-mode=poll --repository-poll-secs=60 --strict-readiness=true --log-verbose=0"]
