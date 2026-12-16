# syntax=docker/dockerfile:1.7
# The pipeline does decode + pre/post-processing on CPU and sends tensors to Triton (GPU) over
# gRPC on localhost, so it doesn't need a CUDA base image. ONNX Runtime CPU is included as a
# fallback backend for local dev.
FROM python:3.11-slim AS build
WORKDIR /src
RUN pip install --no-cache-dir build
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m build --wheel --outdir /dist

FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 VISIONOPS_LOG_JSON=true
# ffmpeg libs for OpenCV's RTSP/H.264/H.265 demux+decode
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home --uid 10001 app
COPY --from=build /dist/*.whl /tmp/
RUN pip install --no-cache-dir "$(ls /tmp/*.whl)[pipeline]" boto3 && rm /tmp/*.whl
USER app
WORKDIR /home/app
COPY --chown=app configs ./configs
EXPOSE 9100
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
  CMD ["visionops-pipeline", "--healthcheck"]
ENTRYPOINT ["visionops-pipeline"]
