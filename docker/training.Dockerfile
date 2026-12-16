# GPU training + TensorRT export image. Same 24.08 release as Triton => matching TensorRT 10.3.
FROM nvcr.io/nvidia/tensorrt:24.08-py3
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 git \
    && rm -rf /var/lib/apt/lists/*
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
WORKDIR /workspace
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e ".[training,pipeline]"
COPY training ./training
COPY triton ./triton
COPY params.yaml dvc.yaml ./
CMD ["dvc", "repro"]
