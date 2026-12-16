.DEFAULT_GOAL := help
PY ?= python3

help:  ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-16s\033[0m %s\n",$$1,$$2}'

install:  ## Dev install (venv recommended)
	$(PY) -m pip install -e ".[dev,api,pipeline]"
	pre-commit install || true

lint:  ## Ruff lint + format check
	ruff check . && ruff format --check .

fmt:  ## Auto-format
	ruff check --fix . && ruff format .

test:  ## Unit + API tests
	pytest --cov=visionops --cov-report=term-missing

model:  ## Download pretrained YOLO11s and export ONNX to models/ (for the local demo)
	$(PY) -m pip install -q ultralytics onnx onnxslim
	mkdir -p models && cd models && yolo export model=yolo11s.pt format=onnx dynamic=True opset=17 simplify=True && rm -f yolo11s.pt

demo: ## Run the full local stack (put 1-2 .mp4 files in data/samples/ first)
	@ls data/samples/*.mp4 >/dev/null 2>&1 || (echo "No sample video: run ./scripts/get_sample.sh or copy .mp4 files to data/samples/" && exit 1)
	@test -f models/yolo11s.onnx || $(MAKE) model
	docker compose up --build -d
	@echo "API: http://localhost:8000/docs  Grafana: http://localhost:3000  MLflow: http://localhost:5000"

down:  ## Stop the local stack
	docker compose down

events:  ## Tail live events (SSE)
	curl -N http://localhost:8000/v1/events/stream

train:  ## Run the DVC training pipeline (prepare -> train -> evaluate -> export)
	dvc repro

export-trt:  ## Build TensorRT FP16 engine + Triton repo (needs NVIDIA GPU)
	$(PY) training/export.py --tensorrt

bench:  ## Benchmark ONNX Runtime throughput
	$(PY) training/benchmark.py --backend onnx --model models/yolo11s.onnx --seconds 10

tf-plan:  ## Terraform plan
	cd infra/terraform && terraform init && terraform plan

.PHONY: help install lint fmt test model demo down events train export-trt bench tf-plan
