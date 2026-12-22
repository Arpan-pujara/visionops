#!/usr/bin/env bash
# Assemble a self-contained Hugging Face Space in space/dist/ from this repo.
#   ./space/build_space.sh            (run from the repo root)
# Then upload space/dist/ to your Space (see space/DEPLOY.md).
set -euo pipefail
cd "$(dirname "$0")/.."
out=space/dist
rm -rf "$out"
mkdir -p "$out"/{src,vendor,samples,models}

# 1. The project's own pipeline code (no API/Redis/Triton parts are needed for the demo)
cp -r src/visionops "$out/src/"
rm -rf "$out/src/visionops/api" "$out/src/visionops/pipeline" "$out/src/visionops/ingest"
find "$out/src" -name __pycache__ -prune -exec rm -rf {} +

# 2. The renderer used for the README media, with labels that are true for this demo
sed -e 's/"LIVE"/"DEMO"/' \
    -e 's/rounded(d, (14, 14, 94 + tw + 16, 46)/rounded(d, (14, 14, 106 + tw + 16, 46)/' \
    -e 's/d.text((94, 22), hud/d.text((106, 22), hud/' \
    -e 's/site warehouse-ahm-01/Phanova Lab demo/' \
    scripts/render_demo.py > "$out/vendor/render_demo.py"

# 3. App, theme and Space metadata
cp space/app.py space/phanova_theme.py space/test_space.py space/requirements.txt space/packages.txt "$out/"
cp space/SPACE_README.md "$out/README.md"
cp LICENSE "$out/"

# 4. Sample clip and a full-quality preview render
test -f data/samples/concourse.mp4 || ./scripts/get_sample.sh
cp data/samples/concourse.mp4 "$out/samples/"
cp docs/media/demo.mp4 "$out/samples/preview.mp4"

# 5. Model: YOLO11s exported to ONNX (static 640 input, batch 1 is all the demo needs)
if [ ! -f models/yolo11s.onnx ]; then
  python3 -m pip install -q ultralytics onnx onnxslim
  mkdir -p models && (cd models && yolo export model=yolo11s.pt format=onnx imgsz=640 opset=17 simplify=True && rm -f yolo11s.pt)
fi
cp models/yolo11s.onnx "$out/models/"

du -sh "$out"
echo "Space ready in $out"
