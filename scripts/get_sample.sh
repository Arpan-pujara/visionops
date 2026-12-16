#!/usr/bin/env bash
# Download a public overhead-crowd sample clip and loop it (forward + reverse, x4) into a
# 16 s video for the local demo. Writes data/samples/concourse.mp4.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/samples
src=data/samples/_crowd_raw.mp4
curl -fsSL -o "$src" https://github.com/ultralytics/assets/releases/download/v0.0.0/solutions_ci_demo.mp4
ffmpeg -v error -y -i "$src" -filter_complex \
  "[0:v]split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1[p];[p]split[p1][p2];[p1][p2]concat=n=2:v=1[q];[q]split[q1][q2];[q1][q2]concat=n=2:v=1,setpts=N/30/TB[out]" \
  -map "[out]" -r 30 -c:v libx264 -preset veryfast -crf 16 -pix_fmt yuv420p data/samples/concourse.mp4
rm -f "$src"
echo "wrote data/samples/concourse.mp4"
