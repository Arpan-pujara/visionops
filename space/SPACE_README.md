---
title: VisionOps · Phanova Lab
emoji: 🎥
colorFrom: purple
colorTo: pink
sdk: gradio
app_file: app.py
pinned: false
license: mit
short_description: Detect, track and alert on zone intrusion and loitering.
---

# VisionOps: try-it demo

A CPU version of [VisionOps](https://github.com/Arpan-pujara/visionops), a Phanova Lab prototype by
Arpan Pujara. It runs the project's real detector (YOLO11, ONNX), tracker (ByteTrack) and zone rule
engine on a short clip and returns an annotated video with an event log.

The full system (TensorRT on NVIDIA Triton, Redis Streams, AWS GPU deployment and a retraining loop)
lives in the repository but isn't hosted here.

**Privacy:** uploads are deleted right after processing and results within 10 minutes. Nothing is
stored or used for training.

Sample clip: Ultralytics public demo assets. Model: YOLO11s (Ultralytics, AGPL-3.0).
