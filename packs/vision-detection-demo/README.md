# Vision Detection Demo Pack

Reference multi-file detection algorithm pack for FrameDAG (`example.vision-detection-demo`).

Demonstrates:
- `runtimeEnv.python` isolation managed by `uv`
- Multi-file Python imports inside a pack (`src/train.py` importing `src/model_utils.py`)
- Detection training recipe (`box_template_detector`) accepting YOLO and COCO archives
- Streaming epoch metrics (`metrics.jsonl`), checkpoints (`checkpoints.json`), and primary metric declaration (`val_mAP50`)
- Post-training exporter (`export_detector_bundle`) emitting a deployment bundle and `preprocessContract`
- Inference operator (`demo_box_detect_py`) consuming the trained bundle
