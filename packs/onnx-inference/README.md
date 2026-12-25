# ONNX Runtime Inference Example Pack

External FrameDAG example/test pack (`example.onnx-inference`) for ONNX Runtime
inference operators (`ort.yolo_detect`, `ort.classifier`). The operators are
provided by the platform's built-in ONNX Runtime plugin; this pack carries the
deterministic model generator, pipeline tests/configs and complete e2e test.

- Operators (builtin): `ort.yolo_detect`, `ort.classifier`
  (optional `ov.yolo_detect`, `ov.classifier`, `trt.yolo_detect`,
  `trt.classifier` when native backend plugins are built).
- Model fixture generator: `scripts/gen_test_onnx.py` (stdlib only, emits
  deterministic `test_yolo.onnx` and `test_cls.onnx`; weights are synthetic).
- Pipeline templates: `pipelines/full_inference_dag.json`,
  `model_metadata_injection.json`, `classifier_only.json`,
  `image_graph_onnx.json`.
- E2E test: `tests/test_onnx_e2e.py`.

## Run e2e via pack tool

Prerequisite: build `framedag-platform` so `build/services/control_plane`,
`build/services/engine_worker` and `build/plugins/libframedag_plugin_ort.so`
exist.

```bash
python3 tools/framedag_pack.py e2e example.onnx-inference \
  --platform-root ../framedag-platform \
  --build-dir ../framedag-platform/build
```

Direct execution:

```bash
FRAMEDAG_PLATFORM_DIR=../framedag-platform \
FRAMEDAG_BUILD_DIR=../framedag-platform/build \
  python3 packs/onnx-inference/tests/test_onnx_e2e.py
```

The test prints `ONNX_E2E_OK ...` and covers:

1. Generating test ONNX models and starting real control plane + worker;
2. `POST /v1/models` upload metadata/cacheKey and worker benchmark (`fps > 0`);
3. model metadata injection (`model_id` -> `ort.yolo_detect` config);
4. full DAG `source.test_pattern -> cv.preprocess -> cv.threshold_contour ->
   ort.yolo_detect -> ort.classifier -> track.bytetrack -> rule.polygon_zone ->
   cv.geometry_measure -> sink.hard_example`, checking detections, measurements,
   track_id, hard_example, Event v1 (`inference.detection`,
   `inference.classification`, `algorithm.measurement`, `rule.zone_intrusion`,
   `quality.judgement`);
5. classifier-only and image-graph bridge DAGs;
6. optional OpenVINO / TensorRT plugin inference when those plugins are built.
