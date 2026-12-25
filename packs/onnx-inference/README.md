# ONNX Runtime Inference Example Pack

External FrameDAG native example/test pack (`example.onnx-inference`). It shows
from scratch how to implement inference algorithm nodes against the stable
FrameDAG C ABI and run them through the platform end-to-end.

## What is inside

- `native/src/OrtPlugin.cpp` — `framedag_register_operators` entrypoint plus
  `ort.yolo_detect` / `ort.classifier` typed descriptors (`<framedag_sdk/framedag_operator.h>`
  + `<framedag_sdk/framedag_operator_cpp.h>`). `Create/Configure/Process/Destroy` implement
  Letterbox + ONNX Runtime inference + decode/NMS + classification annotations.
- `native/src/OrtPluginExtensions.cpp` — optional plugin ABI exports:
  - `framedag_plugin_capabilities()` advertises ORT execution-provider derived
    worker backends (`ort_cpu`, `ort_cuda`, `ort_openvino`, ...);
  - `framedag_benchmark_model()` implements `/v1/models/:id/benchmark` in the
    plugin so the platform worker does not depend on ONNX Runtime headers.
- `native/src/OrtBackend.{h,cpp}` — session options / Execution Provider
  normalization and CPU fallback.
- Shared preprocessing/YOLO decode/classification helpers come from the
  FrameDAG C++ SDK (`sdk/cpp/include/framedag_sdk/framedag_inference.h` +
  `libframedag_sdk.a`), not duplicated in this pack.
- `native/CMakeLists.txt` — standalone CMake project linking the FrameDAG C++
  SDK and producing `build/onnx/plugins/libframedag_plugin_ort.so`.
- `scripts/build_native.sh` — builds the plugin using the platform C ABI headers
  and the ONNX Runtime SDK (`FRAMEDAG_ORT_DIR`, platform build cache, or
  `third_party/onnxruntime`). `scripts/setup_ort_sdk.sh` can download the SDK
  into `build/deps/onnxruntime`.
- `scripts/gen_test_onnx.py` — deterministic `test_yolo.onnx` / `test_cls.onnx`
  fixture generator (stdlib only, small Conv/MatMul graphs with synthetic weights).
- `pipelines/*.json` — full inference DAG, metadata-injection, classifier-only
  and image-graph bridge templates.
- `tests/test_onnx_e2e.py` — platform e2e test.

`ov.*` and `trt.*` operators live in their separate packs
(`example.openvino-inference` / `example.tensorrt-inference`).

## Build and run

Prerequisite: built `framedag-platform` (`build/services/control_plane`,
`build/services/engine_worker`, `build/plugins`) and ONNX Runtime SDK.

```bash
# optional: download ORT SDK into packs/onnx-inference/build/deps/onnxruntime
FRAMEDAG_PACK_DIR=$PWD/packs/onnx-inference bash packs/onnx-inference/scripts/setup_ort_sdk.sh

# build plugin (pack tool sets all env vars automatically)
python3 tools/framedag_pack.py build example.onnx-inference \
  --platform-root ../framedag-platform --build-dir ../framedag-platform/build

# build + e2e (worker loads platform plugin dir + pack build/onnx/plugins)
python3 tools/framedag_pack.py e2e example.onnx-inference \
  --platform-root ../framedag-platform --build-dir ../framedag-platform/build
```

Direct execution:

```bash
FRAMEDAG_PLATFORM_DIR=../framedag-platform \
FRAMEDAG_BUILD_DIR=../framedag-platform/build \
FRAMEDAG_PACK_DIR=$PWD/packs/onnx-inference \
FRAMEDAG_PACK_BUILD_DIR=$PWD/packs/onnx-inference/build \
  python3 packs/onnx-inference/tests/test_onnx_e2e.py
```

The platform worker is started with two plugin directories:

```text
--plugin-dir <platform>/build/plugins          # cv/tracking/python (+ optional ov/trt)
--plugin-dir <pack>/build/onnx/plugins         # pack-built ort plugin
```

The test prints `ONNX_E2E_OK ...` and verifies:

1. Native plugin load + operator discovery (`ort.yolo_detect`, `ort.classifier`);
2. `POST /v1/models` upload metadata/cacheKey and pack-plugin benchmark
   (real `Ort::Session::Run` warmup/timed samples with `fps > 0`, non-zero
   latency percentiles and valid tensor metadata);
3. model metadata injection (`model_id` -> `ort.yolo_detect` config);
4. full DAG `source.test_pattern -> cv.preprocess -> cv.threshold_contour ->
   ort.yolo_detect -> ort.classifier -> track.bytetrack -> rule.polygon_zone ->
   cv.geometry_measure -> sink.hard_example`, checking detections, measurements,
   track_id, hard_example and Event v1 (`inference.detection`,
   `inference.classification`, `algorithm.measurement`, `rule.zone_intrusion`,
   `quality.judgement`);
5. classifier-only and image-graph bridge DAGs;
6. Event v1 source attribution from the plugin's `inference_runs`.
