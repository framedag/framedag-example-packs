# OpenVINO Native Inference Example Pack

External FrameDAG native example pack (`example.openvino-inference`). It
implements Intel OpenVINO inference nodes from scratch against the stable
FrameDAG C ABI, declares its operator metadata/model bindings in the pack
manifest, and verifies platform integration end-to-end.

## Contents

- `native/src/OpenVinoPlugin.cpp` — `ov.yolo_detect` / `ov.classifier` typed
  descriptors, ONNX model loading through OpenVINO, preprocessing/postprocessing,
  Event v1 inference provenance, plus `framedag_plugin_capabilities` and
  `framedag_benchmark_model` (real InferRequest benchmark) exports.
- Shared inference helpers come from the FrameDAG C++ SDK
  (`sdk/cpp/include/framedag_sdk/framedag_inference.h` + `libframedag_sdk.a`).
- `native/CMakeLists.txt` + `scripts/build_native.sh` — links the SDK and builds
  `build/openvino/plugins/libframedag_plugin_openvino.so` when an OpenVINO SDK
  is found (`FRAMEDAG_OPENVINO_DIR`, platform build cache, or `/opt/openvino`).
- `framedag-pack.json` — `modelBinding` rules tell the control plane how to
  inject uploaded model metadata into `ov.*` nodes (`model_path`, `device`,
  `precision`, `backend_options`) without prefix-specific platform code.
- `scripts/gen_test_onnx.py` — deterministic Conv/MatMul fixture model generator.
- `pipelines/yolo_detect.json`, `tests/test_openvino_e2e.py` — e2e test.

## Build and run

```bash
python3 tools/framedag_pack.py e2e example.openvino-inference \
  --platform-root ../framedag-platform --build-dir ../framedag-platform/build
```

If no OpenVINO SDK is installed, the build script skips native compilation and
the e2e test prints `OPENVINO_E2E_SKIPPED` and exits successfully.
