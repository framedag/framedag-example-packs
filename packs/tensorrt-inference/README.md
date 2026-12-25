# TensorRT Native Inference Example Pack

External FrameDAG native example pack (`example.tensorrt-inference`). It
implements NVIDIA TensorRT inference nodes from scratch against the stable
FrameDAG C ABI, declares its operator metadata/model bindings in the pack
manifest, and verifies platform integration end-to-end.

## Contents

- `native/src/TensorRtPlugin.cpp` — `trt.yolo_detect` / `trt.classifier` typed
  descriptors (ONNX parser -> TensorRT engine cache -> CUDA buffers), Event v1
  inference provenance, plus `framedag_plugin_capabilities` and
  `framedag_benchmark_model` (real CUDA enqueue/stream benchmark) exports.
- Shared inference helpers come from the FrameDAG C++ SDK
  (`sdk/cpp/include/framedag_sdk/framedag_inference.h` + `libframedag_sdk.a`).
- `native/CMakeLists.txt` + `scripts/build_native.sh` — links the SDK and builds
  `build/tensorrt/plugins/libframedag_plugin_tensorrt.so` when TensorRT/CUDA
  SDKs are found (`FRAMEDAG_TENSORRT_DIR`, platform build cache, or `/opt/tensorrt`).
- `framedag-pack.json` — `modelBinding` rules tell the control plane how to
  inject uploaded model metadata into `trt.*` nodes (`model_path`, `precision`,
  `backend_options`, `device_id`, `workspace_mb`, `cache_dir`).
- `scripts/gen_test_onnx.py` — deterministic Conv/MatMul fixture model generator.
- `pipelines/yolo_detect.json`, `tests/test_tensorrt_e2e.py` — e2e test.

## Build and run

```bash
python3 tools/framedag_pack.py e2e example.tensorrt-inference \
  --platform-root ../framedag-platform --build-dir ../framedag-platform/build
```

If no TensorRT/CUDA SDK is installed, the build script skips native compilation
and the e2e test prints `TENSORRT_E2E_SKIPPED` and exits successfully.
