# LibTorch Training and Inference Example Pack

External FrameDAG native example/test pack (`example.libtorch-training`). It
shows from scratch how to implement a LibTorch training backend and inference
algorithm node against the platform's generic extension points, then verifies
the full dataset → training → model registration → inference → event flow.

## What is inside

- `native/plugin/TorchModels.{h,cpp}` — LibTorch implementation of the
  `small_cnn_classifier` training loop (dataset split, CNN forward/backward,
  AdamW, validation metrics, `torch::save`/`load`, CUDA/CPU selection) and
  TorchScript/native classification loading + prediction.
- `native/plugin/TorchPlugin.cpp` — typed C ABI plugin registering
  `torch.classifier` (`<framedag_sdk/framedag_operator.h>` + `<framedag_sdk/framedag_operator_cpp.h>`),
  appending classification annotations and `inference_runs` via the FrameDAG C++
  SDK (`<framedag_sdk/framedag_inference.h>`), and exporting `framedag_plugin_capabilities`
  (`libtorch_cpu` / `libtorch_cuda`) plus `framedag_benchmark_model` (real
  classifier forward-pass benchmark on CPU/CUDA).
- `native/trainer/main.cpp` — standalone `framedag_trainer` executable that
  reads `job.json`, calls the training library, writes progress/metrics/logs,
  `model.pt` / `model-manifest.json` / `result.json`.
- `native/CMakeLists.txt` — builds `build/torch/plugins/libframedag_plugin_torch.so`,
  `build/torch/bin/framedag_trainer`, and optionally the native GTest workflow
  test (`test_libtorch_workflow`).
- `scripts/build_native.sh` — configures/builds with LibTorch from
  `FRAMEDAG_LIBTORCH_DIR`, platform build cache, or `$HOME/Source/libtorch`.
- `examples/classifier_inference_dag.json` — inference DAG example.
- `tests/test_libtorch_e2e.py` — platform e2e test.
- `tests/native/test_libtorch_workflow.cpp` — native C++ workflow test
  (training convergence, save/load, CPU/CUDA inference consistency).
- `tests/playwright/training_gpu_e2e.js` + `docs/e2e/training-gpu/` — manual
  Studio Playwright test, report, logs and screenshots.

## Platform integration

- Worker loads core plugins plus the pack plugin directory via repeated
  `--plugin-dir` (or `FRAMEDAG_PLUGIN_DIRS`).
- Control plane discovers the pack-built trainer from the pack manifest
  (`trainer.binary`, resolved under the pack build directory) passed through
  `FRAMEDAG_PACK_MANIFESTS` (or `FRAMEDAG_TRAINER_BIN` override).
- Control plane training APIs, job storage/progress/logs, model auto-registration
  and model metadata injection remain generic platform services.

## Build and run

Prerequisite: built `framedag-platform` (`build/services/control_plane`,
`build/services/engine_worker`, `build/plugins`) and LibTorch SDK.

```bash
# build plugin + trainer + native test
python3 tools/framedag_pack.py build example.libtorch-training \
  --platform-root ../framedag-platform --build-dir ../framedag-platform/build

# build + full platform e2e
python3 tools/framedag_pack.py e2e example.libtorch-training \
  --platform-root ../framedag-platform --build-dir ../framedag-platform/build

# native LibTorch GTest (after build)
LD_LIBRARY_PATH=$HOME/Source/libtorch/lib:$LD_LIBRARY_PATH \
  packs/libtorch-training/build/torch/bin/test_libtorch_workflow
```

Direct e2e execution (after `framedag_pack.py build`):

```bash
FRAMEDAG_PLATFORM_DIR=../framedag-platform \
FRAMEDAG_BUILD_DIR=../framedag-platform/build \
FRAMEDAG_PACK_DIR=$PWD/packs/libtorch-training \
FRAMEDAG_PACK_BUILD_DIR=$PWD/packs/libtorch-training/build \
  python3 packs/libtorch-training/tests/test_libtorch_e2e.py
```

The e2e test prints `TRAINING_E2E_OK <modelId> <valAccuracy> <device> <backend>`
on success and exits nonzero with `LIBTORCH_E2E_FAILED` on failure.

## Playwright UI evidence

Follow `docs/e2e/training-gpu/REPORT.md`; export the pack manifest via
`FRAMEDAG_PACK_MANIFESTS` (or set `FRAMEDAG_TRAINER_BIN` to the pack-built
trainer) and start the worker with the pack plugin directory. The script is
`tests/playwright/training_gpu_e2e.js` and writes screenshots/report into
`docs/e2e/training-gpu/` by default.
