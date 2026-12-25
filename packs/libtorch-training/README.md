# LibTorch Training and Inference Example Pack

External FrameDAG example/test pack (`example.libtorch-training`) for the
LibTorch training workflow and `torch.classifier` inference operator. It
contains no built-in platform changes: the pack holds the e2e test cases,
pipeline example, Playwright UI test and recorded evidence.

- Example inference DAG: `examples/classifier_inference_dag.json`
  (`torch.classifier` with `model_id` metadata injection).
- E2E test: `tests/test_libtorch_e2e.py` — starts control plane, worker and
  `framedag_trainer`, uploads a synthetic dataset, trains a small CNN on CUDA
  (or CPU fallback), checks model registration (`runtime=libtorch`), deploys
  `torch.classifier`, triggers inference and verifies `inference.classification`
  events from `libtorch_cuda` / `libtorch_cpu`.
- Manual Playwright UI e2e: `tests/playwright/training_gpu_e2e.js` with
  recorded screenshots/report in `docs/e2e/training-gpu/`.
- Moved native C++ test: `tests/native/test_libtorch_workflow.cpp` (see
  `tests/native/README.md`).

## Run e2e via pack tool

Prerequisite: build `framedag-platform` with LibTorch enabled so
`build/services/trainer/framedag_trainer` and
`build/plugins/libframedag_plugin_torch.so` exist.

```bash
python3 tools/framedag_pack.py e2e example.libtorch-training \
  --platform-root ../framedag-platform \
  --build-dir ../framedag-platform/build
```

Direct execution:

```bash
FRAMEDAG_PLATFORM_DIR=../framedag-platform \
FRAMEDAG_BUILD_DIR=../framedag-platform/build \
  python3 packs/libtorch-training/tests/test_libtorch_e2e.py
```

The test prints `TRAINING_E2E_OK <modelId> <valAccuracy> <device> <backend>` on
success and exits nonzero with `LIBTORCH_E2E_FAILED` on failure.

## Playwright UI evidence

Follow `docs/e2e/training-gpu/REPORT.md`; the script is
`tests/playwright/training_gpu_e2e.js` and writes screenshots/report into
`docs/e2e/training-gpu/` by default.
