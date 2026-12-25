# Native LibTorch workflow test

`test_libtorch_workflow.cpp` validates the pack's `TorchModels` implementation:
training convergence on a synthetic classification dataset, model save/load and
CPU/CUDA inference consistency.

It is built automatically by `packs/libtorch-training/native/CMakeLists.txt`
when GTest is available:

```bash
python3 tools/framedag_pack.py build example.libtorch-training \
  --platform-root ../framedag-platform --build-dir ../framedag-platform/build
LD_LIBRARY_PATH=$HOME/Source/libtorch/lib:$LD_LIBRARY_PATH \
  packs/libtorch-training/build/torch/bin/test_libtorch_workflow
```

The platform-level e2e test is `tests/test_libtorch_e2e.py`.
