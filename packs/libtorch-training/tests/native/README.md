# Native LibTorch workflow test (moved from framedag-platform)

`test_libtorch_workflow.cpp` is the original C++ GTest case that validates
`framedag_torch` training, model save/load and classification consistency
(CPU and optional CUDA). It is preserved here as a manual/native test and is
not executed by `framedag_pack.py e2e`, which runs the full platform-level
`tests/test_libtorch_e2e.py` instead.

To compile it against a built platform checkout, build the platform with
LibTorch enabled (`-DFRAMEDAG_ENABLE_LIBTORCH=ON -DFRAMEDAG_LIBTORCH_DIR=...`)
and link the test against `framedag_torch`, GTest, OpenCV and nlohmann_json
using the platform `tests/test_support.h` helpers.
