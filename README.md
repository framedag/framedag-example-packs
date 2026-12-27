<p align="center">
  <img src="https://raw.githubusercontent.com/framedag/framedag/main/brand/framedag-mark.svg" alt="FrameDAG Packs" width="72" height="72" />
</p>

<h1 align="center">FrameDAG Packs</h1>

<p align="center">
  <strong>Official &amp; community operator, inference, and training packs for <a href="https://github.com/framedag/framedag">FrameDAG</a></strong>
</p>

<p align="center">
  <a href="https://github.com/framedag/framedag-packs/actions/workflows/ci.yml"><img src="https://github.com/framedag/framedag-packs/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-10B981.svg" alt="License: Apache-2.0" /></a>
  <a href="https://github.com/framedag/framedag-packs/labels/good%20first%20issue"><img src="https://img.shields.io/github/issues/framedag/framedag-packs/good%20first%20issue?color=7C3AED&label=good%20first%20issue" alt="Good First Issues" /></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="https://github.com/framedag/framedag">FrameDAG Core</a> · <a href="CONTRIBUTING.md">Pack Author Guide</a>
</p>

---

These packs extend [FrameDAG](https://github.com/framedag/framedag) via its stable **Python SDK** (`python.custom_op`, zero-copy `/dev/shm`, `Event v1`, artifacts) and **native C ABI plugin/trainer interface** (ONNX Runtime, OpenVINO, TensorRT, LibTorch). They are intentionally decoupled from core so heavy SDKs and non-commercial research weights stay isolated.

## Available Packs (8)

| Pack | ID | Operator(s) | Runtime | Docs |
| --- | --- | --- | --- | --- |
| **ONNX Runtime** | `example.onnx-inference` | `ort.yolo_detect`, `ort.classifier` | C++ native plugin + benchmark ABI | [`packs/onnx-inference`](packs/onnx-inference/README.md) |
| **OpenVINO** | `example.openvino-inference` | `ov.yolo_detect`, `ov.classifier` | C++ native plugin (CPU/GPU/NPU) | [`packs/openvino-inference`](packs/openvino-inference/README.md) |
| **TensorRT** | `example.tensorrt-inference` | `trt.yolo_detect`, `trt.classifier` | C++ native plugin (CUDA/FP16) | [`packs/tensorrt-inference`](packs/tensorrt-inference/README.md) |
| **LibTorch Training** | `example.libtorch-training` | `torch.classifier` + trainer | C++ native plugin + `framedag_trainer` | [`packs/libtorch-training`](packs/libtorch-training/README.md) |
| **SAM** | `foundation.sam` | `sam_segment_py` | Python SDK (SlimSAM / SAM ONNX) | [`packs/sam`](packs/sam/README.md) |
| **VGGT** | `foundation.vggt` | `vggt_reconstruct_py` | Python SDK (multi-view 3D, *CC-BY-NC-4.0 weights*) | [`packs/vggt`](packs/vggt/README.md) |
| **4D Gaussian Splatting** | `foundation.fourdgs` | `fourdgs_reconstruct_py` | Python SDK (single/multi-view dynamic 3D) | [`packs/fourdgs`](packs/fourdgs/README.md) |
| **Vision Detection Demo** | `example.vision-detection-demo` | `demo_box_detect_py` | Python SDK (fixture/training demo) | [`packs/vision-detection-demo`](packs/vision-detection-demo/) |

Detailed guides: [`docs/FOUNDATION_MODELS.md`](docs/FOUNDATION_MODELS.md) · [`docs/4D_GAUSSIAN_SPLATTING.md`](docs/4D_GAUSSIAN_SPLATTING.md)

---

## Build & Submit Your First Pack in 10 Minutes

Adding a Python operator pack is the easiest way to contribute to FrameDAG — no C++ compiler needed!

**1. Create a pack manifest** at `packs/<your-pack>/framedag-pack.json` (schema: [`schemas/framedag-pack.v1.schema.json`](schemas/framedag-pack.v1.schema.json)):

```json
{
  "schema": "framedag.pack.v1",
  "id": "community.my-op",
  "name": "My Awesome Operator",
  "version": "0.1.0",
  "license": "Apache-2.0",
  "requires": { "framedag": ">=0.1.0", "sdk": "framedag-sandbox>=0.1.0", "python": ">=3.10" },
  "operators": [
    {
      "id": "my_awesome_op",
      "entry": "src/my_awesome_op.py",
      "description": "One-line description of what this operator does.",
      "capabilities": ["event_v1"]
    }
  ],
  "python": { "requirements": "requirements.txt" }
}
```

**2. Write your operator** at `packs/<your-pack>/src/my_awesome_op.py`:

```python
from framedag_sdk import FrameView, operator, with_image, emit_event

@operator("my_awesome_op")
def my_awesome_op(frame: FrameView, config: dict):
    img = frame.array  # Zero-copy NumPy view over /dev/shm (BGR8)
    annotations = dict(frame.annotations)
    emit_event(annotations, event_type="custom.detected", category="vision", severity="info")
    return with_image(annotations, img, "BGR8")
```

**3. Validate locally & open a PR** (stdlib-only — zero extra installs!):

```bash
python3 tools/framedag_pack.py validate
python3 -m unittest discover -s tests -p 'test_pack_tool.py' -v
```

### Wanted Community Packs (`good first issue`)

| Idea | Suggested Runtime | Status |
| --- | --- | --- |
| **YOLO11 / Ultralytics ONNX** | Python SDK + ONNX Runtime | [Open for PR](https://github.com/framedag/framedag-packs/labels/good%20first%20issue) |
| **PaddleOCR** | Python SDK | [Open for PR](https://github.com/framedag/framedag-packs/labels/good%20first%20issue) |
| **Depth Anything V2** | Python SDK | [Open for PR](https://github.com/framedag/framedag-packs/labels/good%20first%20issue) |
| **SAM 2 Video Segmentation** | Python SDK | [Open for PR](https://github.com/framedag/framedag-packs/labels/good%20first%20issue) |
| **Whisper Audio Sidecar (`AudioView`)** | Python SDK | [Open for PR](https://github.com/framedag/framedag-packs/labels/good%20first%20issue) |

---

## CLI Tooling (`tools/framedag_pack.py`)

Uses only the Python standard library:

```bash
# List packs & operators
python3 tools/framedag_pack.py list [--json]

# Validate manifests, referenced files, no-weights policy & demo SHA256 sums
python3 tools/framedag_pack.py validate

# Register Python operators with a running FrameDAG Control Plane
python3 tools/framedag_pack.py register --url http://127.0.0.1:4000 --token "$FRAMEDAG_TOKEN"
# Inspect payload without uploading:
python3 tools/framedag_pack.py register --dry-run

# Build native plugin packs (requires sibling ../framedag and built SDK)
python3 tools/framedag_pack.py build example.onnx-inference \
  --platform-root ../framedag --build-dir ../framedag/build

# Run full pack build + e2e suite against FrameDAG
python3 tools/framedag_pack.py e2e --platform-root ../framedag --build-dir ../framedag/build
```

## Dependencies & Testing

Install optional Python dependencies into the FrameDAG Python runtime separately (FrameDAG never runs `pip install` during deployment):

```bash
uv pip install --python /opt/framedag-python/bin/python -r packs/sam/requirements.txt
```

```bash
# Contract/CLI tests (stdlib only, runs in CI)
python3 -m unittest discover -s tests -p 'test_pack_tool.py' -v

# Optional GPU / research-model integration tests
FRAMEDAG_PLATFORM_DIR=../framedag FRAMEDAG_ENABLE_RESEARCH_MODELS=1 \
FRAMEDAG_ACCEPT_NONCOMMERCIAL_MODELS=1 \
  /opt/framedag-python/bin/python -m unittest discover -s tests -p 'test_*_example.py' -v
```

## License & Weight Policy

- **Pack code & tooling**: Apache-2.0 (`LICENSE`, `NOTICE`, `REUSE.toml`).
- **Model weights are never committed**: CI blocks `.safetensors`, `.pt`, `.pth`, `.ckpt`, `.onnx`, and `.gguf` files. Pin upstream URIs, revisions, and SHA256 digests inside `packs/*/assets/models.json`.
- **Non-commercial weights are gated**: VGGT-1B weights are CC-BY-NC-4.0; enabling VGGT checks requires explicit `FRAMEDAG_ACCEPT_NONCOMMERCIAL_MODELS=1`. See [`NOTICE.md`](NOTICE.md) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Automated compliance**: CI runs `reuse lint`, `./scripts/package-notices.sh --check`, Syft CycloneDX SBOM generation, and `scripts/license_policy.py`.
