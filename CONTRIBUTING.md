# Contributing to FrameDAG Packs

Welcome! Contributing a pack here is the fastest way to get involved in the **FrameDAG** ecosystem.

## 10-Minute Python Pack Guide

1. **Fork & clone** `https://github.com/framedag/framedag-packs`.
2. **Create `packs/<your-pack>/`**:
   - `framedag-pack.json` conforming to [`schemas/framedag-pack.v1.schema.json`](schemas/framedag-pack.v1.schema.json)
   - `src/<operator_id>.py` exporting an `@operator("<operator_id>")` function (<= 512 KiB single-file entry for Phase-1 registry)
   - `requirements.txt` listing optional runtime dependencies
   - `README.md` explaining setup, inputs/outputs, and upstream model licenses
   - Optional `assets/models.json` pinning model URIs, licenses, `revision`, and `sha256`
3. **Validate locally** (stdlib only — no extra installs required):
   ```bash
   python3 tools/framedag_pack.py validate
   python3 -m unittest discover -s tests -p 'test_pack_tool.py' -v
   ./scripts/package-notices.sh --check
   ```
4. **Open a Pull Request** targeting `main`.

## Native C++ Plugin Packs

Reference implementations linking `libframedag_sdk.a` from sibling `../framedag`:
- `packs/onnx-inference/native`
- `packs/openvino-inference/native`
- `packs/tensorrt-inference/native`
- `packs/libtorch-training/native`

## Mandatory Rules

- **Never commit model weights**: CI blocks `.safetensors`, `.pt`, `.pth`, `.ckpt`, `.onnx`, and `.gguf`.
- **Document upstream licenses**: Add any new model/dataset attribution and usage restrictions to `NOTICE.md` and `usageRestrictions[]` in `framedag-pack.json`. Non-commercial checkpoints (e.g., CC-BY-NC-4.0) must be gated behind `FRAMEDAG_ACCEPT_NONCOMMERCIAL_MODELS=1`.
- **SPDX / REUSE**: Keep headers clean and Apache-2.0 for pack code and tooling.
- **No runtime `pip install`**: Declare Python deps in `requirements.txt`; FrameDAG never auto-installs packages at deployment time.
