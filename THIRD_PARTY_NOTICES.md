# FrameDAG Example Packs Third-Party Notices

This document summarizes third-party software, models, datasets and assets
referenced by `framedag-example-packs`. It supplements (and does not replace)
each upstream project's license text. Pack Python source is Apache-2.0; the
third-party artifacts below are not relicensed by Apache-2.0 and are not
bundled unless explicitly committed as small demo clips. `NOTICE.md` is the
source of truth for provenance, pinned revisions/checksums and usage
restrictions; this file indexes component-level obligations.

## Models / checkpoints (not bundled)

| Pack | Artifact | License / obligation |
| --- | --- | --- |
| `foundation.sam` | `Xenova/slimsam-77-uniform` ONNX (SAM/SlimSAM) | Apache-2.0; exact artifact SHA256s pinned in `packs/sam/assets/models.json` |
| `foundation.vggt` | `facebook/VGGT-1B` (`model.safetensors`) | **CC-BY-NC-4.0 (non-commercial)**; SHA256 pinned in `packs/vggt/assets/models.json`; see `NOTICE.md` |
| `foundation.vggt` | `facebookresearch/vggt` reference package | VGGT License v1 (2025-07-29) with Acceptable Use Policy restrictions; pinned commit `a288dd0f14786c93483e45524328726ab7b1b4ce`; not vendored |

Model weights/checkpoints must never be committed to this repository
(`.gitignore` blocks common weight suffixes and `tools/framedag_pack.py
validate` rejects them). Each pack manifest declares `notices` and
`usageRestrictions`, which are validated and printed on `register`.

## Native SDKs used at build/run time (not bundled)

| Pack | Component | License / notes |
| --- | --- | --- |
| `example.onnx-inference` | ONNX Runtime C++ SDK | MIT; linked into the pack-built `libframedag_plugin_ort.so` |
| `example.openvino-inference` | OpenVINO runtime SDK | Apache-2.0; linked into the pack-built `libframedag_plugin_openvino.so` |
| `example.tensorrt-inference` | TensorRT + NVIDIA CUDA runtime | TensorRT/CUDA are NVIDIA proprietary and user-installed |
| `example.libtorch-training` | LibTorch (PyTorch C++ distribution) and CUDA runtime | BSD-3-Clause; CUDA/NVIDIA runtime components are proprietary and user-installed |

The plugin source in each pack is Apache-2.0; SDK libraries are not committed
to this repository.

## Demo datasets / derived outputs

| Data | License | Attribution |
| --- | --- | --- |
| MV4DBench `rabbit_rigged` (4 synchronized views, 11 frames) | CC-BY-4.0 | MV4DBench / SnoopyFan (`SnoopyFan/MV4DBench`) |
| D-NeRF `bouncingballs` clip (16 frames, ModelScope `Damo_XR_Lab/D_NeRF_Dataset`) | Apache-2.0 per dataset metadata | D-NeRF authors (Pumarola et al.) and ModelScope dataset page |

Derived outputs under `packs/fourdgs/demo/outputs/` (contact sheets containing
GT frames, preview MP4s, PLY/GLB/4DGS JSON) remain subject to the corresponding
dataset licenses and attribution requirements. See `NOTICE.md` for details;
checksums are recorded in `packs/fourdgs/demo/inputs/SHA256SUMS` and
`packs/fourdgs/demo/outputs/SHA256SUMS`.

## Python runtime dependencies (not vendored)

| Package | License | Notes |
| --- | --- | --- |
| numpy | BSD-3-Clause | |
| Pillow | HPND | |
| onnxruntime | MIT | |
| torch / torchvision | BSD-3-Clause | |
| safetensors | Apache-2.0 | |
| einops | MIT | |
| huggingface_hub | Apache-2.0 | |
| gsplat | Apache-2.0 | CUDA rasterizer |
| opencv-python-headless | Apache-2.0 | |
| imageio | BSD-2-Clause | |
| imageio-ffmpeg | BSD-2-Clause | Its bundled FFmpeg binary may be GPL; review before redistribution |
| plyfile | MIT | |

Dependencies are installed by users into their FrameDAG Python environment and
are not shipped in this repository. Pin and verify exact versions and include
license texts for any bundled runtime.

## Redistribution checklist

Include in any distribution of this repository or its packs:

- `LICENSE`, `NOTICE`, `NOTICE.md`, `THIRD_PARTY_NOTICES.md`, `LICENSES/`
- Run `./scripts/package-notices.sh --check` before release (verifies required
  files, demo input/output checksums and absence of committed model weights)
- CC-BY-4.0 attribution for MV4DBench / SnoopyFan and D-NeRF / ModelScope
  when demo data/outputs are included
- No model checkpoints unless the upstream license permits redistribution;
  VGGT-1B (CC-BY-NC-4.0) must not be bundled for commercial distribution
- Include a copy of the VGGT License v1 text if the pinned VGGT reference
  source is redistributed
