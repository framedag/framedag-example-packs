# FrameDAG Example Packs — Licenses, Provenance and Notices

This repository (`framedag-example-packs`) contains **optional external example
packs** integrating native operator-plugin source, third-party models and public datasets. Pack source code is
Apache-2.0; third-party models, checkpoints and datasets remain under their own
upstream licenses. Nothing in this repository grants rights beyond those
upstream licenses. Each model, checkpoint, reference implementation and
dataset remains under its own upstream license; this file is the source of
truth for provenance and redistribution constraints, while
`THIRD_PARTY_NOTICES.md` indexes component-level license obligations.

## SAM / SlimSAM

- FrameDAG operator: `packs/sam/src/sam_segment_py.py`
  (FrameDAG, Apache-2.0; ONNX Runtime execution only).
- Tested model: `Xenova/slimsam-77-uniform` ONNX
  (`https://huggingface.co/Xenova/slimsam-77-uniform`), derived from
  Segment Anything (SAM) / SlimSAM (`czg1225/SlimSAM`).
- License: SAM (Meta) and SlimSAM (`czg1225/SlimSAM`) are published under
  **Apache-2.0**; the `Xenova/slimsam-77-uniform` model card declares
  Apache-2.0. Exact downloaded ONNX artifacts are pinned by SHA256 in
  `packs/sam/assets/models.json`
  (`vision_encoder.onnx`: `9f843327...fd366d0`;
  `prompt_encoder_mask_decoder.onnx`: `f4514391...4943b5bb`). Re-verify the
  model card and license if updating the model revision; do not infer that
  model weights are covered by this repository's Apache-2.0 code license.
- Model files are **not** included in this repository; users download them
  (`docs/FOUNDATION_MODELS.md`).

## VGGT-1B

- FrameDAG operator: `packs/vggt/src/vggt_reconstruct_py.py`
  (FrameDAG, Apache-2.0).
- Checkpoint: `facebook/VGGT-1B` (`model.safetensors`), downloaded from Hugging
  Face or ModelScope.
- Checkpoint license: **CC-BY-NC-4.0 (non-commercial)**. Commercial use
  requires a commercial-use checkpoint/terms from the upstream authors; do not
  bundle this checkpoint with commercial products or services. The tested
  checkpoint SHA256 is pinned in `packs/vggt/assets/models.json`
  (`f164acf6...be60467e`).
- Reference Python package: `https://github.com/facebookresearch/vggt`,
  pinned to commit `a288dd0f14786c93483e45524328726ab7b1b4ce`. Its
  `LICENSE.txt` is the **VGGT License v1 (Last Updated 2025-07-29)**: it grants
  use, reproduction, distribution and modification rights (commercial use is
  not prohibited) subject to the Meta Acceptable Use Policy, which prohibits
  uses such as military/warfare, ITAR-related activities and other listed
  uses; redistributing the reference materials requires passing along a copy
  of that license. Re-verify `LICENSE.txt` if the pinned commit changes. The
  reference package is cloned at runtime by the user and is **not** vendored
  here.
- Model weights are **not** included in this repository.
- Warning: ensure deployments that use VGGT respect CC-BY-NC-4.0 for the
  checkpoint and the VGGT License v1 Acceptable Use Policy for the reference
  package.

## 4DGS demo data and outputs

`packs/fourdgs/demo/` contains small demo clips and
derived outputs:

- **MV4DBench** `rabbit_rigged` (4 synchronized views, 11 frames):
  - Source: `SnoopyFan/MV4DBench` (`https://github.com/SnoopyFan/MV4DBench`)
  - License: **CC-BY-4.0**. Attribution required: MV4DBench / SnoopyFan.
  - Demo files: `packs/fourdgs/demo/inputs/multi_view_rabbit_az{000,090,180,270}.mp4`,
    `packs/fourdgs/demo/inputs/multi_view_rabbit_meta.json`.
- **D-NeRF** `bouncingballs` (16-frame monocular clip):
  - Source dataset: ModelScope `Damo_XR_Lab/D_NeRF_Dataset`
    (`https://www.modelscope.cn/datasets/Damo_XR_Lab/D_NeRF_Dataset`,
    license metadata checked 2026-12-25), which declares **Apache License 2.0**
    in its dataset metadata.
  - Original work: *D-NeRF: Neural Radiance Fields for Dynamic Scenes*
    (Pumarola et al., CVPR 2021). Retain attribution to D-NeRF and the
    ModelScope dataset page; include the Apache-2.0 license text when
    redistributing this clip.
  - Demo files: `packs/fourdgs/demo/inputs/single_view_bouncingballs.mp4`,
    `packs/fourdgs/demo/inputs/single_view_bouncingballs_cameras.json`.
- **Derived outputs** (`packs/fourdgs/demo/outputs/*`, including contact sheets containing GT
  frames, preview MP4s, PLY/GLB/4DGS JSON): generated from the datasets above
  and remain subject to the corresponding dataset licenses and attribution
  requirements. Checksums for committed inputs and outputs are recorded in
  `packs/fourdgs/demo/inputs/SHA256SUMS` and
  `packs/fourdgs/demo/outputs/SHA256SUMS` and verified by
  `scripts/package-notices.sh --check`.
- Demo scripts/operators (`packs/fourdgs/scripts/prepare_fourdgs_demo.py`, `packs/fourdgs/scripts/run_fourdgs_demo.py`,
  `packs/fourdgs/src/fourdgs_reconstruct_py.py`): FrameDAG, Apache-2.0.
- If redistributing this repository, include a CC-BY-4.0 attribution notice
  for MV4DBench and the D-NeRF/ModelScope attribution above.

## Native plugins and platform runtimes used by packs

The ONNX inference pack (`example.onnx-inference`) contains from-scratch
native C++ plugin source (`packs/onnx-inference/native`) built against the
FrameDAG C ABI and the ONNX Runtime SDK; the LibTorch pack
(`example.libtorch-training`) contains the native `torch.classifier` plugin and
`framedag_trainer` source (`packs/libtorch-training/native`) built against
LibTorch and the FrameDAG C ABI. Those SDKs are provided by the separately built
environment and are not bundled here: ONNX Runtime is MIT, LibTorch is
BSD-3-Clause, OpenVINO (optional platform plugin tested by the ONNX pack) is
Apache-2.0, and TensorRT/CUDA are NVIDIA proprietary (user-installed). Synthetic
test models generated by `packs/onnx-inference/scripts/gen_test_onnx.py`
contain no third-party weights.

## Python runtime dependencies used by these examples (not vendored)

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

These packages are installed by users and are not shipped in this repository.
Pin/verify exact versions and include license texts for any bundled runtime.
