# FrameDAG 4DGS Demo Assets (External Example)

These assets belong to the external 4DGS example in `framedag-example-packs` (`packs/fourdgs/`).
They are not bundled into the platform sandbox host, C++ node schema or core
dependencies. The demo configs target `python.custom_op`; the operator source
lives in `packs/fourdgs/src/fourdgs_reconstruct_py.py`.

- `inputs/single_view_bouncingballs.mp4` + `..._cameras.json`: 16-frame monocular clip generated from the
  D-NeRF `bouncingballs` benchmark (ModelScope `Damo_XR_Lab/D_NeRF_Dataset`, dataset metadata declares Apache-2.0;
  original work by the D-NeRF authors).
- `inputs/multi_view_rabbit_az{000,090,180,270}.mp4` + `..._meta.json`: 4 synchronized views copied from
  MV4DBench `rabbit_rigged` (`SnoopyFan/MV4DBench`, CC-BY-4.0; attribution: MV4DBench / SnoopyFan).
- Dataset attribution, licenses and derived-output constraints: see [`../../../NOTICE.md`](../../NOTICE.md);
  license texts are in the repository-level `LICENSES/` directory (`CC-BY-4.0.txt`, `Apache-2.0.txt`).
- `inputs/SHA256SUMS`: checksums of the committed demo inputs (verify with `--verify-only`).
- `outputs/SHA256SUMS`: checksums of the committed demo outputs (verified by `scripts/package-notices.sh --check`).
- `configs/`: `python.custom_op` configs (`operator = fourdgs_reconstruct_py`, algorithm settings under `params`).
- `outputs/`: committed demo outputs (PLY/GLB, `framedag.4dgs.v1` JSON, cameras, preview MP4, contact sheet,
  event JSON) produced by the demo runner script. Derived outputs remain subject to the corresponding
  dataset licenses (see `../../../NOTICE.md`).

Regenerate inputs/configs (from this repository root). Use `--download` to fetch the
datasets automatically when not present under `/opt/framedag-models/datasets/`
(D-NeRF via ModelScope; MV4DBench via `huggingface_hub`):

```bash
/opt/framedag-python/bin/python packs/fourdgs/scripts/prepare_fourdgs_demo.py --download
# Verify committed inputs (does not require cv2/CUDA):
python3 packs/fourdgs/scripts/prepare_fourdgs_demo.py --verify-only
```

Regenerate outputs / run the demo:

```bash
/opt/framedag-python/bin/python packs/fourdgs/scripts/run_fourdgs_demo.py
```

For platform integration, import the operator source through the Studio Custom Python Operator
editor or `POST /v1/custom-operators` (the control plane bundles it into `python.custom_op` DAGs);
for local runs set `operator_dir = packs/fourdgs/src`.
