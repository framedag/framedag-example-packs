# 4D Gaussian Splatting Example Pack

External FrameDAG example pack (`foundation.fourdgs`) providing single-view
and multi-view 4D Gaussian Splatting dynamic reconstruction with preview video
and Gaussian keyframe artifacts. Not part of the FrameDAG core.

- Operator: `fourdgs_reconstruct_py`
- Entry: `src/fourdgs_reconstruct_py.py`
- Requirements: `requirements.txt`
- Demo: [`demo/`](demo/) (configs, committed input clips, outputs, checksums)
- Full guide: [docs/4D_GAUSSIAN_SPLATTING.md](../../docs/4D_GAUSSIAN_SPLATTING.md)
- Licenses/provenance: [NOTICE.md](../../NOTICE.md)
- `notices = NOTICE.md` and dataset/encoder `usageRestrictions` are declared in
  `framedag-pack.json`; demo input/output checksums live in
  `demo/inputs/SHA256SUMS` and `demo/outputs/SHA256SUMS`

## Quick start

```bash
# Verify committed demo inputs (stdlib only)
python3 packs/fourdgs/scripts/prepare_fourdgs_demo.py --verify-only

# Optional: regenerate inputs/configs (add --download to fetch datasets)
/opt/framedag-python/bin/python packs/fourdgs/scripts/prepare_fourdgs_demo.py --download

# Run the demo through the external operator source
/opt/framedag-python/bin/python packs/fourdgs/scripts/run_fourdgs_demo.py
```

## Registration / node config

Register operator source with FrameDAG `tools/framedag_pack.py register` (or
the Studio Custom Python Operator editor), then use `python.custom_op` with
`operator = fourdgs_reconstruct_py` and algorithm configuration under
`params`. Demo configs are in `demo/configs/`:

- `single_view_dnerf_bouncingballs.json` — monocular D-NeRF `bouncingballs`
- `multi_view_mv4d_rabbit.json` — 4-view synchronized MV4DBench `rabbit_rigged`

Outputs include PLY/GLB point clouds, `framedag.4dgs.v1` dynamic Gaussian JSON,
camera poses JSON, preview MP4 (`preview_video` artifact), contact sheet and an
`inference.reconstruction` Event v1 event. For local development without
registration set `operator_dir = packs/fourdgs/src` (or another absolute path).
