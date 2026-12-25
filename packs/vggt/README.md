# VGGT Multi-View Reconstruction Example Pack

External FrameDAG example pack (`foundation.vggt`) running VGGT-1B for
multi-frame/multi-view 3D reconstruction. Not part of the FrameDAG core; pack
code is Apache-2.0. VGGT-1B checkpoint weights are **CC-BY-NC-4.0
(non-commercial)** and are not bundled (see `NOTICE.md`).

- Operator: `vggt_reconstruct_py`
- Entry: `src/vggt_reconstruct_py.py`
- Requirements: `requirements.txt`
- Example config: `examples/vggt_multi_view.json`
- Model manifest: `assets/models.json` (VGGT-1B checkpoint SHA256-pinned,
  `nonCommercial: true`; VGGT reference source pinned to commit
  `a288dd0f14786c93483e45524328726ab7b1b4ce` with VGGT License v1 terms)
- Notices / usage restrictions: `notices = NOTICE.md`, `usageRestrictions` in
  `framedag-pack.json` (printed on `register`; commercial use of the checkpoint
  is not permitted)

## Configuration (`python.custom_op`)

```json
{
  "operator": "vggt_reconstruct_py",
  "operator_dir": "packs/vggt/src",
  "max_inputs": 2,
  "timeout_ms": 240000,
  "params": {
    "model_path": "/opt/framedag-models/vggt-1b/model.safetensors",
    "code_dir": "/opt/framedag-models/vggt-src",
    "device": "cuda",
    "dtype": "bf16",
    "num_frames": 2,
    "preprocess_mode": "pad",
    "max_points": 4000,
    "output_dir": "/tmp/framedag_vggt_output"
  }
}
```

- While fewer than `params.num_frames` views arrive, the operator returns
  `annotations.reconstruction_pending`.
- On completion it returns `annotations.reconstruction` with camera
  extrinsics/intrinsics, depth stats, PLY/GLB point cloud, camera-pose JSON and
  per-view metadata (`views`, `stream_ids`, `input_names`).
- Multi-stream deployments: set `max_inputs` to the number of synchronized
  streams and bind `inputs: [{name, streamId}, ...]`; a barrier-synchronized
  multi-input call delivers `frame.inputs`.
- Output artifacts are emitted as an `inference.reconstruction` Event v1 event.

See [docs/FOUNDATION_MODELS.md](../../docs/FOUNDATION_MODELS.md) for model
download commands, tested model details and license warnings, and
[NOTICE.md](../../NOTICE.md) for licensing.
