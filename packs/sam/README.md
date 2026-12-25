# SAM Prompt Segmentation Example Pack

External FrameDAG example pack (`foundation.sam`) running SlimSAM/SAM ONNX
models with ONNX Runtime. Not part of the FrameDAG core; pack code is
Apache-2.0, models remain under upstream licenses (see `NOTICE.md`).

- Operator: `sam_segment_py`
- Entry: `src/sam_segment_py.py`
- Requirements: `requirements.txt`
- Example config: `examples/sam_box_prompt.json`
- Model manifest: `assets/models.json` (SlimSAM/SAM ONNX sources, Apache-2.0,
  SHA256-pinned; model files are not bundled)
- Notices / usage restrictions: `notices = NOTICE.md`, `usageRestrictions` in
  `framedag-pack.json` (printed on `register`)

## Configuration (`python.custom_op`)

```json
{
  "operator": "sam_segment_py",
  "operator_dir": "packs/sam/src",
  "timeout_ms": 120000,
  "params": {
    "model_dir": "/opt/framedag-models/slimsam",
    "encoder_path": "/opt/framedag-models/slimsam/vision_encoder.onnx",
    "decoder_path": "/opt/framedag-models/slimsam/prompt_encoder_mask_decoder.onnx",
    "device": "cpu",
    "box": [180, 110, 460, 330],
    "label": "widget",
    "mask_output_dir": "/tmp/framedag_sam_masks"
  }
}
```

Prompt modes: `box: [x1,y1,x2,y2]`, `points: [[x,y,label], ...]` (`1` foreground,
`0` background), or `prompts_from_detections: true` to run one box prompt per
existing `annotations.detections[*].bbox`. Output is appended to
`annotations.segmentations` with `bbox`, `area`, `score`, `mask_rle`, optional
`mask_path`; a canonical `inference.segmentation` Event v1 event is emitted.

See [docs/FOUNDATION_MODELS.md](../../docs/FOUNDATION_MODELS.md) for model
download commands, output format and full provenance/license notes, and
[NOTICE.md](../../NOTICE.md) for licensing.
