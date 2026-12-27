## Summary

<!-- Describe the new pack or change. Link the issue (e.g., Closes #1). -->

## Pack & Compliance Checklist

- [ ] No model weights committed (`.safetensors`, `.pt`, `.pth`, `.ckpt`, `.onnx`, `.gguf`)
- [ ] Upstream model/dataset licenses & SHA256/revision pins documented (`assets/models.json` and `NOTICE.md`)
- [ ] Non-commercial weights gated behind `FRAMEDAG_ACCEPT_NONCOMMERCIAL_MODELS=1` (if applicable)
- [ ] `python3 tools/framedag_pack.py validate` passes
- [ ] `python3 -m unittest discover -s tests -p 'test_pack_tool.py' -v` passes
- [ ] `./scripts/package-notices.sh --check` passes
