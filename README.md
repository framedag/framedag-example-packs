# FrameDAG Example Packs

Optional external operator packs for [FrameDAG](https://github.com/framedag/framedag-platform).
These packs validate FrameDAG's generic Python extension capability
(`python.custom_op`, `params`, multi-input, Event v1, artifacts). They are
**not built into the FrameDAG platform core** and are not required to build or
run FrameDAG.

## Packs

| Pack | ID | Operator(s) | Requirements | Docs |
| --- | --- | --- | --- | --- |
| SAM prompt segmentation | `foundation.sam` | `sam_segment_py` | `packs/sam/requirements.txt` | `packs/sam/README.md` |
| VGGT multi-view reconstruction | `foundation.vggt` | `vggt_reconstruct_py` | `packs/vggt/requirements.txt` | `packs/vggt/README.md` |
| 4D Gaussian Splatting | `foundation.fourdgs` | `fourdgs_reconstruct_py` | `packs/fourdgs/requirements.txt` | `packs/fourdgs/README.md` |
| ONNX Runtime inference e2e tests | `example.onnx-inference` | `ort.yolo_detect`, `ort.classifier` (builtin) | platform runtime | `packs/onnx-inference/README.md` |
| LibTorch training/inference e2e tests | `example.libtorch-training` | `torch.classifier` (builtin) | platform LibTorch build | `packs/libtorch-training/README.md` |

Detailed guides:

- [docs/FOUNDATION_MODELS.md](docs/FOUNDATION_MODELS.md) — SAM / VGGT
- [docs/4D_GAUSSIAN_SPLATTING.md](docs/4D_GAUSSIAN_SPLATTING.md) — 4DGS single/multi-view demo

## Pack format: `framedag.pack.v1`

Each pack is a directory under `packs/<name>/` with a `framedag-pack.json`
manifest (schema: [schemas/framedag-pack.v1.schema.json](schemas/framedag-pack.v1.schema.json)):

```json
{
  "schema": "framedag.pack.v1",
  "id": "foundation.fourdgs",
  "name": "4D Gaussian Splatting Example",
  "version": "0.1.0",
  "license": "Apache-2.0",
  "notices": "NOTICE.md",
  "usageRestrictions": [
    "Demo inputs and derived outputs remain subject to upstream dataset licenses (MV4DBench CC-BY-4.0; D-NeRF/ModelScope Apache-2.0)."
  ],
  "requires": {
    "framedag": ">=0.1.0",
    "sdk": "framedag-sandbox>=0.1.0",
    "python": ">=3.10"
  },
  "operators": [
    {
      "id": "fourdgs_reconstruct_py",
      "entry": "src/fourdgs_reconstruct_py.py",
      "description": "...",
      "defaults": {"timeout_ms": 300000, "max_inputs": 4},
      "capabilities": ["multi_input", "stateful", "offline_video", "event_v1", "artifacts"]
    }
  ],
  "python": {"requirements": "requirements.txt"},
  "assets": {"checksums": "demo/inputs/SHA256SUMS"},
  "docs": [{"name": "4DGS example guide", "path": "README.md"}],
  "examples": [{"name": "single_view", "path": "demo/configs/single_view_dnerf_bouncingballs.json"}]
}
```

Manifest fields:

- `schema` — fixed `"framedag.pack.v1"`.
- `id` / `version` — unique pack id and semver; operator ids are globally unique.
- `license` — SPDX expression for pack code (e.g. `Apache-2.0`); model/dataset
  licenses are recorded separately in `assets.models`/`NOTICE.md`.
- `notices` — optional repo-root-relative path to third-party provenance and
  restriction document (e.g. `NOTICE.md`), verified by `validate` and printed
  on `register`.
- `usageRestrictions[]` — optional list of human-readable restrictions for
  referenced models/datasets (e.g. VGGT-1B non-commercial checkpoint, demo data
  attribution), printed on `register`.
- `operators[]` — `id` (matches `@operator(...)` for Python operators),
  `description`; external Python operators set `entry` (single-file Python entry
  within the pack, ≤512 KiB for the Phase-1 custom-operator registry), while
  builtin platform operators set `"builtin": true` (and optional `"optional": true`).
  Optional fields: `defaults` (`timeout_ms`, `max_inputs`, `state_key`),
  `capabilities`, `paramsSchema`.
- `tests[]` — test entrypoints: `name`, `kind` (`e2e` default, or `manual`),
  `path` (pack-relative `.py` for e2e; other files allowed for manual tests),
  optional `description` / `requires`. `framedag_pack.py e2e` runs `kind=e2e`
  tests with `FRAMEDAG_PLATFORM_DIR`, `FRAMEDAG_BUILD_DIR`, `FRAMEDAG_PACK_DIR`
  and `FRAMEDAG_EXAMPLE_PACKS_ROOT` set.
- `python.requirements` — declarative dependency list; FrameDAG never runs
  `pip install` during deployment.
- `assets.models` — optional `models.json` describing URIs/licenses and pinned
  `sha256`/`revision`/`nonCommercial` metadata of model weights; weights are
  not committed or bundled.
- `assets.checksums` — optional `SHA256SUMS` file verified by `validate`.
- `docs` / `examples` — pack-relative documentation and config examples.

## Tooling

`tools/framedag_pack.py` uses only the Python standard library:

```bash
# list packs and operator entries
python3 tools/framedag_pack.py list [--json]

# validate manifests, referenced files, model-weight policy and demo checksums
python3 tools/framedag_pack.py validate

# verify only committed 4DGS demo inputs
python3 packs/fourdgs/scripts/prepare_fourdgs_demo.py --verify-only

# register all operator entries with a running FrameDAG control plane
python3 tools/framedag_pack.py register \
  --url http://127.0.0.1:4000 --token "$FRAMEDAG_TOKEN"
# or a scoped API key: --api-key "$FRAMEDAG_API_KEY"
# dry-run / inspect what would be uploaded:
python3 tools/framedag_pack.py register --dry-run

# run complete pack e2e tests (e.g. ONNX Runtime / LibTorch examples)
python3 tools/framedag_pack.py e2e --platform-root ../framedag-platform --build-dir ../framedag-platform/build
```

Registration uploads each external Python operator's single entry source to
`POST /v1/custom-operators` (builtin operator entries are skipped); FrameDAG's
control plane then bundles the source into `python.custom_op` DAGs. For local development you can skip registration
and point `python.custom_op` at `operator_dir = packs/<pack>/src` with
`params` from the pack's example/config JSON.

Phase 2 (not needed for the current single-file packs) can introduce a
multi-file pack registry/API (`/v1/packs` and directory-preserving
materialization on workers) once packs require helper modules or data files.

## Dependencies

Install dependencies into the FrameDAG Python runtime separately, e.g.:

```bash
uv pip install --python /opt/framedag-python/bin/python -r packs/sam/requirements.txt
uv pip install --python /opt/framedag-python/bin/python -r packs/vggt/requirements.txt
uv pip install --python /opt/framedag-python/bin/python -r packs/fourdgs/requirements.txt
```

Model downloads are documented in the pack guides; weights/datasets are not
included in this repository.

## Tests

```bash
# contract/CLI tests (stdlib only, runs in CI)
python3 -m unittest discover -s tests -p 'test_pack_tool.py' -v

# Pack e2e tests through the pack CLI (require built framedag-platform):
python3 tools/framedag_pack.py e2e example.onnx-inference \
  --platform-root ../framedag-platform --build-dir ../framedag-platform/build
python3 tools/framedag_pack.py e2e example.libtorch-training \
  --platform-root ../framedag-platform --build-dir ../framedag-platform/build

# optional model/GPU integration tests (require FrameDAG + downloaded models)
FRAMEDAG_PLATFORM_DIR=../framedag-platform FRAMEDAG_ENABLE_RESEARCH_MODELS=1 \
FRAMEDAG_ACCEPT_NONCOMMERCIAL_MODELS=1 \
  /opt/framedag-python/bin/python -m unittest discover -s tests -p 'test_*_example.py' -v
```

The ONNX and LibTorch packs carry the extracted platform e2e test cases
(`test_onnx_e2e.py` / `test_libtorch_e2e.py`), deterministic fixtures,
pipeline templates, manual native/Playwright tests and recorded evidence.

VGGT-1B weights are CC-BY-NC-4.0 (non-commercial); enabling VGGT checks requires
`FRAMEDAG_ACCEPT_NONCOMMERCIAL_MODELS=1` in addition to
`FRAMEDAG_ENABLE_RESEARCH_MODELS=1`. Commercial use must not enable these gates
or redistribute non-commercial weights.

## License and compliance

- Pack source and tooling: Apache-2.0 (`LICENSE`, `NOTICE`, `REUSE.toml`).
- Model/dataset provenance and restrictions (source of truth): [NOTICE.md](NOTICE.md).
- Dependencies and redistribution checklist: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- License texts: `LICENSES/Apache-2.0.txt`, `LICENSES/CC-BY-4.0.txt`.
- Model weight files must not be committed; the validator and CI enforce this.
- Validate/collect the license bundle with `./scripts/package-notices.sh --check`
  (or pass an `OUT_DIR` to create `framedag-example-packs-licenses.tar.gz`).
- CI runs `reuse lint`, the notice/checksum check, Syft CycloneDX SBOM
  generation and `scripts/license_policy.py` (denies GPL/AGPL/non-commercial
  licenses and warns on LGPL/MPL).
- Model artifacts are pinned in `packs/*/assets/models.json` (`sha256` or
  `revision`); update the pins when changing model sources.
