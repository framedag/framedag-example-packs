#!/usr/bin/env bash
# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0
#
# Validate and collect the license/notice bundle for framedag-example-packs.
# Usage:
#   scripts/package-notices.sh --check    # verify required files/checksums
#   scripts/package-notices.sh [OUT_DIR]   # copy into OUT_DIR (default dist/licenses)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:---package}"

REQUIRED=(
  LICENSE
  NOTICE
  NOTICE.md
  THIRD_PARTY_NOTICES.md
  LICENSES/Apache-2.0.txt
  LICENSES/CC-BY-4.0.txt
  packs/fourdgs/demo/inputs/SHA256SUMS
  packs/fourdgs/demo/outputs/SHA256SUMS
)

for f in "${REQUIRED[@]}"; do
  if [[ ! -s "${ROOT_DIR}/${f}" ]]; then
    echo "[package-notices] missing required file: ${f}" >&2
    exit 1
  fi
done

# Model weights/checkpoints must never be committed or packaged.
if git -C "${ROOT_DIR}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  BAD=$(git -C "${ROOT_DIR}" ls-files | grep -Ei '\.(safetensors|pt|pth|ckpt|onnx|gguf)$' || true)
  if [[ -n "${BAD}" ]]; then
    echo "[package-notices] model weight files must not be committed:" >&2
    echo "${BAD}" >&2
    exit 1
  fi
fi

# Verify committed demo inputs and derived outputs against their checksum manifests.
for dir in packs/fourdgs/demo/inputs packs/fourdgs/demo/outputs; do
  (cd "${ROOT_DIR}/${dir}" && sha256sum -c SHA256SUMS >/dev/null)
  echo "[package-notices] checksums OK: ${dir}/SHA256SUMS"
done

if [[ "${MODE}" == "--check" ]]; then
  echo "[package-notices] OK (${#REQUIRED[@]} required files verified)"
  exit 0
fi

OUT_DIR="${MODE}"
mkdir -p "${OUT_DIR}"
for f in "${REQUIRED[@]}"; do
  mkdir -p "${OUT_DIR}/$(dirname "${f}")"
  cp -f "${ROOT_DIR}/${f}" "${OUT_DIR}/${f}"
done
(
  cd "${ROOT_DIR}"
  tar -czf "${OUT_DIR}/framedag-example-packs-licenses.tar.gz" \
    LICENSE NOTICE NOTICE.md THIRD_PARTY_NOTICES.md LICENSES \
    packs/*/framedag-pack.json packs/*/README.md \
    packs/fourdgs/demo/README.md \
    packs/fourdgs/demo/inputs/SHA256SUMS \
    packs/fourdgs/demo/outputs/SHA256SUMS
)
echo "[package-notices] license bundle written to ${OUT_DIR}"
