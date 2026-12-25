#!/usr/bin/env bash
# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0
# Download the ONNX Runtime C++ SDK into the pack build directory.
set -euo pipefail

PACK_DIR="${FRAMEDAG_PACK_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PACK_BUILD_DIR="${FRAMEDAG_PACK_BUILD_DIR:-$PACK_DIR/build}"
ORT_VERSION="${ORT_VERSION:-1.32.0}"
ORT_DIR="${FRAMEDAG_ORT_DIR:-$PACK_BUILD_DIR/deps/onnxruntime}"
ORT_TGZ="$PACK_BUILD_DIR/deps/onnxruntime-linux-x64-${ORT_VERSION}.tgz"

if [[ -f "$ORT_DIR/lib/libonnxruntime.so" ]]; then
  echo "ONNX Runtime already available at $ORT_DIR"
  exit 0
fi
mkdir -p "$PACK_BUILD_DIR/deps"
if command -v gh >/dev/null 2>&1; then
  gh release download "v${ORT_VERSION}" --repo microsoft/onnxruntime \
    --pattern "onnxruntime-linux-x64-${ORT_VERSION}.tgz" \
    --dir "$PACK_BUILD_DIR/deps" --clobber
else
  curl -fSL -o "$ORT_TGZ" \
    "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz"
fi
rm -rf "$ORT_DIR"
mkdir -p "$ORT_DIR"
tar -xzf "$ORT_TGZ" -C "$ORT_DIR" --strip-components=1
rm -f "$ORT_TGZ"
echo "ONNX Runtime SDK ready at $ORT_DIR (export FRAMEDAG_ORT_DIR=$ORT_DIR)"
