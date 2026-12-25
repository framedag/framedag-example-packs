#!/usr/bin/env bash
# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

PACK_DIR="${FRAMEDAG_PACK_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PLATFORM_DIR="${FRAMEDAG_PLATFORM_DIR:-$(cd "$PACK_DIR/../.." && pwd)/../framedag-platform}"
PLATFORM_BUILD_DIR="${FRAMEDAG_BUILD_DIR:-$PLATFORM_DIR/build}"
PACK_BUILD_DIR="${FRAMEDAG_PACK_BUILD_DIR:-$PACK_DIR/build}"

ORT_DIR="${FRAMEDAG_ORT_DIR:-}"
if [[ -z "$ORT_DIR" && -f "$PLATFORM_BUILD_DIR/CMakeCache.txt" ]]; then
  ORT_DIR="$(sed -n 's/^FRAMEDAG_ORT_DIR:PATH=//p' "$PLATFORM_BUILD_DIR/CMakeCache.txt" | head -n1)"
fi
if [[ -z "$ORT_DIR" && -f "$PACK_BUILD_DIR/deps/onnxruntime/include/onnxruntime_cxx_api.h" ]]; then
  ORT_DIR="$PACK_BUILD_DIR/deps/onnxruntime"
fi
if [[ -z "$ORT_DIR" ]]; then
  ORT_DIR="$PLATFORM_DIR/third_party/onnxruntime"
fi
if [[ ! -f "$ORT_DIR/include/onnxruntime_cxx_api.h" ]]; then
  echo "ONNX Runtime SDK not found under $ORT_DIR (set FRAMEDAG_ORT_DIR)" >&2
  exit 2
fi

cmake -S "$PACK_DIR/native" -B "$PACK_BUILD_DIR/onnx" -G Ninja \
  -DCMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}" \
  -DFRAMEDAG_PLATFORM_ROOT="$PLATFORM_DIR" \
  -DFRAMEDAG_PLATFORM_BUILD_DIR="$PLATFORM_BUILD_DIR" \
  -DFRAMEDAG_ORT_DIR="$ORT_DIR"
cmake --build "$PACK_BUILD_DIR/onnx" -j"$(nproc)"
