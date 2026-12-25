#!/usr/bin/env bash
# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

PACK_DIR="${FRAMEDAG_PACK_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PLATFORM_DIR="${FRAMEDAG_PLATFORM_DIR:-$(cd "$PACK_DIR/../.." && pwd)/../framedag-platform}"
PLATFORM_BUILD_DIR="${FRAMEDAG_BUILD_DIR:-$PLATFORM_DIR/build}"
PACK_BUILD_DIR="${FRAMEDAG_PACK_BUILD_DIR:-$PACK_DIR/build}"

OV_DIR="${FRAMEDAG_OPENVINO_DIR:-}"
if [[ -z "$OV_DIR" && -f "$PLATFORM_BUILD_DIR/CMakeCache.txt" ]]; then
  OV_DIR="$(sed -n 's/^FRAMEDAG_OPENVINO_DIR:PATH=//p' "$PLATFORM_BUILD_DIR/CMakeCache.txt" | head -n1)"
fi
if [[ -z "$OV_DIR" && -d "/opt/openvino" ]]; then
  OV_DIR="/opt/openvino"
fi
if [[ -z "$OV_DIR" || ( ! -f "$OV_DIR/include/openvino/openvino.hpp" && ! -f "$OV_DIR/runtime/include/openvino/openvino.hpp" ) ]]; then
  echo "OpenVINO SDK not found; skipping example.openvino-inference native plugin build" >&2
  exit 0
fi

cmake -S "$PACK_DIR/native" -B "$PACK_BUILD_DIR/openvino" -G Ninja \
  -DCMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}" \
  -DFRAMEDAG_PLATFORM_ROOT="$PLATFORM_DIR" \
  -DFRAMEDAG_PLATFORM_BUILD_DIR="$PLATFORM_BUILD_DIR" \
  -DFRAMEDAG_OPENVINO_DIR="$OV_DIR"
cmake --build "$PACK_BUILD_DIR/openvino" -j"$(nproc)"
