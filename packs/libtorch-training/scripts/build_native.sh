#!/usr/bin/env bash
# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

PACK_DIR="${FRAMEDAG_PACK_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PLATFORM_DIR="${FRAMEDAG_PLATFORM_DIR:-$(cd "$PACK_DIR/../.." && pwd)/../framedag-platform}"
PLATFORM_BUILD_DIR="${FRAMEDAG_BUILD_DIR:-$PLATFORM_DIR/build}"
PACK_BUILD_DIR="${FRAMEDAG_PACK_BUILD_DIR:-$PACK_DIR/build}"

LIBTORCH_DIR="${FRAMEDAG_LIBTORCH_DIR:-}"
if [[ -z "$LIBTORCH_DIR" && -f "$PLATFORM_BUILD_DIR/CMakeCache.txt" ]]; then
  LIBTORCH_DIR="$(sed -n 's/^FRAMEDAG_LIBTORCH_DIR:PATH=//p' "$PLATFORM_BUILD_DIR/CMakeCache.txt" | head -n1)"
fi
if [[ -z "$LIBTORCH_DIR" && -d "$HOME/Source/libtorch" ]]; then
  LIBTORCH_DIR="$HOME/Source/libtorch"
fi
if [[ -z "$LIBTORCH_DIR" || ! -d "$LIBTORCH_DIR/share/cmake/Torch" ]]; then
  echo "LibTorch SDK not found (set FRAMEDAG_LIBTORCH_DIR)" >&2
  exit 2
fi

cmake -S "$PACK_DIR/native" -B "$PACK_BUILD_DIR/torch" -G Ninja \
  -DCMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}" \
  -DFRAMEDAG_PLATFORM_ROOT="$PLATFORM_DIR" \
  -DFRAMEDAG_PLATFORM_BUILD_DIR="$PLATFORM_BUILD_DIR" \
  -DFRAMEDAG_LIBTORCH_DIR="$LIBTORCH_DIR"
cmake --build "$PACK_BUILD_DIR/torch" -j"$(nproc)"
