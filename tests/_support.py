#!/usr/bin/env python3
# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for optional example-pack integration tests."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]


def env_flag(key: str) -> bool:
    value = os.environ.get(key, "")
    return value.lower() in {"1", "true", "yes", "on"}


def find_platform_root() -> Path:
    candidates = []
    if os.environ.get("FRAMEDAG_PLATFORM_DIR"):
        candidates.append(Path(os.environ["FRAMEDAG_PLATFORM_DIR"]))
    candidates.extend(
        [
            ROOT.parent / "framedag-platform",
            ROOT / ".." / "framedag-platform",
        ]
    )
    for cand in candidates:
        cand = cand.resolve()
        if (cand / "sdk" / "python" / "framedag_sdk" / "sdk.py").is_file() and (
            cand / "python_sandbox" / "framedag_sandbox" / "host.py"
        ).is_file():
            return cand
    raise RuntimeError(
        "framedag-platform checkout not found; set FRAMEDAG_PLATFORM_DIR"
    )


def add_platform_sdk() -> Path:
    platform_root = find_platform_root()
    for rel in (Path("sdk") / "python", Path("python_sandbox")):
        path = str(platform_root / rel)
        if path not in sys.path:
            sys.path.insert(0, path)
    return platform_root


def load_operator_module(entry: Path, module_name: str) -> ModuleType:
    add_platform_sdk()
    entry = entry.resolve()
    entry_dir = str(entry.parent)
    if entry_dir not in sys.path:
        sys.path.insert(0, entry_dir)
    spec = importlib.util.spec_from_file_location(module_name, entry)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load operator module: {entry}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
