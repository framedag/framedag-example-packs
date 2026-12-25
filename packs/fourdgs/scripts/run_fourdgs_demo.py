#!/usr/bin/env python3
# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0

"""Run the external 4DGS example configs end-to-end and copy demo outputs.

Usage (from this repository root):
    FRAMEDAG_PLATFORM_DIR=../framedag-platform \
      /opt/framedag-python/bin/python packs/fourdgs/scripts/run_fourdgs_demo.py

The demo configs target the generic ``python.custom_op`` node and live under
``packs/fourdgs/demo/configs``.  This script loads the operator source from
``packs/fourdgs/src`` and the FrameDAG SDK from a sibling or
``FRAMEDAG_PLATFORM_DIR`` checkout of ``framedag-platform``; it runs both the
single-view and multi-view demos without requiring model code in the platform.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)
OPERATOR_DIR = os.path.join(ROOT, "packs", "fourdgs", "src")


def _find_platform_root() -> str:
    candidates = [
        os.environ.get("FRAMEDAG_PLATFORM_DIR"),
        os.path.join(os.path.dirname(ROOT), "framedag-platform"),
        os.path.join(ROOT, "..", "framedag-platform"),
    ]
    for cand in candidates:
        if not cand:
            continue
        cand = os.path.abspath(cand)
        if os.path.isfile(os.path.join(cand, "sdk", "python", "framedag_sdk", "sdk.py")) and os.path.isfile(
            os.path.join(cand, "python_sandbox", "framedag_sandbox", "host.py")
        ):
            return cand
    raise SystemExit(
        "FrameDAG platform not found; set FRAMEDAG_PLATFORM_DIR to a framedag-platform checkout"
    )


PLATFORM_ROOT = _find_platform_root()
PYTHON_SDK = os.path.join(PLATFORM_ROOT, "sdk", "python")
SANDBOX = os.path.join(PLATFORM_ROOT, "python_sandbox")
for path in (PYTHON_SDK, SANDBOX, OPERATOR_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from framedag_sdk import FrameView  # noqa: E402
from fourdgs_reconstruct_py import fourdgs_reconstruct_py  # noqa: E402


def _resolve_params(raw: dict) -> dict:
    params = dict(raw.get("params") or {})
    def resolve(p: str) -> str:
        if os.path.isabs(p):
            return p
        root_candidate = os.path.join(ROOT, p)
        if os.path.exists(root_candidate) or p.startswith("packs/") or p.startswith("docs/"):
            return os.path.abspath(root_candidate)
        return os.path.abspath(os.path.join(os.getcwd(), p))

    for key in ("video_path", "cameras_path", "output_dir", "init_ply"):
        if isinstance(params.get(key), str) and not os.path.isabs(params[key]):
            params[key] = resolve(params[key])
    if isinstance(params.get("video_paths"), list):
        params["video_paths"] = [
            resolve(p) if isinstance(p, str) else p for p in params["video_paths"]
        ]
    return params


def run_config(config_path: str, copy_to: str) -> None:
    cfg = _resolve_params(json.load(open(config_path, "r", encoding="utf-8")))
    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    fv = FrameView(frame_id=0, array=np.zeros((8, 8, 3), dtype=np.uint8), annotations={})
    t0 = time.time()
    ann = fourdgs_reconstruct_py(fv, cfg)
    rec = ann.get("reconstruction", {})
    print(
        f"[{os.path.basename(config_path)}] mode={rec.get('mode')} "
        f"gaussians={rec.get('num_gaussians')} loss={rec.get('loss')} "
        f"elapsed_ms={rec.get('elapsed_ms')} wall={time.time() - t0:.2f}s"
    )
    prefix = cfg.get("output_prefix")
    os.makedirs(copy_to, exist_ok=True)
    for name in sorted(os.listdir(out_dir)):
        if prefix and name.startswith(prefix):
            shutil.copy2(os.path.join(out_dir, name), os.path.join(copy_to, name))
    # Also save the canonical event JSON for inspection.
    if ann.get("events"):
        ev_path = os.path.join(copy_to, f"{prefix}_event.json")
        json.dump(ann["events"][-1], open(ev_path, "w", encoding="utf-8"), indent=2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--configs",
        default=os.path.join(ROOT, "packs", "fourdgs", "demo", "configs"),
        help="Directory with demo config JSON files",
    )
    ap.add_argument(
        "--copy-to",
        default=os.path.join(ROOT, "packs", "fourdgs", "demo", "outputs"),
    )
    args = ap.parse_args()
    configs = [
        "single_view_dnerf_bouncingballs.json",
        "multi_view_mv4d_rabbit.json",
    ]
    for name in configs:
        run_config(os.path.join(args.configs, name), args.copy_to)
    return 0


if __name__ == "__main__":
    sys.exit(main())
