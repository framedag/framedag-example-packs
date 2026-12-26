# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0
"""Post-training exporter emitting a deployment bundle and preprocess contract."""
from __future__ import annotations

import json
from pathlib import Path


def export(model, dataset, config, ctx):
    src_path = Path(model["modelPath"])
    raw = json.loads(src_path.read_text(encoding="utf-8"))
    input_size = int(config.get("input_size", model.get("inputSize", 320)))
    contract = {
        "colorSpace": "RGB",
        "resizeMode": "letterbox",
        "inputSize": [input_size, input_size],
        "normalize": {
            "scale": 1.0 / 255.0,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        },
    }
    bundle_path = Path(ctx.path("detector_bundle.json"))
    bundle = {
        "bundleType": "vision-detection-demo",
        "task": "detection",
        "labels": raw.get("labels", model.get("labels", [])),
        "priors": raw.get("priors", {}),
        "confThreshold": raw.get("confThreshold", 0.35),
        "preprocessContract": contract,
    }
    bundle_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "path": str(bundle_path),
        "format": "bundle",
        "precision": str(model.get("precision", "fp32")),
        "preprocessContract": contract,
        "preferred": True,
    }
