# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0
"""Inference operator for vision-detection-demo trained bundles."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from framedag_sdk import (
    BaseOperator,
    FrameView,
    ModelRef,
    OperatorContext,
    Param,
    emit_event,
    operator,
    with_image,
)


@operator(
    "demo_box_detect_py",
    display_name="Box Template Detector Inference",
    category="ai_infer",
    description="Emits detections from a trained Vision Detection Demo bundle.",
    task="detection",
)
class DemoBoxDetector(BaseOperator):
    """Stateful detection operator backed by a Vision Detection Demo bundle."""

    model_id: ModelRef = Param(
        type="ModelRef",
        task="detection",
        pack_id="example.vision-detection-demo",
        label="Detector Model",
        required=True,
    )
    conf: float = Param(
        type="Float",
        default=0.35,
        min=0.05,
        max=0.95,
        step=0.05,
        label="Confidence Threshold",
        hot_patch=True,
    )
    max_detections: int = Param(
        type="Int",
        default=50,
        min=1,
        max=500,
        label="Max Detections",
        group="advanced",
        hot_patch=True,
    )

    def __init__(self) -> None:
        super().__init__()
        self._labels: List[str] = []
        self._priors: Dict[str, List[float]] = {}
        self._preprocess: Dict[str, Any] = {}
        self._bundle_loaded: bool = False
        self._bundle_conf: float = 0.5

    def setup(self, ctx: OperatorContext) -> None:
        self._labels = list(ctx.model_labels)
        self._priors = {}
        self._preprocess = dict(ctx.preprocess_contract)
        self._bundle_loaded = False
        self._bundle_conf = float(self.conf)

        bundle_path = ctx.artifact_path("bundle") or ctx.model_path
        if bundle_path and Path(bundle_path).is_file():
            data = json.loads(Path(bundle_path).read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if data.get("labels"):
                    self._labels = [str(x) for x in data["labels"]]
                if isinstance(data.get("priors"), dict):
                    self._priors = data["priors"]
                if not self._preprocess and isinstance(data.get("preprocessContract"), dict):
                    self._preprocess = dict(data["preprocessContract"])
                if "confThreshold" in data:
                    self._bundle_conf = float(data["confThreshold"])
                self._bundle_loaded = True

    def on_param_update(self, changed: Dict[str, Any], ctx: OperatorContext) -> None:
        # Hot-patchable thresholds are already applied on self without reloading weights.
        del changed, ctx

    def process(self, frame: FrameView) -> Dict[str, Any]:
        h, w = frame.array.shape[:2]
        threshold = float(self.conf)
        limit = max(1, int(self.max_detections))
        detections: List[Dict[str, Any]] = []

        if self._bundle_loaded:
            for idx, label in enumerate(self._labels):
                box = self._priors.get(label)
                if not isinstance(box, list) or len(box) != 4:
                    continue
                cx, cy, bw, bh = box
                x = max(0.0, (float(cx) - float(bw) * 0.5) * w)
                y = max(0.0, (float(cy) - float(bh) * 0.5) * h)
                score = round(max(threshold, self._bundle_conf, 0.5), 3)
                if score < threshold:
                    continue
                detections.append(
                    {
                        "class_id": idx,
                        "label": label,
                        "score": score,
                        "bbox": [
                            round(x, 1),
                            round(y, 1),
                            round(float(bw) * w, 1),
                            round(float(bh) * h, 1),
                        ],
                    }
                )
                if len(detections) >= limit:
                    break

        ann = dict(frame.annotations) if isinstance(frame.annotations, dict) else {}
        ann["detections"] = detections
        ann["bundle_loaded"] = self._bundle_loaded
        if self._preprocess.get("colorSpace"):
            ann["preprocess_color_space"] = str(self._preprocess["colorSpace"])
        if detections:
            top = max(detections, key=lambda d: float(d.get("score", 0.0)))
            emit_event(
                ann,
                "inference.detection",
                label=str(top.get("label", "")),
                confidence=float(top.get("score", 0.0)),
                object_count=len(detections),
                payload={"detections": detections},
                source={
                    "runtime": "python",
                    "backend": "python_sandbox",
                    "operatorType": "demo_box_detect_py",
                },
                tags=["detection", "vision-detection-demo"],
            )
        return with_image(ann, frame.array, "BGR8")
