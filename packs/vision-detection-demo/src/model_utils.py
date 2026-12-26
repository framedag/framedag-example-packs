# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0
"""Shared box geometry and IoU helpers for the vision-detection-demo pack."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple


def normalized_box_to_xyxy(box_norm: List[float]) -> Tuple[float, float, float, float]:
    """Convert [cx, cy, w, h] normalized coordinates to [x1, y1, x2, y2]."""
    cx, cy, bw, bh = (float(box_norm[0]), float(box_norm[1]), float(box_norm[2]), float(box_norm[3]))
    return cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5


def iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def compute_class_priors(samples: List[Dict[str, Any]], labels: List[str]) -> Dict[str, List[float]]:
    """Estimate mean normalized box [cx, cy, w, h] per class from dataset annotations."""
    sums: Dict[str, List[float]] = {lbl: [0.0, 0.0, 0.0, 0.0] for lbl in labels}
    counts: Dict[str, int] = {lbl: 0 for lbl in labels}
    for sample in samples:
        for ann in sample.get("annotations") or []:
            if not isinstance(ann, dict):
                continue
            lbl = str(ann.get("label", ""))
            box_norm = ann.get("bboxNormalized")
            if not isinstance(box_norm, list) or len(box_norm) != 4:
                continue
            if lbl not in sums:
                sums[lbl] = [0.0, 0.0, 0.0, 0.0]
                counts[lbl] = 0
            for i in range(4):
                sums[lbl][i] += float(box_norm[i])
            counts[lbl] += 1
    priors: Dict[str, List[float]] = {}
    for lbl, acc in sums.items():
        c = counts.get(lbl, 0)
        if c > 0:
            priors[lbl] = [round(v / c, 6) for v in acc]
        else:
            priors[lbl] = [0.5, 0.5, 0.25, 0.25]
    return priors
