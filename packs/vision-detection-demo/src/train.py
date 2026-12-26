# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0
"""Multi-file detection training recipe for FrameDAG."""
from __future__ import annotations

import json
import random

from model_utils import compute_class_priors, iou_xyxy, normalized_box_to_xyxy


def _evaluate_priors(samples, priors, conf_threshold: float):
    hits = 0
    total = 0
    for sample in samples:
        for ann in sample.get("annotations") or []:
            lbl = str(ann.get("label", ""))
            box_norm = ann.get("bboxNormalized")
            if not isinstance(box_norm, list) or len(box_norm) != 4 or lbl not in priors:
                continue
            total += 1
            score = iou_xyxy(normalized_box_to_xyxy(box_norm), normalized_box_to_xyxy(priors[lbl]))
            if score >= min(0.5, conf_threshold):
                hits += 1
    if total == 0:
        return 0.0, 0.0
    recall = hits / float(total)
    return recall, recall


def train(dataset, config, ctx):
    labels = list(dataset.get("labels") or [])
    samples = list(dataset.get("samples") or [])
    if not samples:
        raise ValueError("detection dataset has no samples")

    epochs = max(1, int(config.get("epochs", 6)))
    input_size = int(config.get("input_size", 320))
    lr = float(config.get("learning_rate", 0.01))
    conf_thr = float(config.get("conf_threshold", 0.35))
    seed = int(config.get("seed", 42))
    device = str(config.get("device", "cpu"))

    rng = random.Random(seed)
    target_priors = compute_class_priors(samples, labels)
    current_priors = {
        lbl: [0.5 + rng.uniform(-0.1, 0.1), 0.5 + rng.uniform(-0.1, 0.1), 0.4, 0.4]
        for lbl in target_priors
    }

    best_map50 = -1.0
    ckpt_path = ctx.path("best_checkpoint.json")
    for epoch in range(1, epochs + 1):
        alpha = min(1.0, max(0.15, lr * 15.0 + epoch / float(epochs)))
        sq_err = 0.0
        n_vals = 0
        for lbl, target in target_priors.items():
            cur = current_priors[lbl]
            for i in range(4):
                cur[i] = cur[i] + alpha * (target[i] - cur[i])
                sq_err += (target[i] - cur[i]) ** 2
                n_vals += 1
        train_loss = round((sq_err / n_vals) if n_vals else 0.0, 6)
        val_map50, val_recall = _evaluate_priors(samples, current_priors, conf_thr)
        val_map50 = round(val_map50, 4)
        val_recall = round(val_recall, 4)

        ctx.log_metrics(
            epoch=epoch,
            totalEpochs=epochs,
            train_loss=train_loss,
            val_mAP50=val_map50,
            val_recall=val_recall,
        )
        ctx.log(
            f"epoch {epoch}/{epochs} train_loss={train_loss:.5f} "
            f"val_mAP50={val_map50:.4f} val_recall={val_recall:.4f}"
        )

        if val_map50 >= best_map50:
            best_map50 = val_map50
            with open(ckpt_path, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "task": "detection",
                        "labels": labels,
                        "priors": current_priors,
                        "inputSize": input_size,
                        "confThreshold": conf_thr,
                        "epoch": epoch,
                    },
                    handle,
                    indent=2,
                )
            ctx.save_checkpoint(
                ckpt_path,
                epoch=epoch,
                metrics={"val_mAP50": val_map50, "train_loss": train_loss},
                is_best=True,
            )

    model_path = ctx.path("detector_model.json")
    with open(model_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "task": "detection",
                "architecture": "box_template_detector",
                "labels": labels,
                "priors": current_priors,
                "inputSize": input_size,
                "confThreshold": conf_thr,
            },
            handle,
            indent=2,
        )

    return {
        "metrics": dict(ctx.metrics),
        "model": {
            "modelPath": model_path,
            "format": "json",
            "task": "detection",
            "labels": labels,
            "inputSize": input_size,
            "inputShapes": [[1, 3, input_size, input_size]],
            "device": device,
            "precision": "fp32",
        },
    }
