#!/usr/bin/env python3
# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0
"""Optional SAM / VGGT integration tests for the foundation example packs.

Gated by FRAMEDAG_ENABLE_RESEARCH_MODELS=1 (and for VGGT additionally
FRAMEDAG_ACCEPT_NONCOMMERCIAL_MODELS=1 because VGGT-1B is CC-BY-NC-4.0).
Requires a sibling or FRAMEDAG_PLATFORM_DIR framedag-platform checkout.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _support import ROOT, env_flag, load_operator_module

REQUIRE_RESEARCH = env_flag("FRAMEDAG_ENABLE_RESEARCH_MODELS")
ACCEPT_NONCOMMERCIAL = env_flag("FRAMEDAG_ACCEPT_NONCOMMERCIAL_MODELS")


def synthetic_scene(w: int, h: int, shift: int = 0) -> np.ndarray:
    """BGR synthetic scene mirroring FrameDAG's C++ test fixture."""
    xx = np.arange(w, dtype=np.float32)[None, :]
    yy = np.arange(h, dtype=np.float32)[:, None]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = np.clip(40 + (xx * 80) / w, 0, 255).astype(np.uint8)
    img[:, :, 1] = np.clip(60 + (yy * 60) / h, 0, 255).astype(np.uint8)
    img[:, :, 2] = 90
    x1, y1, x2, y2 = 180 + shift, 110, 460 + shift, 330
    img[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = (30, 200, 240)
    img[50:150, 60:150] = (80, 220, 70)
    return img


@unittest.skipUnless(
    REQUIRE_RESEARCH,
    "foundation example tests are gated; set FRAMEDAG_ENABLE_RESEARCH_MODELS=1",
)
class FoundationExampleTest(unittest.TestCase):
    def test_sam_prompt_box_segmentation(self) -> None:
        model_dir = Path(
            os.environ.get("FRAMEDAG_SAM_MODEL_DIR", "/opt/framedag-models/slimsam")
        )
        if not (model_dir / "vision_encoder.onnx").is_file() or not (
            model_dir / "prompt_encoder_mask_decoder.onnx"
        ).is_file():
            self.skipTest(f"SAM ONNX model not installed at {model_dir}")
        try:
            module = load_operator_module(
                ROOT / "packs" / "sam" / "src" / "sam_segment_py.py",
                "sam_example_operator",
            )
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"framedag-platform SDK unavailable: {exc}")
        from framedag_sandbox.sdk import FrameView

        with tempfile.TemporaryDirectory(prefix="framedag_sam_example_") as td:
            params = {
                "model_dir": str(model_dir),
                "device": "cpu",
                "box": [180, 110, 460, 330],
                "label": "cyan_widget",
                "mask_output_dir": td,
            }
            ann = module.sam_segment_py(
                FrameView(frame_id=11, array=synthetic_scene(640, 480, 0), annotations={}),
                params,
            )
            self.assertIn("segmentations", ann)
            self.assertTrue(ann["segmentations"])
            seg = ann["segmentations"][0]
            self.assertEqual(seg.get("label"), "cyan_widget")
            self.assertGreater(seg.get("area", 0), 5000)
            bbox = seg.get("bbox")
            self.assertEqual(len(bbox), 4)
            self.assertGreater(bbox[2] - bbox[0], 100)
            self.assertGreater(bbox[3] - bbox[1], 100)
            self.assertIn("mask_rle", seg)
            self.assertTrue(seg["mask_rle"].get("counts"))
            mask_path = Path(seg.get("mask_path", ""))
            self.assertTrue(mask_path.is_file())
            self.assertGreater(mask_path.stat().st_size, 100)

            events = ann.get("events", [])
            self.assertTrue(events)
            ev = events[0]
            self.assertEqual(ev.get("eventType"), "inference.segmentation")
            self.assertEqual(ev.get("label"), "cyan_widget")
            self.assertEqual(ev.get("source", {}).get("operatorType"), "sam_segment_py")
            self.assertEqual(ev.get("source", {}).get("runtime"), "onnxruntime")
            self.assertTrue(ev.get("artifacts"))
            self.assertEqual(ev["artifacts"][0].get("kind"), "mask")
            self.assertEqual(ev["artifacts"][0].get("path"), str(mask_path))

    @unittest.skipUnless(
        ACCEPT_NONCOMMERCIAL,
        "VGGT-1B weights are CC-BY-NC-4.0; set FRAMEDAG_ACCEPT_NONCOMMERCIAL_MODELS=1 "
        "only for non-commercial/research use",
    )
    def test_vggt_two_view_reconstruction(self) -> None:
        model_path = Path(
            os.environ.get(
                "FRAMEDAG_VGGT_MODEL_PATH",
                "/opt/framedag-models/vggt-1b/model.safetensors",
            )
        )
        code_dir = Path(
            os.environ.get("FRAMEDAG_VGGT_CODE_DIR", "/opt/framedag-models/vggt-src")
        )
        if not model_path.is_file() or not (
            code_dir / "vggt" / "models" / "vggt.py"
        ).is_file():
            self.skipTest(f"VGGT model/source not installed at {model_path}")
        try:
            module = load_operator_module(
                ROOT / "packs" / "vggt" / "src" / "vggt_reconstruct_py.py",
                "vggt_example_operator",
            )
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"framedag-platform SDK unavailable: {exc}")
        from framedag_sandbox.sdk import FrameView

        with tempfile.TemporaryDirectory(prefix="framedag_vggt_example_") as td:
            params = {
                "model_path": str(model_path),
                "code_dir": str(code_dir),
                "device": "cuda",
                "dtype": "bf16",
                "num_frames": 2,
                "preprocess_mode": "pad",
                "max_points": 4000,
                "output_dir": td,
            }
            first = module.vggt_reconstruct_py(
                FrameView(frame_id=100, array=synthetic_scene(518, 518, 0), annotations={}),
                params,
            )
            self.assertIn("reconstruction_pending", first)
            pending = first["reconstruction_pending"]
            self.assertEqual(pending.get("buffered_frames"), 1)
            self.assertEqual(pending.get("required_frames"), 2)
            ann = module.vggt_reconstruct_py(
                FrameView(frame_id=101, array=synthetic_scene(518, 518, 20), annotations={}),
                params,
            )
            self.assertIn("reconstruction", ann)
            rec = ann["reconstruction"]
            self.assertEqual(rec.get("frame_count"), 2)
            self.assertEqual(len(rec.get("extrinsics", [])), 2)
            self.assertEqual(len(rec.get("intrinsics", [])), 2)
            self.assertEqual(len(rec.get("depth_stats", [])), 2)
            pc = rec["point_cloud"]
            self.assertGreater(pc.get("sampled_points", 0), 100)
            ply = Path(pc.get("path", ""))
            glb = Path(pc.get("glb_path", ""))
            self.assertTrue(ply.is_file())
            self.assertGreater(ply.stat().st_size, 1000)
            self.assertTrue(glb.is_file())
            self.assertEqual(glb.read_bytes()[:4], b"glTF")
            cameras_path = Path(rec["camera_poses"].get("path", ""))
            self.assertTrue(cameras_path.is_file())
            cameras = json.loads(cameras_path.read_text(encoding="utf-8"))
            self.assertEqual(cameras.get("schema"), "framedag.cameras.v1")
            self.assertEqual(len(cameras.get("extrinsics", [])), 2)
            self.assertEqual(len(cameras.get("intrinsics", [])), 2)
            self.assertEqual(len(cameras.get("frameIds", [])), 2)

            events = ann.get("events", [])
            matching = [
                ev
                for ev in events
                if ev.get("eventType") == "inference.reconstruction"
                and ev.get("source", {}).get("operatorType") == "vggt_reconstruct_py"
            ]
            self.assertTrue(matching)
            ev = matching[0]
            kinds = {art.get("kind") for art in ev.get("artifacts", [])}
            self.assertIn("point_cloud", kinds)
            self.assertIn("glb", kinds)
            self.assertIn("camera_poses", kinds)


if __name__ == "__main__":
    unittest.main()
