#!/usr/bin/env python3
# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0
"""Optional 4DGS example integration test (requires FrameDAG + CUDA/gsplat).

Gated by FRAMEDAG_ENABLE_RESEARCH_MODELS=1 and a sibling/FRAMEDAG_PLATFORM_DIR
framedag-platform checkout. Uses the pack operator source directly (the
generic python.custom_op path is covered by FrameDAG core contract tests).
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _support import ROOT, env_flag, load_operator_module

REQUIRE_RESEARCH = env_flag("FRAMEDAG_ENABLE_RESEARCH_MODELS")


def _has_cuda_runtime() -> bool:
    if not Path("/dev/nvidia0").exists():
        return False
    try:
        import torch  # noqa: F401
        import gsplat  # noqa: F401
    except Exception:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


@unittest.skipUnless(
    REQUIRE_RESEARCH,
    "optional 4DGS example tests are gated; set FRAMEDAG_ENABLE_RESEARCH_MODELS=1",
)
class FourDGSExampleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not _has_cuda_runtime():
            raise unittest.SkipTest("4DGS example requires CUDA GPU, torch and gsplat")
        try:
            module = load_operator_module(
                ROOT / "packs" / "fourdgs" / "src" / "fourdgs_reconstruct_py.py",
                "fourdgs_example_operator",
            )
        except Exception as exc:  # noqa: BLE001
            raise unittest.SkipTest(f"framedag-platform SDK unavailable: {exc}") from exc
        cls.operator = staticmethod(module.fourdgs_reconstruct_py)
        from framedag_sandbox.sdk import FrameView

        cls.FrameView = FrameView

    def _load_config(self, filename: str, output_dir: str) -> dict:
        raw = json.loads(
            (ROOT / "packs" / "fourdgs" / "demo" / "configs" / filename).read_text(
                encoding="utf-8"
            )
        )
        params = dict(raw.get("params") or {})

        def resolve(value: str) -> str:
            p = Path(value)
            if p.is_absolute():
                return str(p)
            candidate = ROOT / p
            return str(candidate if candidate.exists() or value.startswith("packs/") else Path.cwd() / p)

        for key in ("video_path", "cameras_path"):
            if isinstance(params.get(key), str):
                params[key] = resolve(params[key])
        if isinstance(params.get("video_paths"), list):
            params["video_paths"] = [resolve(p) for p in params["video_paths"]]
        params["output_dir"] = output_dir
        # Keep the integration check fast while exercising the artifact pipeline.
        params.update(
            {
                "iterations": 24,
                "train_size": 64,
                "temporal_frames": 8,
                "num_gaussians": 900,
                "preview_size": 96,
                "preview_seconds": 0.5,
                "preview_fps": 8,
                "export_keyframes": 6,
            }
        )
        return params

    def _run(self, filename: str, mode: str, expected_views: int) -> None:
        with tempfile.TemporaryDirectory(prefix="framedag_fourdgs_example_") as td:
            params = self._load_config(filename, td)
            frame = self.FrameView(
                frame_id=0,
                array=np.zeros((8, 8, 3), dtype=np.uint8),
                annotations={},
            )
            ann = self.operator(frame, params)
            self.assertIn("reconstruction", ann)
            rec = ann["reconstruction"]
            self.assertEqual(rec.get("mode"), mode)
            self.assertGreaterEqual(rec.get("frame_count", 0), 2)
            self.assertEqual(rec.get("view_count"), expected_views)
            self.assertGreater(rec.get("num_gaussians", 0), 100)
            self.assertIn("loss", rec)

            pc = rec["point_cloud"]
            ply = Path(pc["path"])
            glb = Path(pc["glb_path"])
            self.assertTrue(ply.is_file())
            self.assertGreater(ply.stat().st_size, 1000)
            self.assertTrue(glb.is_file())
            self.assertEqual(glb.read_bytes()[:4], b"glTF")

            cam_artifact = rec["camera_poses"]
            cameras = json.loads(Path(cam_artifact["path"]).read_text(encoding="utf-8"))
            self.assertEqual(cameras.get("schema"), "framedag.cameras.v1")
            self.assertIn("extrinsics", cameras)
            self.assertIn("intrinsics", cameras)

            fd = rec["four_d_gaussians"]
            self.assertEqual(fd.get("schema"), "framedag.4dgs.v1")
            self.assertGreaterEqual(fd.get("keyframes", 0), 2)
            fd_json = json.loads(Path(fd["path"]).read_text(encoding="utf-8"))
            self.assertEqual(fd_json.get("schema"), "framedag.4dgs.v1")
            self.assertEqual(fd_json.get("mode"), mode)
            self.assertGreaterEqual(len(fd_json.get("keyframes", [])), 2)
            self.assertIn("positions", fd_json["keyframes"][0])
            self.assertIn("colors", fd_json["keyframes"][0])
            self.assertIn("scales", fd_json)
            self.assertIn("opacities", fd_json)

            preview = Path(rec["preview_video"]["path"])
            self.assertTrue(preview.is_file())
            self.assertGreater(preview.stat().st_size, 500)
            contact = Path(rec["contact_sheet"])
            self.assertTrue(contact.is_file())

            events = ann.get("events", [])
            matching = [
                ev
                for ev in events
                if ev.get("eventType") == "inference.reconstruction"
                and ev.get("source", {}).get("operatorType") == "fourdgs_reconstruct_py"
            ]
            self.assertTrue(matching, events)
            ev = matching[0]
            self.assertEqual(ev.get("category"), "inference")
            self.assertEqual(ev.get("label"), "4dgs_" + mode)
            kinds = {art.get("kind") for art in ev.get("artifacts", [])}
            for kind in ("point_cloud", "glb", "camera_poses", "four_d_gaussians", "preview_video"):
                self.assertIn(kind, kinds)

    def test_single_view_bouncing_balls(self) -> None:
        self._run(
            "single_view_dnerf_bouncingballs.json",
            mode="single_view",
            expected_views=1,
        )

    def test_multi_view_rabbit(self) -> None:
        self._run(
            "multi_view_mv4d_rabbit.json",
            mode="multi_view",
            expected_views=4,
        )


if __name__ == "__main__":
    unittest.main()
