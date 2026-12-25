#!/usr/bin/env python3
# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0
"""Stdlib tests for pack manifests manifests, demo checksums and the pack CLI."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "framedag_pack.py"


def run_tool(*args: str, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )


class PackToolTest(unittest.TestCase):
    def test_validate_repository_packs(self) -> None:
        proc = run_tool("validate")
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("foundation.sam", proc.stdout)
        self.assertIn("foundation.vggt", proc.stdout)
        self.assertIn("foundation.fourdgs", proc.stdout)
        self.assertIn("example.onnx-inference", proc.stdout)
        self.assertIn("example.openvino-inference", proc.stdout)
        self.assertIn("example.tensorrt-inference", proc.stdout)
        self.assertIn("example.libtorch-training", proc.stdout)
        self.assertIn("validation passed: 7 pack(s)", proc.stdout)

    def test_list_json_contains_operators(self) -> None:
        proc = run_tool("list", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        packs = {p["id"]: p for p in json.loads(proc.stdout)}
        self.assertEqual(
            set(packs),
            {
                "foundation.sam",
                "foundation.vggt",
                "foundation.fourdgs",
                "example.onnx-inference",
                "example.openvino-inference",
                "example.tensorrt-inference",
                "example.libtorch-training",
            },
        )
        self.assertEqual(packs["foundation.sam"]["operators"][0]["id"], "sam_segment_py")
        self.assertEqual(packs["foundation.vggt"]["operators"][0]["id"], "vggt_reconstruct_py")
        self.assertEqual(
            packs["foundation.fourdgs"]["operators"][0]["id"], "fourdgs_reconstruct_py"
        )

    def test_register_dry_run_uploads_operator_entries(self) -> None:
        proc = run_tool("register", "--dry-run")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for op in ("sam_segment_py", "vggt_reconstruct_py", "fourdgs_reconstruct_py"):
            self.assertIn(f"id={op}", proc.stdout)
        self.assertIn("registered 7 pack(s), 3 operator(s) (dry-run)", proc.stdout)

    def test_demo_checksum_verification(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "packs" / "fourdgs" / "scripts" / "prepare_fourdgs_demo.py"),
                "--verify-only",
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("OK", proc.stdout)

    def test_validate_rejects_missing_entry(self) -> None:
        with tempfile.TemporaryDirectory(prefix="framedag_pack_test_") as td:
            fake_root = Path(td)
            pack_dir = fake_root / "packs" / "bad"
            shutil.copytree(ROOT / "packs" / "sam", pack_dir)
            manifest_path = pack_dir / "framedag-pack.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["id"] = "test.bad"
            manifest["operators"][0]["id"] = "bad_operator_py"
            manifest["operators"][0]["entry"] = "src/does_not_exist.py"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            proc = run_tool("validate", "--repo-root", str(fake_root))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("does_not_exist.py", proc.stderr)

    def test_validate_rejects_committed_model_weights(self) -> None:
        with tempfile.TemporaryDirectory(prefix="framedag_pack_test_") as td:
            fake_root = Path(td)
            pack_dir = fake_root / "packs" / "badweight"
            shutil.copytree(ROOT / "packs" / "sam", pack_dir)
            (pack_dir / "weights.safetensors").write_bytes(b"not-a-real-weight")
            proc = run_tool("validate", "--repo-root", str(fake_root))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("model weight file", proc.stderr)

    def test_e2e_runs_declared_test_with_pack_env(self) -> None:
        with tempfile.TemporaryDirectory(prefix="framedag_pack_e2e_test_") as td:
            fake_root = Path(td)
            pack_dir = fake_root / "packs" / "toy"
            (pack_dir / "tests").mkdir(parents=True)
            (pack_dir / "framedag-pack.json").write_text(
                json.dumps(
                    {
                        "schema": "framedag.pack.v1",
                        "id": "test.toy",
                        "name": "Toy",
                        "version": "0.1.0",
                        "description": "toy e2e pack",
                        "license": "Apache-2.0",
                        "requires": {
                            "framedag": ">=0.1.0",
                            "sdk": "framedag-sandbox>=0.1.0",
                            "python": ">=3.10",
                        },
                        "operators": [
                            {"id": "toy.builtin", "builtin": True, "description": "builtin"}
                        ],
                        "tests": [
                            {"name": "toy_e2e", "kind": "e2e", "path": "tests/test_toy.py"}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (pack_dir / "tests" / "test_toy.py").write_text(
                "import os, sys\n"
                "assert os.environ.get('FRAMEDAG_PACK_ID') == 'test.toy'\n"
                "assert os.environ.get('FRAMEDAG_PACK_DIR', '').endswith('toy')\n"
                "assert os.environ.get('FRAMEDAG_PLATFORM_DIR')\n"
                "assert os.environ.get('FRAMEDAG_BUILD_DIR')\n"
                "assert os.environ.get('FRAMEDAG_PACK_BUILD_DIR', '').endswith('build')\n"
                "assert os.environ.get('FRAMEDAG_PACK_MANIFESTS', '').endswith('framedag-pack.json')\n"
                "print('TOY_E2E_OK')\n",
                encoding="utf-8",
            )
            proc = run_tool(
                "e2e", "test.toy", "--repo-root", str(fake_root),
                "--platform-root", str(fake_root / "platform"),
                "--build-dir", str(fake_root / "platform-build"),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertIn("TOY_E2E_OK", proc.stdout)
            self.assertIn("e2e passed: 1 test(s)", proc.stdout)

    def test_build_runs_declared_script_and_e2e_reuses_artifact(self) -> None:
        with tempfile.TemporaryDirectory(prefix="framedag_pack_build_test_") as td:
            fake_root = Path(td)
            pack_dir = fake_root / "packs" / "native_toy"
            (pack_dir / "scripts").mkdir(parents=True)
            (pack_dir / "tests").mkdir(parents=True)
            (pack_dir / "framedag-pack.json").write_text(
                json.dumps(
                    {
                        "schema": "framedag.pack.v1",
                        "id": "test.native-toy",
                        "name": "Native Toy",
                        "version": "0.1.0",
                        "description": "toy native build pack",
                        "license": "Apache-2.0",
                        "requires": {
                            "framedag": ">=0.1.0",
                            "sdk": "framedag-sandbox>=0.1.0",
                            "python": ">=3.10",
                        },
                        "build": {
                            "script": "scripts/build.py",
                            "outputs": ["artifacts/toy.txt"],
                        },
                        "operators": [
                            {"id": "toy.native", "builtin": True, "description": "native"}
                        ],
                        "tests": [
                            {"name": "native_e2e", "kind": "e2e", "path": "tests/test_native.py"}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (pack_dir / "scripts" / "build.py").write_text(
                "import os\n"
                "from pathlib import Path\n"
                "assert os.environ['FRAMEDAG_PLATFORM_DIR']\n"
                "assert os.environ['FRAMEDAG_BUILD_DIR']\n"
                "assert os.environ['FRAMEDAG_PACK_ID'] == 'test.native-toy'\n"
                "out = Path(os.environ['FRAMEDAG_PACK_BUILD_DIR']) / 'artifacts'\n"
                "out.mkdir(parents=True, exist_ok=True)\n"
                "(out / 'toy.txt').write_text('built')\n"
                "print('TOY_BUILD_OK')\n",
                encoding="utf-8",
            )
            (pack_dir / "tests" / "test_native.py").write_text(
                "import os\n"
                "from pathlib import Path\n"
                "built = Path(os.environ['FRAMEDAG_PACK_BUILD_DIR']) / 'artifacts' / 'toy.txt'\n"
                "assert built.read_text() == 'built'\n"
                "print('TOY_NATIVE_E2E_OK')\n",
                encoding="utf-8",
            )
            platform = fake_root / "platform"
            build = fake_root / "platform-build"
            proc = run_tool(
                "build", "test.native-toy", "--repo-root", str(fake_root),
                "--platform-root", str(platform), "--build-dir", str(build),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertIn("TOY_BUILD_OK", proc.stdout)
            self.assertIn("build completed: 1 pack(s)", proc.stdout)
            proc = run_tool(
                "e2e", "test.native-toy", "--repo-root", str(fake_root),
                "--platform-root", str(platform), "--build-dir", str(build),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertIn("TOY_BUILD_OK", proc.stdout)
            self.assertIn("TOY_NATIVE_E2E_OK", proc.stdout)
            self.assertIn("e2e passed: 1 test(s)", proc.stdout)

    def test_register_posts_sources_with_bearer_auth(self) -> None:
        requests: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                requests.append(
                    {
                        "path": self.path,
                        "auth": self.headers.get("Authorization"),
                        "body": body,
                    }
                )
                reply = json.dumps({"id": body["id"], "name": body["name"]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *args) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            proc = run_tool(
                "register",
                "foundation.sam",
                "--url",
                f"http://127.0.0.1:{server.server_port}",
                "--token",
                "test-token",
            )
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertEqual(len(requests), 1)
        req = requests[0]
        self.assertEqual(req["path"], "/v1/custom-operators")
        self.assertEqual(req["auth"], "Bearer test-token")
        self.assertEqual(req["body"]["id"], "sam_segment_py")
        self.assertIn("@operator(\"sam_segment_py\")", req["body"]["source"])


if __name__ == "__main__":
    unittest.main()
