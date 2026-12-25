#!/usr/bin/env python3
# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0
"""TENSORRT native inference pack e2e test.

Builds/loads the pack native plugin, generates a deterministic ONNX model,
uploads it through the control plane, then verifies manifest-driven model
metadata injection (`model_id` -> `model_path`/backend config) and debug-frame
inference through the platform worker.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

PACK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PACK_DIR.parents[1]
PLUGIN_FILE = "libframedag_plugin_tensorrt.so"
PLUGIN_SUBDIR = "tensorrt/plugins"
OPERATOR = "trt.yolo_detect"
RUNTIME = "tensorrt"
DEVICE = "cuda"
EXTRA_INPUTS = {'precision': 'fp32', 'workspace_mb': 256, 'device_id': 0}
SKIPPED_TAG = "TENSORRT_E2E_SKIPPED"
OK_TAG = "TENSORRT_E2E_OK"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform-root", default="")
    ap.add_argument("--build-dir", default="")
    return ap.parse_args()


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def main():
    args = parse_args()
    platform_root = Path(
        args.platform_root
        or os.environ.get("FRAMEDAG_PLATFORM_DIR")
        or (REPO_ROOT.parent / "framedag-platform")
    ).resolve()
    build_dir = Path(
        args.build_dir
        or os.environ.get("FRAMEDAG_BUILD_DIR")
        or (platform_root / "build")
    ).resolve()
    pack_build_dir = Path(
        os.environ.get("FRAMEDAG_PACK_BUILD_DIR") or (PACK_DIR / "build")
    ).resolve()
    plugin_dir = pack_build_dir / PLUGIN_SUBDIR
    plugin_path = plugin_dir / PLUGIN_FILE
    if not plugin_path.exists():
        env = dict(os.environ)
        env["FRAMEDAG_PACK_DIR"] = str(PACK_DIR)
        env["FRAMEDAG_PLATFORM_DIR"] = str(platform_root)
        env["FRAMEDAG_BUILD_DIR"] = str(build_dir)
        env["FRAMEDAG_PACK_BUILD_DIR"] = str(pack_build_dir)
        subprocess.run(["bash", str(PACK_DIR / "scripts" / "build_native.sh")],
                       env=env, check=False)
    if not plugin_path.exists():
        print(f"{SKIPPED_TAG} native plugin not built (SDK unavailable)")
        return 0

    cp_bin = build_dir / "services" / "control_plane" / "framedag_control_plane"
    worker_bin = build_dir / "services" / "engine_worker" / "framedag_worker"
    platform_plugin_dir = build_dir / "plugins"
    for path in (cp_bin, worker_bin, platform_plugin_dir, plugin_path):
        if not path.exists():
            print(f"TENSORRT_E2E_FAILED: missing build artifact: {path}", file=sys.stderr)
            return 2

    cp_port, grpc_port, worker_port = free_port(), free_port(), free_port()
    data_dir = tempfile.mkdtemp(prefix="framedag_tensorrt_e2e_")
    procs = []

    def req(method, path, body=None, token=None, timeout=60):
        data = None if body is None else json.dumps(body).encode()
        r = urllib.request.Request(f"http://127.0.0.1:{cp_port}{path}", data=data, method=method)
        r.add_header("Content-Type", "application/json")
        if token:
            r.add_header("Authorization", "Bearer " + token)
        try:
            with urllib.request.urlopen(r, timeout=timeout) as resp:
                raw = resp.read().decode()
                try:
                    return resp.status, json.loads(raw)
                except Exception:
                    return resp.status, raw
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode(errors="replace")
            try:
                return exc.code, json.loads(raw)
            except Exception:
                return exc.code, raw

    try:
        models_dir = Path(data_dir) / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        gen = subprocess.run(
            [sys.executable, str(PACK_DIR / "scripts" / "gen_test_onnx.py"), str(models_dir)],
            text=True, capture_output=True, check=False,
        )
        if gen.returncode != 0:
            raise RuntimeError(gen.stderr + gen.stdout)
        yolo_path = models_dir / "test_yolo.onnx"

        cp_env = dict(os.environ)
        if not cp_env.get("FRAMEDAG_PACK_MANIFESTS"):
            cp_env["FRAMEDAG_PACK_MANIFESTS"] = str(PACK_DIR / "framedag-pack.json")
        cp_log = open(Path(data_dir) / "cp.log", "w")
        cp = subprocess.Popen(
            [str(cp_bin), "--host", "127.0.0.1", "--port", str(cp_port),
             "--grpc-host", "127.0.0.1", "--grpc-port", str(grpc_port),
             "--data-dir", data_dir, "--admin-user", "admin",
             "--admin-password", "e2e-password-123", "--gb28181-disable"],
            stdout=cp_log, stderr=subprocess.STDOUT, env=cp_env,
        )
        procs.append(cp)
        ready = False
        for _ in range(120):
            try:
                if req("GET", "/health")[0] == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.1)
        if not ready:
            raise RuntimeError("control plane did not start")

        env = dict(os.environ)
        pybin = "/opt/framedag-python/bin/python"
        if os.path.exists(pybin):
            env["FRAMEDAG_PYTHON_BIN"] = pybin
        worker_log = open(Path(data_dir) / "worker.log", "w")
        worker = subprocess.Popen(
            [str(worker_bin), "--worker-id", "worker-tensorrt-e2e",
             "--ip", "127.0.0.1", "--port", str(worker_port),
             "--plugin-dir", str(platform_plugin_dir),
             "--plugin-dir", str(plugin_dir),
             "--control", f"127.0.0.1:{grpc_port}"],
            stdout=worker_log, stderr=subprocess.STDOUT, env=env,
        )
        procs.append(worker)

        token = ""
        for _ in range(120):
            st, body = req("POST", "/v1/auth/login",
                           {"username": "admin", "password": "e2e-password-123"})
            if st == 200 and body.get("accessToken"):
                token = body["accessToken"]
                st2, workers = req("GET", "/v1/workers", token=token)
                if st2 == 200 and workers.get("workers"):
                    break
            time.sleep(0.25)
        if not token:
            raise RuntimeError("login failed")
        st, ops = req("GET", "/v1/operators", token=token)
        if st != 200:
            raise RuntimeError(f"list operators failed: {st} {ops}")
        op_types = {o.get("typeId") for o in ops.get("operators", [])}
        if OPERATOR not in op_types:
            raise RuntimeError(f"{OPERATOR} missing from worker operators")

        model_b64 = base64.b64encode(yolo_path.read_bytes()).decode()
        st, model = req(
            "POST", "/v1/models",
            {"name": "test_yolo.onnx", "task": "detect", "runtime": RUNTIME,
             "device": DEVICE, "precision": "fp32",
             "backendOptions": {"workspace_mb": 256, "device_id": 0}
                               if RUNTIME == "tensorrt" else {},
             "contentBase64": model_b64},
            token,
        )
        if st != 201:
            raise RuntimeError(f"model upload failed: {st} {model}")
        st, bm = req(
            "POST", f"/v1/models/{model['id']}/benchmark",
            {"warmupRuns": 1, "benchmarkRuns": 3},
            token, timeout=240,
        )
        if st != 200:
            raise RuntimeError(f"benchmark failed: {st} {bm}")
        if float(bm.get("fps", 0.0)) <= 0.0 or float(bm.get("p50Ms", 0.0)) <= 0.0:
            raise RuntimeError(f"invalid benchmark values: {bm}")
        if float(bm.get("p99Ms", 0.0)) < float(bm.get("p95Ms", 0.0)) or float(bm.get("p95Ms", 0.0)) < float(bm.get("p50Ms", 0.0)):
            raise RuntimeError(f"invalid benchmark percentiles: {bm}")
        if RUNTIME == "openvino" and not str(bm.get("backend", "")).startswith("openvino"):
            raise RuntimeError(f"unexpected OpenVINO benchmark backend: {bm}")
        if RUNTIME == "tensorrt" and bm.get("backend") != "tensorrt":
            raise RuntimeError(f"unexpected TensorRT benchmark backend: {bm}")
        if not bm.get("inputShapes") or not bm.get("outputShapes"):
            raise RuntimeError(f"missing benchmark tensor metadata: {bm}")
        dag = {
            "execution_mode": "strict_deterministic",
            "nodes": [
                {"id": "src", "type": "source.test_pattern", "inputs": {}},
                {"id": "yolo", "type": OPERATOR, "inputs": {
                    "model_id": model["id"], "input_width": 64, "input_height": 64,
                    "conf": 0.25, "labels": ["ok_part", "defect"], **EXTRA_INPUTS,
                }},
            ],
            "edges": [{"from": "src:frame", "to": "yolo:frame"}],
        }
        st, rep = req(
            "POST", f"/v1/pipelines/tensorrt-metadata-e2e/debug-frame",
            {"dag": dag}, token, timeout=180,
        )
        if st != 200 or not rep.get("ok"):
            raise RuntimeError(f"debug-frame failed: {st} {rep}")
        ann = rep.get("finalAnnotations", {})
        if not ann.get("detections"):
            raise RuntimeError(f"no detections: {ann}")
        events = rep.get("events", [])
        expected_runtime = "openvino" if RUNTIME == "openvino" else "tensorrt"
        if not any(
            ev.get("eventType") == "inference.detection"
            and ev.get("nodeId") == "yolo"
            and (ev.get("source", {}) or {}).get("operatorType") == OPERATOR
            and (ev.get("source", {}) or {}).get("runtime") == expected_runtime
            for ev in events
        ):
            raise RuntimeError(f"expected inference.detection event missing: {events}")
        print(f"{OK_TAG} model={model['id']} operator={OPERATOR} runtime={expected_runtime}")
        return 0
    finally:
        for proc in reversed(procs):
            try:
                proc.terminate()
            except Exception:
                pass
        for proc in reversed(procs):
            try:
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        shutil.rmtree(data_dir, ignore_errors=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"TENSORRT_E2E_FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
