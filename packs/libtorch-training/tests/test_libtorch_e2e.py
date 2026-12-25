#!/usr/bin/env python3
# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0

"""LibTorch training pack e2e test: dataset -> trainer -> model -> torch.classifier -> events.

Run via:
    python3 tools/framedag_pack.py e2e example.libtorch-training \
        --platform-root ../framedag-platform --build-dir ../framedag-platform/build
The script builds the pack native LibTorch plugin + framedag_trainer, starts a
real FrameDAG control plane which discovers the pack trainer from the pack
manifest (`FRAMEDAG_PACK_MANIFESTS`), and starts a worker loading core + pack
plugin directories.
"""

import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def bmp_bytes(b, g, r, w=32, h=32):
    row = ((w * 3 + 3) // 4) * 4
    pixels = bytearray()
    for y in range(h):
        rowbuf = bytearray()
        for x in range(w):
            if 6 <= x < w - 6 and 6 <= y < h - 6:
                rowbuf += bytes([b, g, r])
            else:
                rowbuf += bytes([20, 20, 20])
        rowbuf += bytes(row - len(rowbuf))
        pixels += rowbuf
    size = 54 + len(pixels)
    hdr = b"BM" + struct.pack("<IHHI", size, 0, 0, 54)
    dib = struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, len(pixels), 2835, 2835, 0, 0)
    return bytes(hdr + dib + pixels)


PACK_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
REPO_ROOT = os.path.abspath(os.path.join(PACK_DIR, "..", ".."))


def resolve_paths():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--platform-root", default="")
    ap.add_argument("--build-dir", default="")
    args = ap.parse_args()
    platform = os.path.abspath(
        args.platform_root
        or os.environ.get("FRAMEDAG_PLATFORM_DIR")
        or os.path.join(os.path.dirname(REPO_ROOT), "framedag-platform")
    )
    build_dir = os.path.abspath(
        args.build_dir
        or os.environ.get("FRAMEDAG_BUILD_DIR")
        or os.path.join(platform, "build")
    )
    return platform, build_dir


def main():
    platform_root, build_dir = resolve_paths()
    pack_build_dir = os.path.abspath(
        os.environ.get("FRAMEDAG_PACK_BUILD_DIR") or os.path.join(PACK_DIR, "build")
    )
    trainer_bin = os.path.join(pack_build_dir, "torch/bin/framedag_trainer")
    pack_plugin_dir = os.path.join(pack_build_dir, "torch/plugins")
    pack_plugin = os.path.join(pack_plugin_dir, "libframedag_plugin_torch.so")
    if not (os.path.exists(trainer_bin) and os.path.exists(pack_plugin)):
        build_env = dict(os.environ)
        build_env["FRAMEDAG_PACK_DIR"] = PACK_DIR
        build_env["FRAMEDAG_PLATFORM_DIR"] = platform_root
        build_env["FRAMEDAG_BUILD_DIR"] = build_dir
        build_env["FRAMEDAG_PACK_BUILD_DIR"] = pack_build_dir
        built = subprocess.run(
            ["bash", os.path.join(PACK_DIR, "scripts", "build_native.sh")],
            env=build_env, check=False,
        )
        if built.returncode != 0:
            print("LIBTORCH_E2E_FAILED: native plugin/trainer build failed", file=sys.stderr)
            return 2
    required = [
        os.path.join(build_dir, "services/control_plane/framedag_control_plane"),
        os.path.join(build_dir, "services/engine_worker/framedag_worker"),
        os.path.join(build_dir, "plugins"),
        trainer_bin,
        pack_plugin,
    ]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        print("LIBTORCH_E2E_FAILED: missing platform/LibTorch build artifacts: " + ", ".join(missing), file=sys.stderr)
        return 2
    cp_port, grpc_port, worker_port = free_port(), free_port(), free_port()
    data_dir = tempfile.mkdtemp(prefix="framedag_train_e2e_")
    procs = []

    def req(method, path, body=None, token=None, timeout=30):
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
        except urllib.error.HTTPError as e:
            raw = e.read().decode()
            try:
                return e.code, json.loads(raw)
            except Exception:
                return e.code, raw

    try:
        cp_env = dict(os.environ)
        cp_env.pop("FRAMEDAG_TRAINER_BIN", None)
        if not cp_env.get("FRAMEDAG_PACK_MANIFESTS"):
            cp_env["FRAMEDAG_PACK_MANIFESTS"] = os.path.join(PACK_DIR, "framedag-pack.json")
        cp_log = open(os.path.join(data_dir, "cp.log"), "w")
        cp = subprocess.Popen(
            [
                os.path.join(build_dir, "services/control_plane/framedag_control_plane"),
                "--host", "127.0.0.1", "--port", str(cp_port),
                "--grpc-host", "127.0.0.1", "--grpc-port", str(grpc_port),
                "--data-dir", data_dir, "--admin-user", "admin",
                "--admin-password", "e2e-password-123", "--gb28181-disable",
            ],
            stdout=cp_log, stderr=subprocess.STDOUT, env=cp_env,
        )
        procs.append(cp)
        for _ in range(100):
            try:
                if req("GET", "/health")[0] == 200:
                    break
            except Exception:
                pass
            time.sleep(0.1)
        env = dict(os.environ)
        pybin = "/opt/framedag-python/bin/python"
        if os.path.exists(pybin):
            env["FRAMEDAG_PYTHON_BIN"] = pybin
        worker_log = open(os.path.join(data_dir, "worker.log"), "w")
        wk = subprocess.Popen(
            [
                os.path.join(build_dir, "services/engine_worker/framedag_worker"),
                "--worker-id", "worker-train-e2e", "--ip", "127.0.0.1",
                "--port", str(worker_port),
                "--plugin-dir", os.path.join(build_dir, "plugins"),
                "--plugin-dir", pack_plugin_dir,
                "--control", f"127.0.0.1:{grpc_port}",
            ],
            stdout=worker_log, stderr=subprocess.STDOUT, env=env,
        )
        procs.append(wk)
        token = ""
        for _ in range(120):
            st, body = req("POST", "/v1/auth/login",
                           {"username": "admin", "password": "e2e-password-123"})
            if st == 200 and body.get("accessToken"):
                token = body["accessToken"]
                st2, w = req("GET", "/v1/workers", token=token)
                if st2 == 200 and w.get("workers"):
                    break
            time.sleep(0.25)
        assert token, "login failed"
        ops = req("GET", "/v1/operators", token=token)[1]["operators"]
        assert any(o["typeId"] == "torch.classifier" for o in ops), "torch.classifier missing"

        samples = []
        for _ in range(12):
            samples.append({"label": "red",
                            "imageBase64": base64.b64encode(bmp_bytes(30, 30, 220)).decode()})
            samples.append({"label": "blue",
                            "imageBase64": base64.b64encode(bmp_bytes(220, 30, 30)).decode()})
        st, ds = req("POST", "/v1/datasets",
                     {"name": "e2e colors", "labels": ["red", "blue"], "samples": samples}, token)
        assert st == 201, (st, ds)
        gpu_ok = False
        try:
            gpu_ok = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, timeout=5).returncode == 0
        except Exception:
            gpu_ok = False
        train_device = "cuda" if gpu_ok else "cpu"
        st, job = req("POST", "/v1/training-jobs", {
            "name": "e2e torch train", "datasetId": ds["id"],
            "config": {"epochs": 8, "inputSize": 16, "batchSize": 8,
                       "learningRate": 0.005, "valRatio": 0.25, "seed": 42,
                       "device": train_device, "modelName": "e2e-torch-cls"},
        }, token)
        assert st == 201, (st, job)
        final = None
        for _ in range(300):
            st, cur = req("GET", f"/v1/training-jobs/{job['id']}", token=token)
            assert st == 200, (st, cur)
            if cur.get("status") in ("succeeded", "failed", "cancelled"):
                final = cur
                break
            time.sleep(0.2)
        assert final and final["status"] == "succeeded", final
        assert final["metrics"]["valAccuracy"] >= 0.8, final["metrics"]
        assert final["metrics"].get("device") == train_device, final["metrics"]
        model_id = final["modelId"]
        st, models = req("GET", "/v1/models", token=token)
        mdl = next(m for m in models["models"] if m["id"] == model_id)
        assert mdl["runtime"] == "libtorch" and mdl["labels"] == ["red", "blue"], mdl
        assert mdl.get("device") == train_device, mdl

        # Model-library benchmark must route to the LibTorch plugin and run
        # real forward passes (not the ONNX benchmark provider).
        st, bm = req(
            "POST",
            f"/v1/models/{model_id}/benchmark",
            {"warmupRuns": 1, "benchmarkRuns": 3},
            token,
            timeout=120,
        )
        expected_backend = "libtorch_cuda" if gpu_ok else "libtorch_cpu"
        assert st == 200, (st, bm)
        assert bm.get("backend") == expected_backend, bm
        assert float(bm.get("fps", 0.0)) > 0.0, bm
        assert float(bm.get("p50Ms", 0.0)) > 0.0, bm
        assert float(bm.get("p99Ms", 0.0)) >= float(bm.get("p95Ms", 0.0)) >= float(bm.get("p50Ms", 0.0)), bm
        assert bm.get("inputShapes") == [[1, 3, 16, 16]], bm
        assert bm.get("outputShapes") == [[1, 2]], bm

        dag = {
            "id": "torch-infer-e2e", "name": "Torch infer",
            "nodes": [
                {"id": "src", "type": "source.test_pattern",
                 "inputs": {"width": 320, "height": 240, "target_fps": 5}},
                {"id": "cls", "type": "torch.classifier", "inputs": {"model_id": model_id}},
                {"id": "out", "type": "sink.whip_preview"},
            ],
            "edges": [{"from": "src:frame", "to": "cls:frame"},
                      {"from": "cls:frame", "to": "out:frame"}],
        }
        st, dbg = req("POST", "/v1/pipelines/torch-infer-e2e/debug-frame", {"dag": dag}, token)
        assert st == 200 and dbg.get("ok"), (st, dbg)
        assert dbg.get("finalAnnotations", {}).get("classifications"), dbg
        st, _ = req("POST", "/v1/pipelines",
                    {"id": "torch-infer-e2e", "name": "Torch infer", "dag": dag}, token)
        assert st == 201, st
        st, dep = req("POST", "/v1/deployments",
                      {"pipelineId": "torch-infer-e2e", "name": "Torch infer inst",
                       "autoStart": True}, token)
        assert st in (200, 201), (st, dep)
        found = False
        for _ in range(100):
            st, evs = req("GET",
                          f"/v1/events?eventType=inference.classification&deploymentId={dep['id']}&limit=5",
                          token=token)
            if st == 200 and evs.get("events"):
                found = True
                break
            time.sleep(0.2)
        assert found, "no inference.classification event"
        expected_backend = "libtorch_cuda" if gpu_ok else "libtorch_cpu"
        assert evs["events"][0]["source"].get("backend") == expected_backend, evs["events"][0]
        req("POST", f"/v1/deployments/{dep['id']}/stop", {}, token)
        print("TRAINING_E2E_OK", model_id, final["metrics"]["valAccuracy"], train_device,
              evs["events"][0]["source"].get("backend"))
        return 0
    finally:
        for p in reversed(procs):
            try:
                p.terminate()
            except Exception:
                pass
        for p in reversed(procs):
            try:
                p.wait(timeout=5)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        shutil.rmtree(data_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
