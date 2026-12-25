#!/usr/bin/env python3
# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0
"""End-to-end ONNX Runtime inference pack test for FrameDAG.

Starts a real FrameDAG control plane + worker, generates deterministic
test_yolo.onnx / test_cls.onnx fixtures (stdlib only), then exercises:
  * model upload + metadata + benchmark
  * model metadata injection (model_id -> ort.yolo_detect config)
  * full inference DAG debug: ONNX YOLO -> ONNX classifier -> ByteTrack ->
    polygon zone -> geometry measure -> hard-example sink, verifying Event v1
  * classifier-only and image-graph bridge debug
  * optional OpenVINO / TensorRT plugin smoke checks when those plugins exist

Run through the pack CLI:
    python3 tools/framedag_pack.py e2e example.onnx-inference \
        --platform-root ../framedag-platform --build-dir ../framedag-platform/build
or directly with FRAMEDAG_BUILD_DIR / FRAMEDAG_PLATFORM_DIR set.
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


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform-root", default="")
    ap.add_argument("--build-dir", default="")
    return ap.parse_args()


def resolve_platform(args: argparse.Namespace) -> tuple[Path, Path]:
    platform = Path(
        args.platform_root
        or os.environ.get("FRAMEDAG_PLATFORM_DIR")
        or (REPO_ROOT.parent / "framedag-platform")
    ).resolve()
    build = Path(
        args.build_dir
        or os.environ.get("FRAMEDAG_BUILD_DIR")
        or (platform / "build")
    ).resolve()
    return platform, build


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def event_source(ev: dict, field: str) -> str:
    src = ev.get("source") if isinstance(ev.get("source"), dict) else {}
    return str(src.get(field) or ev.get(f"source{field.capitalize()}" if field != "operatorType" else "operatorType") or "")


def main() -> int:
    args = parse_args()
    platform_root, build_dir = resolve_platform(args)
    cp_bin = build_dir / "services" / "control_plane" / "framedag_control_plane"
    worker_bin = build_dir / "services" / "engine_worker" / "framedag_worker"
    platform_plugin_dir = build_dir / "plugins"
    pack_build_dir = Path(
        os.environ.get("FRAMEDAG_PACK_BUILD_DIR") or (PACK_DIR / "build")
    ).resolve()
    pack_plugin_dir = pack_build_dir / "onnx" / "plugins"
    pack_plugin = pack_plugin_dir / "libframedag_plugin_ort.so"
    if not pack_plugin.exists():
        build_env = dict(os.environ)
        build_env["FRAMEDAG_PACK_DIR"] = str(PACK_DIR)
        build_env["FRAMEDAG_PLATFORM_DIR"] = str(platform_root)
        build_env["FRAMEDAG_BUILD_DIR"] = str(build_dir)
        build_env["FRAMEDAG_PACK_BUILD_DIR"] = str(pack_build_dir)
        built = subprocess.run(
            ["bash", str(PACK_DIR / "scripts" / "build_native.sh")],
            env=build_env,
            check=False,
        )
        if built.returncode != 0:
            print("ONNX_E2E_FAILED: native plugin build failed", file=sys.stderr)
            return 2
    for path in (cp_bin, worker_bin, platform_plugin_dir, pack_plugin):
        if not path.exists():
            print(
                f"ERROR: required FrameDAG build artifact missing: {path} "
                f"(platform root {platform_root}, build dir {build_dir})",
                file=sys.stderr,
            )
            return 2

    cp_port, grpc_port, worker_port = free_port(), free_port(), free_port()
    data_dir = tempfile.mkdtemp(prefix="framedag_onnx_e2e_")
    procs: list[subprocess.Popen] = []

    def req(method: str, path: str, body=None, token: str | None = None, timeout: int = 60):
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
        # Generate deterministic ONNX fixture models into the temporary dir.
        models_dir = os.path.join(data_dir, "models")
        os.makedirs(models_dir, exist_ok=True)
        gen = subprocess.run(
            [sys.executable, str(PACK_DIR / "scripts" / "gen_test_onnx.py"), models_dir],
            text=True,
            capture_output=True,
            check=False,
        )
        assert gen.returncode == 0, gen.stderr + gen.stdout
        yolo_path = os.path.join(models_dir, "test_yolo.onnx")
        cls_path = os.path.join(models_dir, "test_cls.onnx")
        assert os.path.isfile(yolo_path) and os.path.isfile(cls_path)

        cp_log = open(os.path.join(data_dir, "cp.log"), "w")
        cp = subprocess.Popen(
            [
                str(cp_bin),
                "--host", "127.0.0.1", "--port", str(cp_port),
                "--grpc-host", "127.0.0.1", "--grpc-port", str(grpc_port),
                "--data-dir", data_dir, "--admin-user", "admin",
                "--admin-password", "e2e-password-123", "--gb28181-disable",
            ],
            stdout=cp_log,
            stderr=subprocess.STDOUT,
        )
        procs.append(cp)
        ready = False
        for _ in range(100):
            try:
                if req("GET", "/health")[0] == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.1)
        assert ready, "control plane did not become healthy"

        env = dict(os.environ)
        pybin = "/opt/framedag-python/bin/python"
        if os.path.exists(pybin):
            env["FRAMEDAG_PYTHON_BIN"] = pybin
        worker_log = open(os.path.join(data_dir, "worker.log"), "w")
        worker = subprocess.Popen(
            [
                str(worker_bin),
                "--worker-id", "worker-onnx-e2e", "--ip", "127.0.0.1",
                "--port", str(worker_port),
                "--plugin-dir", str(platform_plugin_dir),
                "--plugin-dir", str(pack_plugin_dir),
                "--control", f"127.0.0.1:{grpc_port}",
            ],
            stdout=worker_log,
            stderr=subprocess.STDOUT,
            env=env,
        )
        procs.append(worker)

        token = ""
        for _ in range(120):
            st, body = req(
                "POST",
                "/v1/auth/login",
                {"username": "admin", "password": "e2e-password-123"},
            )
            if st == 200 and body.get("accessToken"):
                token = body["accessToken"]
                st2, workers = req("GET", "/v1/workers", token=token)
                if st2 == 200 and workers.get("workers"):
                    break
            time.sleep(0.25)
        assert token, "login failed"

        st, ops_body = req("GET", "/v1/operators", token=token)
        assert st == 200, (st, ops_body)
        op_types = {o.get("typeId") for o in ops_body.get("operators", [])}
        for required in ("ort.yolo_detect", "ort.classifier"):
            assert required in op_types, f"{required} missing from worker operators"

        # 1. Upload models and verify metadata/cache key.
        with open(yolo_path, "rb") as f:
            yolo_b64 = base64.b64encode(f.read()).decode()
        st, yolo_model = req(
            "POST",
            "/v1/models",
            {
                "name": "test_yolo.onnx",
                "task": "detect",
                "runtime": "onnxruntime",
                "device": "cpu",
                "precision": "fp32",
                "backendOptions": {"intra_op_num_threads": 2},
                "contentBase64": yolo_b64,
            },
            token,
        )
        assert st == 201, (st, yolo_model)
        yolo_model_id = yolo_model["id"]
        assert yolo_model.get("runtime") == "onnxruntime"
        assert yolo_model.get("device") == "cpu"
        assert yolo_model.get("precision") == "fp32"
        assert yolo_model.get("backendOptions", {}).get("intra_op_num_threads") == 2
        assert yolo_model.get("cacheKey")

        with open(cls_path, "rb") as f:
            cls_b64 = base64.b64encode(f.read()).decode()
        st, cls_model = req(
            "POST",
            "/v1/models",
            {
                "name": "test_cls.onnx",
                "task": "classify",
                "runtime": "onnxruntime",
                "device": "cpu",
                "precision": "fp32",
                "contentBase64": cls_b64,
            },
            token,
        )
        assert st == 201, (st, cls_model)
        cls_model_id = cls_model["id"]

        # 2. Benchmark ONNX Runtime model through worker RPC.
        st, bm = req(
            "POST",
            f"/v1/models/{yolo_model_id}/benchmark",
            {
                "inputWidth": 64,
                "inputHeight": 64,
                "warmupRuns": 2,
                "benchmarkRuns": 5,
            },
            token,
        )
        assert st == 200, (st, bm)
        assert float(bm.get("fps", 0.0)) > 0.0, bm
        assert bm.get("backend") == "cpu", bm
        assert float(bm.get("p99Ms", 0.0)) >= float(bm.get("p50Ms", 0.0)), bm

        def load_dag(filename: str, replacements: dict[str, str]) -> dict:
            text = (PACK_DIR / "pipelines" / filename).read_text(encoding="utf-8")
            for key, value in replacements.items():
                text = text.replace(key, value)
            dag = json.loads(text)
            dag.pop("id", None)
            dag.pop("name", None)
            return dag

        def debug(path_id: str, dag: dict) -> dict:
            st, rep = req(
                "POST",
                f"/v1/pipelines/{path_id}/debug-frame",
                {"dag": dag},
                token,
                timeout=120,
            )
            assert st == 200 and rep.get("ok"), (st, rep)
            return rep

        # 3. Model metadata injection: node references model_id only.
        meta_dag = load_dag(
            "model_metadata_injection.json",
            {"__YOLO_MODEL_ID__": yolo_model_id},
        )
        meta_rep = debug("onnx-model-metadata-injection", meta_dag)
        meta_ann = meta_rep.get("finalAnnotations", {})
        assert meta_ann.get("detections"), meta_ann
        meta_evs = meta_rep.get("events", [])
        assert any(
            ev.get("eventType") == "inference.detection"
            and event_source(ev, "operatorType") == "ort.yolo_detect"
            for ev in meta_evs
        ), meta_evs

        # 4. Full inference DAG: ONNX -> tracking -> zone -> measure -> hard example.
        full_dag = load_dag(
            "full_inference_dag.json",
            {"__YOLO_MODEL__": yolo_path, "__CLS_MODEL__": cls_path},
        )
        full_rep = debug("onnx-full-inference-e2e", full_dag)
        assert len(full_rep.get("nodes", [])) >= 8, full_rep.get("nodes")
        ann = full_rep.get("finalAnnotations", {})
        assert len(ann.get("detections", [])) >= 2, ann
        assert len(ann.get("measurements", [])) >= 1, ann
        assert len(ann.get("events", [])) >= 1, ann
        assert any(d.get("track_id", -1) > 0 for d in ann.get("detections", [])), ann
        assert ann.get("hard_example") is True, ann

        events = full_rep.get("events", [])
        assert events, "debug-frame returned no events"
        saw_detection = saw_classification = saw_measurement = saw_zone = saw_quality = False
        for ev in events:
            etype = ev.get("eventType", "")
            if etype == "inference.detection":
                saw_detection = True
                assert ev.get("nodeId") == "yolo", ev
                assert event_source(ev, "operatorType") == "ort.yolo_detect", ev
                assert event_source(ev, "runtime") == "onnxruntime", ev
                assert int(ev.get("objectCount", 0)) >= 2, ev
                payload = ev.get("payload", {})
                assert "detections" in payload and "labels" in payload, payload
            elif etype == "inference.classification":
                saw_classification = True
                assert ev.get("nodeId") == "cls", ev
                assert event_source(ev, "operatorType") == "ort.classifier", ev
                assert event_source(ev, "runtime") == "onnxruntime", ev
            elif etype == "algorithm.measurement":
                saw_measurement = True
                assert ev.get("nodeId") in ("contour", "measure"), ev
                assert "measurements" in ev.get("payload", {}), ev
            elif etype == "rule.zone_intrusion":
                saw_zone = True
                assert ev.get("nodeId") == "zone", ev
            elif etype == "quality.judgement":
                saw_quality = True
                assert ev.get("severity") == "critical", ev
        assert saw_detection and saw_classification and saw_measurement and saw_zone and saw_quality, (
            saw_detection, saw_classification, saw_measurement, saw_zone, saw_quality
        )

        # 5. Classifier-only DAG.
        cls_dag = load_dag("classifier_only.json", {"__CLS_MODEL__": cls_path})
        cls_rep = debug("onnx-classifier-e2e", cls_dag)
        cls_ann = cls_rep.get("finalAnnotations", {})
        assert len(cls_ann.get("classifications", [])) >= 1, cls_ann
        assert cls_ann["classifications"][0].get("score", 0.0) > 0.0, cls_ann
        assert any(
            ev.get("eventType") == "inference.classification"
            and event_source(ev, "operatorType") == "ort.classifier"
            for ev in cls_rep.get("events", [])
        ), cls_rep.get("events", [])

        # 6. Image graph node followed by ONNX inference plugin.
        img_dag = load_dag("image_graph_onnx.json", {"__YOLO_MODEL__": yolo_path})
        img_rep = debug("onnx-image-graph-bridge", img_dag)
        img_ann = img_rep.get("finalAnnotations", {})
        assert img_ann.get("detections"), img_ann
        yolo_node = next((n for n in img_rep.get("nodes", []) if n.get("nodeId") == "yolo"), None)
        assert yolo_node is not None, img_rep.get("nodes")
        assert yolo_node.get("error", "") == "", yolo_node

        # 7. Optional native backend smoke checks when plugins are built.
        checked_optional = []
        for prefix, extra in (
            ("ov", {"device": "cpu", "precision": "fp32"}),
            ("trt", {"precision": "fp32", "workspace_mb": 256, "device_id": 0}),
        ):
            if f"{prefix}.yolo_detect" not in op_types:
                continue
            dag = {
                "execution_mode": "strict_deterministic",
                "nodes": [
                    {"id": "src", "type": "source.test_pattern", "inputs": {}},
                    {
                        "id": "yolo",
                        "type": f"{prefix}.yolo_detect",
                        "inputs": {
                            "model_path": yolo_path,
                            "input_width": 64,
                            "input_height": 64,
                            "conf": 0.25,
                            "labels": ["ok_part", "defect"],
                            **extra,
                        },
                    },
                ],
                "edges": [{"from": "src:frame", "to": "yolo:frame"}],
            }
            rep = debug(f"onnx-{prefix}-optional", dag)
            assert rep.get("finalAnnotations", {}).get("detections"), rep
            checked_optional.append(prefix)

        print(
            "ONNX_E2E_OK",
            f"yolo_model={yolo_model_id}",
            f"cls_model={cls_model_id}",
            f"benchmark_fps={bm.get('fps'):.2f}",
            f"optional={','.join(checked_optional) or 'none'}",
        )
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
    except AssertionError as exc:
        print(f"ONNX_E2E_FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
