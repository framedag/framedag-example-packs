#!/usr/bin/env python3
# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0
"""Validate and register FrameDAG example packs (framedag.pack.v1).

Usage (from the repository root):

    python3 tools/framedag_pack.py list [--json]
    python3 tools/framedag_pack.py validate [PACK ...]
    python3 tools/framedag_pack.py register [PACK ...] \
        --url http://127.0.0.1:4000 --token "$FRAMEDAG_TOKEN" [--dry-run]
    python3 tools/framedag_pack.py e2e [PACK ...] \
        [--platform-root ../framedag-platform] [--build-dir ../framedag-platform/build]

A pack is a directory under ``packs/`` containing ``framedag-pack.json``.
The tool uses only the Python standard library. ``register`` uploads each
operator entry to the FrameDAG control plane custom-operator registry
(``POST /v1/custom-operators``), where it is stored as a single Python source
for Phase-1 compatibility; packs are not executed during validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
PACK_SCHEMA = "framedag.pack.v1"
ALLOWED_PACK_SCHEMAS = {"framedag.pack", "framedag.pack.v1"}
MODELS_SCHEMA = "framedag.pack.models.v1"
MAX_PLATFORM_SOURCE_BYTES = 512 * 1024
FORBIDDEN_WEIGHT_SUFFIXES = {".safetensors", ".pt", ".pth", ".ckpt", ".onnx", ".gguf"}

PACK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
OPERATOR_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")
SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?$")
SPDX_EXPR_RE = re.compile(r"^[A-Za-z0-9.+-]+(?: (?:OR|AND|WITH) [A-Za-z0-9.+-]+)*$")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

PACK_KEYS = {
    "schema", "id", "name", "version", "description", "license", "notices",
    "usageRestrictions", "requires", "runtimeEnv", "recipes", "exporters",
    "evaluators", "templates", "operators", "python", "assets", "docs",
    "examples", "tests", "build", "trainer",
}
OPERATOR_KEYS = {
    "id", "entry", "name", "description", "defaults", "capabilities", "paramsSchema",
    "builtin", "native", "optional", "modelBinding", "implementations", "task", "category",
    "inputs", "outputs", "params",
}
MODEL_BINDING_KEYS = {"runtime", "framework", "format", "defaultDevice", "defaultPrecision", "inputs"}
TRAINER_KEYS = {"runtime", "framework", "protocol", "binary", "description"}
TEST_KEYS = {"name", "kind", "path", "description", "requires"}
BUILD_KEYS = {"script", "description", "outputs"}
DEFAULTS_KEYS = {"timeout_ms", "max_inputs", "state_key"}
MODEL_KEYS = {
    "id", "name", "uri", "license", "required", "revision", "sha256",
    "nonCommercial", "usageRestriction", "notes",
}


class PackError(Exception):
    pass


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_pack_path(pack_dir: Path, rel: Any, *, must_exist: bool = True) -> Path:
    if not isinstance(rel, str) or not rel.strip():
        raise PackError("path must be a non-empty string")
    p = Path(rel)
    if p.is_absolute():
        raise PackError(f"path must be relative to pack dir: {rel}")
    full = (pack_dir / p).resolve()
    try:
        full.relative_to(pack_dir.resolve())
    except ValueError as exc:
        raise PackError(f"path escapes pack dir: {rel}") from exc
    if must_exist and not full.exists():
        raise PackError(f"referenced path does not exist: {rel}")
    return full


def _resolve_repo_path(repo_root: Path, rel: Any) -> Path:
    if not isinstance(rel, str) or not rel.strip():
        raise PackError("path must be a non-empty string")
    p = Path(rel)
    if p.is_absolute():
        raise PackError(f"path must be relative to repository root: {rel}")
    full = (repo_root / p).resolve()
    try:
        full.relative_to(repo_root.resolve())
    except ValueError as exc:
        raise PackError(f"path escapes repository root: {rel}") from exc
    if not full.is_file():
        raise PackError(f"referenced path does not exist: {rel}")
    return full


def _check_string(obj: Dict[str, Any], key: str, *, required: bool = True) -> List[str]:
    if key not in obj:
        return [f"missing required field '{key}'"] if required else []
    if not isinstance(obj[key], str) or not obj[key].strip():
        return [f"field '{key}' must be a non-empty string"]
    return []


def _iter_repo_weight_files(root: Path) -> Iterable[Path]:
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if any(part in {".git", "__pycache__", "node_modules"} for part in p.parts):
            continue
        if p.suffix.lower() in FORBIDDEN_WEIGHT_SUFFIXES:
            yield p


def _verify_checksums_file(checksums_path: Path) -> List[str]:
    errors: List[str] = []
    base = checksums_path.parent
    try:
        lines = checksums_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return [f"cannot read checksums {checksums_path}: {exc}"]
    for lineno, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or not re.match(r"^[0-9a-fA-F]{64}$", parts[0]):
            errors.append(f"checksums line {lineno}: expected '<sha256> <file>'")
            continue
        expected, rel = parts[0].lower(), parts[1].strip()
        target = (base / rel).resolve()
        try:
            target.relative_to(base.resolve())
        except ValueError:
            errors.append(f"checksums line {lineno}: path escapes directory: {rel}")
            continue
        if not target.is_file():
            errors.append(f"checksums line {lineno}: missing file {rel}")
            continue
        h = hashlib.sha256()
        with open(target, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        actual = h.hexdigest()
        if actual != expected:
            errors.append(f"checksums mismatch {rel}: expected {expected}, got {actual}")
    return errors


def _validate_models_json(path: Path) -> List[str]:
    errors: List[str] = []
    try:
        data = _load_json(path)
    except Exception as exc:  # noqa: BLE001
        return [f"invalid JSON in {path}: {exc}"]
    if not isinstance(data, dict):
        return [f"{path}: expected an object"]
    if data.get("schema") != MODELS_SCHEMA:
        errors.append(f"{path}: schema must be '{MODELS_SCHEMA}'")
    models = data.get("models")
    if not isinstance(models, list) or not models:
        errors.append(f"{path}: 'models' must be a non-empty array")
        return errors
    for idx, item in enumerate(models):
        if not isinstance(item, dict):
            errors.append(f"{path}: models[{idx}] must be an object")
            continue
        extra = sorted(set(item) - MODEL_KEYS)
        if extra:
            errors.append(f"{path}: models[{idx}] unknown keys: {', '.join(extra)}")
        for key in ("id", "uri", "license"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                errors.append(f"{path}: models[{idx}].{key} must be a non-empty string")
        for key in ("required", "nonCommercial"):
            if key in item and not isinstance(item[key], bool):
                errors.append(f"{path}: models[{idx}].{key} must be boolean")
        for key in ("revision", "usageRestriction", "notes", "name"):
            if key in item and (not isinstance(item[key], str) or not item[key].strip()):
                errors.append(f"{path}: models[{idx}].{key} must be a non-empty string")
        if "sha256" in item and (
            not isinstance(item["sha256"], str) or not SHA256_RE.match(item["sha256"])
        ):
            errors.append(f"{path}: models[{idx}].sha256 must be a 64-char hex digest")
    return errors


def validate_pack(pack_dir: Path) -> Tuple[List[str], Dict[str, Any]]:
    errors: List[str] = []
    manifest_path = pack_dir / "framedag-pack.json"
    if not manifest_path.is_file():
        return [f"{pack_dir}: missing framedag-pack.json"], {}
    try:
        manifest = _load_json(manifest_path)
    except Exception as exc:  # noqa: BLE001
        return [f"{pack_dir}: invalid manifest JSON: {exc}"], {}
    if not isinstance(manifest, dict):
        return [f"{pack_dir}: manifest must be a JSON object"], {}

    extra_top = sorted(set(manifest) - PACK_KEYS)
    if extra_top:
        errors.append(f"unknown top-level manifest keys: {', '.join(extra_top)}")
    for key in ("schema", "id", "name", "version", "description", "license"):
        errors.extend(_check_string(manifest, key))
    if manifest.get("schema") not in ALLOWED_PACK_SCHEMAS:
        errors.append(f"schema must be one of {sorted(ALLOWED_PACK_SCHEMAS)}")
    pid = manifest.get("id", "")
    if isinstance(pid, str) and not PACK_ID_RE.match(pid):
        errors.append(f"invalid pack id '{pid}' (lower-case letters/digits/._-, 2..64 chars)")
    ver = manifest.get("version", "")
    if isinstance(ver, str) and not SEMVER_RE.match(ver):
        errors.append(f"invalid semantic version '{ver}'")
    lic = manifest.get("license")
    if isinstance(lic, str) and lic.strip() and not SPDX_EXPR_RE.match(lic.strip()):
        errors.append(f"license must be an SPDX license expression: '{lic}'")
    if "notices" in manifest:
        errors.extend(_check_string(manifest, "notices"))
        if isinstance(manifest.get("notices"), str):
            pack_repo_root = (
                pack_dir.resolve().parents[1]
                if pack_dir.parent.name == "packs"
                else pack_dir.resolve()
            )
            try:
                _resolve_repo_path(pack_repo_root, manifest["notices"])
            except PackError as exc:
                errors.append(f"notices: {exc}")
    if "usageRestrictions" in manifest:
        restrictions = manifest.get("usageRestrictions")
        if (
            not isinstance(restrictions, list)
            or not restrictions
            or not all(isinstance(x, str) and x.strip() for x in restrictions)
            or len(set(restrictions)) != len(restrictions)
        ):
            errors.append("usageRestrictions must be a unique non-empty string array")

    requires = manifest.get("requires")
    if not isinstance(requires, dict):
        errors.append("'requires' must be an object with framedag/sdk/python")
    else:
        extra = sorted(set(requires) - {"framedag", "sdk", "python"})
        if extra:
            errors.append(f"unknown requires keys: {', '.join(extra)}")
        for key in ("framedag", "sdk", "python"):
            errors.extend(_check_string(requires, key))

    operators = manifest.get("operators")
    if not isinstance(operators, list) or not operators:
        errors.append("'operators' must be a non-empty array")
        operators = []
    seen_ops: set[str] = set()
    for idx, op in enumerate(operators):
        if not isinstance(op, dict):
            errors.append(f"operators[{idx}] must be an object")
            continue
        extra = sorted(set(op) - OPERATOR_KEYS)
        if extra:
            errors.append(f"operators[{idx}] unknown keys: {', '.join(extra)}")
        op_id = op.get("id", "")
        if not isinstance(op_id, str) or not OPERATOR_ID_RE.match(op_id):
            errors.append(f"operators[{idx}].id invalid: '{op_id}'")
        elif op_id in seen_ops:
            errors.append(f"duplicate operator id in manifest: {op_id}")
        else:
            seen_ops.add(op_id)
        errors.extend(_check_string(op, "description"))
        errors.extend(_check_string(op, "category", required=False))
        builtin = op.get("builtin", False)
        if not isinstance(builtin, bool):
            errors.append(f"operator {op_id}: builtin must be boolean")
            builtin = False
        native = op.get("native", False)
        if not isinstance(native, bool):
            errors.append(f"operator {op_id}: native must be boolean")
            native = False
        if builtin and native:
            errors.append(f"operator {op_id}: set only one of builtin or native")
        if "optional" in op and not isinstance(op["optional"], bool):
            errors.append(f"operator {op_id}: optional must be boolean")
        entry = op.get("entry")
        if builtin or native:
            if entry is not None:
                errors.append(f"operator {op_id}: native/builtin operator must not declare entry")
        elif not isinstance(entry, str) or not entry:
            errors.append(
                f"operator {op_id}: missing 'entry' (or set native: true / builtin: true)"
            )
        else:
            entry_file = entry
            if ":" in entry:
                entry_file, entry_symbol = entry.split(":", 1)
                entry_file = entry_file.strip()
                entry_symbol = entry_symbol.strip()
                if not entry_symbol or not entry_symbol.isidentifier():
                    errors.append(
                        f"operator {op_id}: invalid entry symbol '{entry_symbol}' in '{entry}'"
                    )
            try:
                entry_path = _safe_pack_path(pack_dir, entry_file)
                if entry_path.suffix != ".py":
                    errors.append(f"operator {op_id}: entry must be a .py file: {entry}")
                elif entry_path.stat().st_size > MAX_PLATFORM_SOURCE_BYTES:
                    errors.append(
                        f"operator {op_id}: entry {entry} is {entry_path.stat().st_size} bytes, "
                        f"exceeds registry single-source limit {MAX_PLATFORM_SOURCE_BYTES}"
                    )
            except PackError as exc:
                errors.append(f"operator {op_id}: {exc}")
        defaults = op.get("defaults")
        if defaults is not None:
            if not isinstance(defaults, dict):
                errors.append(f"operator {op_id}: defaults must be an object")
            else:
                extra = sorted(set(defaults) - DEFAULTS_KEYS)
                if extra:
                    errors.append(f"operator {op_id}: unknown defaults keys: {', '.join(extra)}")
                if "timeout_ms" in defaults and (
                    not isinstance(defaults["timeout_ms"], int)
                    or not 50 <= defaults["timeout_ms"] <= 300000
                ):
                    errors.append(f"operator {op_id}: defaults.timeout_ms must be 50..300000")
                if "max_inputs" in defaults and (
                    not isinstance(defaults["max_inputs"], int)
                    or not 1 <= defaults["max_inputs"] <= 16
                ):
                    errors.append(f"operator {op_id}: defaults.max_inputs must be 1..16")
                if "state_key" in defaults and not isinstance(defaults["state_key"], str):
                    errors.append(f"operator {op_id}: defaults.state_key must be a string")
        caps = op.get("capabilities")
        if caps is not None and (
            not isinstance(caps, list)
            or not all(isinstance(c, str) and c for c in caps)
            or len(set(caps)) != len(caps)
        ):
            errors.append(f"operator {op_id}: capabilities must be a unique string array")
        if "paramsSchema" in op:
            try:
                _safe_pack_path(pack_dir, op["paramsSchema"])
            except PackError as exc:
                errors.append(f"operator {op_id}.paramsSchema: {exc}")
        binding = op.get("modelBinding")
        if binding is not None:
            if not isinstance(binding, dict):
                errors.append(f"operator {op_id}: modelBinding must be an object")
            else:
                extra = sorted(set(binding) - MODEL_BINDING_KEYS)
                if extra:
                    errors.append(
                        f"operator {op_id}: unknown modelBinding keys: {', '.join(extra)}"
                    )
                for key in ("runtime", "framework"):
                    errors.extend(
                        f"operator {op_id}: modelBinding.{e}"
                        for e in _check_string(binding, key)
                    )
                for key in ("format", "defaultDevice", "defaultPrecision"):
                    if key in binding:
                        errors.extend(
                            f"operator {op_id}: modelBinding.{e}"
                            for e in _check_string(binding, key)
                        )
                inputs = binding.get("inputs")
                if not isinstance(inputs, dict) or not inputs:
                    errors.append(
                        f"operator {op_id}: modelBinding.inputs must be a non-empty object"
                    )
                else:
                    for input_name, expr in inputs.items():
                        if not isinstance(input_name, str) or not input_name.strip():
                            errors.append(
                                f"operator {op_id}: modelBinding input name must be non-empty"
                            )
                        if not isinstance(expr, str) or not expr.strip():
                            errors.append(
                                f"operator {op_id}: modelBinding.inputs.{input_name} must be a non-empty string"
                            )
        impls = op.get("implementations")
        if impls is not None:
            if not isinstance(impls, list):
                errors.append(f"operator {op_id}: implementations must be an array")
            else:
                for i_idx, impl in enumerate(impls):
                    if not isinstance(impl, dict):
                        errors.append(f"operator {op_id}: implementations[{i_idx}] must be an object")
                        continue
                    errors.extend(
                        f"operator {op_id}: implementations[{i_idx}].{e}"
                        for e in _check_string(impl, "backend")
                    )
                    kind = impl.get("kind")
                    if kind not in ("native_plugin", "python"):
                        errors.append(
                            f"operator {op_id}: implementations[{i_idx}].kind must be 'native_plugin' or 'python'"
                        )
                    if kind == "python" and isinstance(impl.get("entry"), str):
                        ifile = impl["entry"].split(":", 1)[0].strip()
                        try:
                            ipath = _safe_pack_path(pack_dir, ifile)
                            if ipath.suffix != ".py":
                                errors.append(
                                    f"operator {op_id}: implementations[{i_idx}].entry must be a .py file"
                                )
                        except PackError as exc:
                            errors.append(f"operator {op_id}: implementations[{i_idx}].entry: {exc}")

    python = manifest.get("python")
    if python is not None:
        if not isinstance(python, dict):
            errors.append("'python' must be an object")
        else:
            extra = sorted(set(python) - {"requirements"})
            if extra:
                errors.append(f"unknown python keys: {', '.join(extra)}")
            if "requirements" in python:
                try:
                    path = _safe_pack_path(pack_dir, python["requirements"])
                    if not path.is_file():
                        errors.append(f"requirements path is not a file: {python['requirements']}")
                except PackError as exc:
                    errors.append(f"python.requirements: {exc}")

    assets = manifest.get("assets")
    if assets is not None:
        if not isinstance(assets, dict):
            errors.append("'assets' must be an object")
        else:
            extra = sorted(set(assets) - {"models", "checksums"})
            if extra:
                errors.append(f"unknown assets keys: {', '.join(extra)}")
            if "models" in assets:
                try:
                    models_path = _safe_pack_path(pack_dir, assets["models"])
                    errors.extend(_validate_models_json(models_path))
                except PackError as exc:
                    errors.append(f"assets.models: {exc}")
            if "checksums" in assets:
                try:
                    checks_path = _safe_pack_path(pack_dir, assets["checksums"])
                    errors.extend(_verify_checksums_file(checks_path))
                except PackError as exc:
                    errors.append(f"assets.checksums: {exc}")

    for section in ("docs", "examples"):
        items = manifest.get(section)
        if items is None:
            continue
        if not isinstance(items, list):
            errors.append(f"'{section}' must be an array")
            continue
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                errors.append(f"{section}[{idx}] must be an object")
                continue
            extra = sorted(set(item) - {"name", "path"})
            if extra:
                errors.append(f"{section}[{idx}] unknown keys: {', '.join(extra)}")
            for key in ("name", "path"):
                errors.extend(_check_string(item, key))
            if isinstance(item.get("path"), str):
                try:
                    _safe_pack_path(pack_dir, item["path"])
                except PackError as exc:
                    errors.append(f"{section}[{idx}].path: {exc}")

    tests = manifest.get("tests")
    if tests is not None:
        if not isinstance(tests, list):
            errors.append("'tests' must be an array")
        else:
            seen_tests: set[str] = set()
            for idx, item in enumerate(tests):
                if not isinstance(item, dict):
                    errors.append(f"tests[{idx}] must be an object")
                    continue
                extra = sorted(set(item) - TEST_KEYS)
                if extra:
                    errors.append(f"tests[{idx}] unknown keys: {', '.join(extra)}")
                for key in ("name", "path"):
                    errors.extend(_check_string(item, key))
                if isinstance(item.get("name"), str):
                    if item["name"] in seen_tests:
                        errors.append(f"duplicate test name: {item['name']}")
                    seen_tests.add(item["name"])
                kind = item.get("kind", "e2e")
                if kind not in ("e2e", "manual"):
                    errors.append(f"tests[{idx}].kind must be 'e2e' or 'manual'")
                req = item.get("requires")
                if req is not None and (
                    not isinstance(req, list)
                    or not all(isinstance(x, str) and x for x in req)
                    or len(set(req)) != len(req)
                ):
                    errors.append(f"tests[{idx}].requires must be a unique string array")
                if isinstance(item.get("path"), str):
                    try:
                        test_path = _safe_pack_path(pack_dir, item["path"])
                        if not test_path.is_file():
                            errors.append(f"tests[{idx}].path is not a file: {item['path']}")
                        elif kind == "e2e" and test_path.suffix != ".py":
                            errors.append(f"tests[{idx}]: e2e test must be a .py file: {item['path']}")
                    except PackError as exc:
                        errors.append(f"tests[{idx}].path: {exc}")

    trainer = manifest.get("trainer")
    if trainer is not None:
        if not isinstance(trainer, dict):
            errors.append("'trainer' must be an object")
        else:
            extra = sorted(set(trainer) - TRAINER_KEYS)
            if extra:
                errors.append(f"unknown trainer keys: {', '.join(extra)}")
            for key in ("runtime", "binary"):
                errors.extend(f"trainer.{e}" for e in _check_string(trainer, key))
            for key in ("framework", "protocol", "description"):
                if key in trainer:
                    errors.extend(f"trainer.{e}" for e in _check_string(trainer, key))
            if isinstance(trainer.get("binary"), str):
                try:
                    _safe_pack_path(pack_dir, "build/" + trainer["binary"], must_exist=False)
                except PackError as exc:
                    errors.append(f"trainer.binary: {exc}")

    build = manifest.get("build")
    if build is not None:
        if not isinstance(build, dict):
            errors.append("'build' must be an object")
        else:
            extra = sorted(set(build) - BUILD_KEYS)
            if extra:
                errors.append(f"unknown build keys: {', '.join(extra)}")
            errors.extend(_check_string(build, "script"))
            if "description" in build:
                errors.extend(_check_string(build, "description"))
            if isinstance(build.get("script"), str):
                try:
                    script = _safe_pack_path(pack_dir, build["script"])
                    if not script.is_file():
                        errors.append(f"build.script is not a file: {build['script']}")
                except PackError as exc:
                    errors.append(f"build.script: {exc}")
            outputs = build.get("outputs")
            if outputs is not None:
                if (
                    not isinstance(outputs, list)
                    or not all(isinstance(x, str) and x.strip() for x in outputs)
                    or len(set(outputs)) != len(outputs)
                ):
                    errors.append("build.outputs must be a unique non-empty string array")
                else:
                    for out in outputs:
                        try:
                            _safe_pack_path(pack_dir, out, must_exist=False)
                        except PackError as exc:
                            errors.append(f"build.outputs: {exc}")

    runtime_env = manifest.get("runtimeEnv")
    if runtime_env is not None:
        if not isinstance(runtime_env, dict):
            errors.append("'runtimeEnv' must be an object")
        else:
            py_env = runtime_env.get("python")
            if isinstance(py_env, dict):
                for key in ("requirements", "lockfile"):
                    if key in py_env:
                        try:
                            p = _safe_pack_path(pack_dir, py_env[key])
                            if not p.is_file():
                                errors.append(f"runtimeEnv.python.{key} is not a file: {py_env[key]}")
                        except PackError as exc:
                            errors.append(f"runtimeEnv.python.{key}: {exc}")

    for section in ("recipes", "exporters", "templates"):
        items = manifest.get(section)
        if items is None:
            continue
        if not isinstance(items, list):
            errors.append(f"'{section}' must be an array")
            continue
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                errors.append(f"{section}[{idx}] must be an object")
                continue
            if section in ("recipes", "exporters") and isinstance(item.get("entry"), str):
                file_part = item["entry"].split(":", 1)[0].strip()
                try:
                    p = _safe_pack_path(pack_dir, file_part)
                    if not p.is_file():
                        errors.append(f"{section}[{idx}].entry is not a file: {file_part}")
                except PackError as exc:
                    errors.append(f"{section}[{idx}].entry: {exc}")
            if section == "templates" and isinstance(item.get("path"), str):
                try:
                    p = _safe_pack_path(pack_dir, item["path"])
                    if not p.is_file():
                        errors.append(f"{section}[{idx}].path is not a file: {item['path']}")
                except PackError as exc:
                    errors.append(f"{section}[{idx}].path: {exc}")

    # Model weights/checkpoints must never be committed inside a pack.
    for p in _iter_repo_weight_files(pack_dir):
        errors.append(f"model weight file must not be committed: {p.relative_to(pack_dir)}")
    return errors, manifest


def discover_pack_dirs(repo_root: Path) -> List[Path]:
    packs_dir = repo_root / "packs"
    if not packs_dir.is_dir():
        return []
    return sorted(p for p in packs_dir.iterdir() if p.is_dir() and not p.name.startswith("."))


def select_packs(repo_root: Path, refs: List[str]) -> List[Path]:
    all_dirs = discover_pack_dirs(repo_root)
    manifests: Dict[Path, Dict[str, Any]] = {}
    for d in all_dirs:
        m = d / "framedag-pack.json"
        if m.is_file():
            try:
                data = _load_json(m)
                if isinstance(data, dict):
                    manifests[d] = data
            except Exception:  # noqa: BLE001
                pass
    if not refs:
        return all_dirs
    selected: List[Path] = []
    for ref in refs:
        candidate = Path(ref)
        if candidate.is_dir() and (candidate / "framedag-pack.json").is_file():
            selected.append(candidate.resolve())
            continue
        matches = [
            d for d, m in manifests.items() if m.get("id") == ref or d.name == ref
        ]
        if not matches:
            raise PackError(f"unknown pack: {ref}")
        if len(matches) > 1:
            raise PackError(f"ambiguous pack reference: {ref}")
        selected.append(matches[0])
    # Preserve order, remove duplicates.
    out: List[Path] = []
    seen: set[Path] = set()
    for d in selected:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def validate_repo(
    repo_root: Path, refs: Optional[List[str]] = None
) -> Tuple[List[str], List[Tuple[Path, Dict[str, Any]]]]:
    errors: List[str] = []
    all_dirs = discover_pack_dirs(repo_root)
    if not all_dirs:
        errors.append(f"no packs found under {repo_root / 'packs'}")
    # Enforce weight policy at repository level too.
    for p in _iter_repo_weight_files(repo_root):
        errors.append(f"model weight file must not be committed: {p.relative_to(repo_root)}")
    try:
        selected = select_packs(repo_root, refs or [])
    except PackError as exc:
        return errors + [str(exc)], []
    loaded: List[Tuple[Path, Dict[str, Any]]] = []
    for d in all_dirs:
        e, m = validate_pack(d)
        errors.extend(f"{d.name}: {x}" for x in e)
        if m:
            loaded.append((d, m))
        if d not in selected and not m:
            errors.append(f"{d.name}: invalid/missing manifest")
    # Global id uniqueness.
    pack_ids: Dict[str, Path] = {}
    op_owners: Dict[str, Path] = {}
    for d, m in loaded:
        pid = m.get("id")
        if isinstance(pid, str):
            if pid in pack_ids:
                errors.append(f"duplicate pack id '{pid}' in {d.name} and {pack_ids[pid].name}")
            pack_ids[pid] = d
        ops = m.get("operators") or []
        if isinstance(ops, list):
            for op in ops:
                if not isinstance(op, dict):
                    continue
                oid = op.get("id")
                if not isinstance(oid, str):
                    continue
                if oid in op_owners and op_owners[oid].resolve() != d.resolve():
                    errors.append(
                        f"duplicate operator id '{oid}' in {d.name} and {op_owners[oid].name}"
                    )
                else:
                    op_owners[oid] = d
    selected_loaded = [(d, m) for d, m in loaded if d.resolve() in {s.resolve() for s in selected}]
    return errors, selected_loaded


def cmd_list(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    errors, loaded = validate_repo(root, [])
    if args.json:
        out = [
            {
                "id": m.get("id"),
                "version": m.get("version"),
                "name": m.get("name"),
                "license": m.get("license"),
                "notices": m.get("notices"),
                "usageRestrictions": m.get("usageRestrictions") or [],
                "path": str(d.relative_to(root)),
                "operators": [
                    {"id": op.get("id"), "entry": op.get("entry")}
                    for op in (m.get("operators") or [])
                    if isinstance(op, dict)
                ],
            }
            for d, m in loaded
        ]
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        for d, m in loaded:
            ops = ", ".join(
                str(op.get("id")) for op in (m.get("operators") or []) if isinstance(op, dict)
            )
            print(
                f"{m.get('id', '?'):<22} {m.get('version', '?'):<8} "
                f"{d.relative_to(root)!s:<20} {ops}"
            )
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    errors, loaded = validate_repo(root, args.packs)
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        print(f"validation FAILED ({len(errors)} error(s))", file=sys.stderr)
        return 1
    for d, m in loaded:
        ops = len(m.get("operators") or [])
        print(f"OK {m.get('id')} ({m.get('version')}) {d.relative_to(root)} operators={ops}")
    print(f"validation passed: {len(loaded)} pack(s)")
    return 0


def _register_payload(pack_dir: Path, manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    payloads: List[Dict[str, Any]] = []
    for op in manifest.get("operators") or []:
        if op.get("builtin") or op.get("native"):
            continue
        entry_file = op["entry"].split(":", 1)[0].strip()
        entry = _safe_pack_path(pack_dir, entry_file)
        source = entry.read_text(encoding="utf-8")
        if len(source.encode("utf-8")) > MAX_PLATFORM_SOURCE_BYTES:
            raise PackError(
                f"operator {op['id']}: source exceeds registry limit "
                f"({MAX_PLATFORM_SOURCE_BYTES} bytes)"
            )
        payloads.append(
            {
                "id": op["id"],
                "name": op.get("name") or op["id"],
                "description": op.get("description") or manifest.get("description", ""),
                "source": source,
            }
        )
    return payloads


def cmd_register(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    errors, loaded = validate_repo(root, args.packs)
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if not loaded:
        print("no packs selected", file=sys.stderr)
        return 1
    token = args.token or os.environ.get("FRAMEDAG_TOKEN") or ""
    api_key = args.api_key or os.environ.get("FRAMEDAG_API_KEY") or ""
    token = token or api_key
    if not args.dry_run and not token:
        print(
            "ERROR: registration requires --token/--api-key or FRAMEDAG_TOKEN/FRAMEDAG_API_KEY",
            file=sys.stderr,
        )
        return 1
    url = args.url.rstrip("/")
    total = 0
    for pack_dir, manifest in loaded:
        notices = manifest.get("notices")
        if isinstance(notices, str) and notices.strip():
            print(f"[notices] {pack_dir.name}: see {notices}", file=sys.stderr)
        for restriction in manifest.get("usageRestrictions") or []:
            if isinstance(restriction, str):
                print(f"[usage-restriction] {pack_dir.name}: {restriction}", file=sys.stderr)
        try:
            payloads = _register_payload(pack_dir, manifest)
        except PackError as exc:
            print(f"ERROR: {pack_dir.name}: {exc}", file=sys.stderr)
            return 1
        for payload in payloads:
            total += 1
            if args.dry_run:
                print(
                    f"[dry-run] POST {url}/v1/custom-operators "
                    f"id={payload['id']} source_bytes={len(payload['source'].encode('utf-8'))}"
                )
                continue
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{url}/v1/custom-operators",
                data=body,
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {token}",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = resp.read().decode("utf-8", errors="replace")
                    if resp.status < 200 or resp.status >= 300:
                        raise PackError(f"HTTP {resp.status}: {data[:300]}")
                    print(f"[register] {payload['id']} -> HTTP {resp.status}")
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
                print(
                    f"ERROR: registering {payload['id']} failed: HTTP {exc.code} {detail}",
                    file=sys.stderr,
                )
                return 1
            except Exception as exc:  # noqa: BLE001
                print(f"ERROR: registering {payload['id']} failed: {exc}", file=sys.stderr)
                return 1
    print(f"registered {len(loaded)} pack(s), {total} operator(s)" + (" (dry-run)" if args.dry_run else ""))
    return 0


def _build_pack(pack_dir: Path, manifest: Dict[str, Any], env: Dict[str, str]) -> int:
    import subprocess

    build = manifest.get("build")
    if not isinstance(build, dict):
        return 0
    script = _safe_pack_path(pack_dir, build["script"])
    child_env = dict(env)
    child_env["FRAMEDAG_PACK_DIR"] = str(pack_dir)
    child_env["FRAMEDAG_PACK_ID"] = str(manifest.get("id", ""))
    pack_build_dir = Path(
        child_env.get("FRAMEDAG_PACK_BUILD_DIR") or (pack_dir / "build")
    )
    child_env["FRAMEDAG_PACK_BUILD_DIR"] = str(pack_build_dir)
    pack_build_dir.mkdir(parents=True, exist_ok=True)
    if script.suffix == ".py":
        cmd = [sys.executable, str(script)]
    elif script.suffix == ".sh":
        cmd = ["bash", str(script)]
    else:
        cmd = [str(script)]
    print(f"[build] {manifest.get('id', pack_dir.name)} -> {script.relative_to(pack_dir)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(pack_dir), env=child_env, check=False)
    if proc.returncode != 0:
        print(
            f"[build] FAIL {manifest.get('id', pack_dir.name)} (exit {proc.returncode})",
            file=sys.stderr,
        )
    return proc.returncode


def _default_platform_root(repo_root: Path) -> Path:
    for name in ("framedag", "framedag-platform"):
        cand = repo_root.parent / name
        if (cand / "sdk" / "python").is_dir():
            return cand
    return repo_root.parent / "framedag"


def cmd_build(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    errors, loaded = validate_repo(root, args.packs)
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    platform_root = Path(
        args.platform_root
        or os.environ.get("FRAMEDAG_PLATFORM_DIR")
        or _default_platform_root(root)
    ).resolve()
    build_dir = Path(
        args.build_dir
        or os.environ.get("FRAMEDAG_BUILD_DIR")
        or (platform_root / "build")
    ).resolve()
    env = dict(os.environ)
    env["FRAMEDAG_EXAMPLE_PACKS_ROOT"] = str(root)
    env["FRAMEDAG_PLATFORM_DIR"] = str(platform_root)
    env["FRAMEDAG_BUILD_DIR"] = str(build_dir)
    built = 0
    for pack_dir, manifest in loaded:
        if not isinstance(manifest.get("build"), dict):
            continue
        if _build_pack(pack_dir, manifest, env) != 0:
            return 1
        built += 1
    print(f"build completed: {built} pack(s)")
    return 0


def cmd_e2e(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    errors, loaded = validate_repo(root, args.packs)
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    platform_root = Path(
        args.platform_root
        or os.environ.get("FRAMEDAG_PLATFORM_DIR")
        or _default_platform_root(root)
    ).resolve()
    build_dir = Path(
        args.build_dir
        or os.environ.get("FRAMEDAG_BUILD_DIR")
        or (platform_root / "build")
    ).resolve()
    plan: List[Tuple[Dict[str, Any], Path, Path, Path]] = []
    for pack_dir, manifest in loaded:
        for test in manifest.get("tests") or []:
            if test.get("kind", "e2e") != "e2e":
                continue
            test_path = _safe_pack_path(pack_dir, test["path"])
            plan.append((test, pack_dir, manifest, test_path))
    if not plan:
        print("no e2e tests declared by selected packs")
        return 0
    env = dict(os.environ)
    env["FRAMEDAG_EXAMPLE_PACKS_ROOT"] = str(root)
    env["FRAMEDAG_PLATFORM_DIR"] = str(platform_root)
    env["FRAMEDAG_BUILD_DIR"] = str(build_dir)
    manifest_paths: List[str] = []
    for _test, pack_dir, _manifest, _test_path in plan:
        manifest_path = str(pack_dir / "framedag-pack.json")
        if manifest_path not in manifest_paths:
            manifest_paths.append(manifest_path)
    env["FRAMEDAG_PACK_MANIFESTS"] = os.pathsep.join(manifest_paths)
    if not args.skip_build:
        prepared: set[Path] = set()
        for test, pack_dir, manifest, test_path in plan:
            if pack_dir in prepared:
                continue
            prepared.add(pack_dir)
            if _build_pack(pack_dir, manifest, env) != 0:
                print(f"e2e failed: build failed for {manifest.get('id', pack_dir.name)}", file=sys.stderr)
                return 1
    failed: List[str] = []
    for test, pack_dir, manifest, test_path in plan:
        label = f"{manifest.get('id', pack_dir.name)}:{test['name']}"
        print(f"[e2e] {label} -> {test_path.relative_to(root)}", flush=True)
        child_env = dict(env)
        child_env["FRAMEDAG_PACK_DIR"] = str(pack_dir)
        child_env["FRAMEDAG_PACK_ID"] = str(manifest.get("id", ""))
        child_env["FRAMEDAG_PACK_BUILD_DIR"] = str(pack_dir / "build")
        proc = subprocess_run_python(test_path, cwd=root, env=child_env)
        if proc != 0:
            failed.append(label)
            print(f"[e2e] FAIL {label} (exit {proc})", file=sys.stderr)
        else:
            print(f"[e2e] PASS {label}")
    if failed:
        print(f"e2e failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    print(f"e2e passed: {len(plan)} test(s)")
    return 0


def subprocess_run_python(script: Path, cwd: Path, env: Dict[str, str]) -> int:
    import subprocess

    return subprocess.run(
        [sys.executable, str(script)], cwd=str(cwd), env=env, check=False
    ).returncode


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    common_root = argparse.ArgumentParser(add_help=False)
    common_root.add_argument(
        "--repo-root",
        default=os.environ.get("FRAMEDAG_EXAMPLE_PACKS_ROOT", str(DEFAULT_ROOT)),
        help="Root of framedag-example-packs (default: repository containing this tool)",
    )

    p_list = sub.add_parser("list", parents=[common_root], help="List packs and operators")
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=cmd_list)

    p_val = sub.add_parser("validate", parents=[common_root], help="Validate manifests/files/checksums")
    p_val.add_argument("packs", nargs="*", help="Pack ids or paths (default: all packs)")
    p_val.set_defaults(func=cmd_validate)

    p_reg = sub.add_parser("register", parents=[common_root], help="Register operator entries with FrameDAG")
    p_reg.add_argument("packs", nargs="*", help="Pack ids or paths (default: all packs)")
    p_reg.add_argument("--url", default=os.environ.get("FRAMEDAG_URL", "http://127.0.0.1:4000"))
    p_reg.add_argument("--token", default="", help="Bearer JWT/API key (or FRAMEDAG_TOKEN)")
    p_reg.add_argument("--api-key", default="", help="Scoped API key (or FRAMEDAG_API_KEY)")
    p_reg.add_argument("--dry-run", action="store_true")
    p_reg.set_defaults(func=cmd_register)

    p_build = sub.add_parser("build", parents=[common_root], help="Build native pack artifacts")
    p_build.add_argument("packs", nargs="*", help="Pack ids or paths (default: all packs with build section)")
    p_build.add_argument("--platform-root", default="")
    p_build.add_argument("--build-dir", default="")
    p_build.set_defaults(func=cmd_build)

    p_e2e = sub.add_parser("e2e", parents=[common_root], help="Build packs and run pack-declared e2e tests")
    p_e2e.add_argument("packs", nargs="*", help="Pack ids or paths (default: all packs with e2e tests)")
    p_e2e.add_argument("--platform-root", default="")
    p_e2e.add_argument("--build-dir", default="")
    p_e2e.add_argument("--skip-build", action="store_true", help="Use previously built pack artifacts")
    p_e2e.set_defaults(func=cmd_e2e)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except PackError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
