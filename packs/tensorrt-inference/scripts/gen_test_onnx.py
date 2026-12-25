#!/usr/bin/env python3
# Copyright (C) <2026> FrameDAG Platform
# SPDX-License-Identifier: Apache-2.0

"""Generate deterministic ONNX (IR v8, opset 17) test models without external deps.

Produces small convolutional networks whose outputs depend on the input image
(so benchmarks exercise real tensor computation instead of a Constant-only
graph) while keeping outputs deterministic for e2e assertions:

  1. test_yolo.onnx: input images [1,3,64,64] -> output detections [1,2,6]
     (x1,y1,x2,y2,score,class_id). Runs three Conv/Relu stages -> GAP ->
     Flatten -> MatMul, scales the input-dependent residual down and adds
     deterministic base detections so coordinates/scores stay stable for
     pipeline tests while benchmarks exercise realistic tensor compute.
  2. test_cls.onnx: input images [1,3,32,32] -> output logits [1,3] through a
     three-layer Conv/MaxPool/GAP/MatMul classification head.
"""
from __future__ import annotations

import os
import struct
import sys


def _varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _tag(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _bytes_field(field: int, data: bytes) -> bytes:
    return _tag(field, 2) + _varint(len(data)) + data


def _str_field(field: int, s: str) -> bytes:
    return _bytes_field(field, s.encode("utf-8"))


def _int_field(field: int, val: int) -> bytes:
    return _tag(field, 0) + _varint(val)


def _tensor_shape_proto(dims: list[int]) -> bytes:
    out = b""
    for d in dims:
        dim_proto = _int_field(1, d)  # dim_value = 1
        out += _bytes_field(1, dim_proto)  # dim = 1
    return out


def _value_info_proto(name: str, elem_type: int, dims: list[int]) -> bytes:
    t_type = _int_field(1, elem_type) + _bytes_field(2, _tensor_shape_proto(dims))
    type_proto = _bytes_field(1, t_type)
    return _str_field(1, name) + _bytes_field(2, type_proto)


def _float_tensor_proto(name: str, dims: list[int], values: list[float]) -> bytes:
    out = b""
    for d in dims:
        out += _int_field(1, d)
    out += _int_field(2, 1)  # FLOAT = 1
    out += _str_field(8, name)
    raw = struct.pack("<" + "f" * len(values), *values)
    out += _bytes_field(9, raw)  # raw_data = 9
    return out


def _int64_tensor_proto(name: str, dims: list[int], values: list[int]) -> bytes:
    out = b""
    for d in dims:
        out += _int_field(1, d)
    out += _int_field(2, 7)  # INT64 = 7
    out += _str_field(8, name)
    raw = struct.pack("<" + "q" * len(values), *values)
    out += _bytes_field(9, raw)
    return out


def _attr_tensor(name: str, tensor_bytes: bytes) -> bytes:
    # AttributeProto: name=1, t=5, type=20 (TENSOR=4)
    return _str_field(1, name) + _bytes_field(5, tensor_bytes) + _int_field(20, 4)


def _attr_ints(name: str, vals: list[int]) -> bytes:
    out = _str_field(1, name) + _int_field(20, 7)  # INTS = 7
    for v in vals:
        out += _int_field(8, v)
    return out


def _attr_int(name: str, val: int) -> bytes:
    return _str_field(1, name) + _int_field(20, 2) + _int_field(3, val)  # INT = 2


def _node_proto(inputs: list[str], outputs: list[str], name: str, op_type: str, attrs: list[bytes]) -> bytes:
    out = b""
    for i in inputs:
        out += _str_field(1, i)
    for o in outputs:
        out += _str_field(2, o)
    out += _str_field(3, name)
    out += _str_field(4, op_type)
    for a in attrs:
        out += _bytes_field(5, a)
    return out


def _model_proto(graph_bytes: bytes, opset_ver: int = 17) -> bytes:
    opset = _int_field(2, opset_ver)  # version = 2, domain default ""
    return (
        _int_field(1, 8)  # ir_version = 8
        + _str_field(2, "framedag-test-gen")
        + _bytes_field(7, graph_bytes)
        + _bytes_field(8, opset)
    )


def _weights(count: int, seed: int, scale: float) -> list[float]:
    # Positive, bounded deterministic weights keep ReLU/softmax stable.
    out: list[float] = []
    for i in range(count):
        jitter = (((i * 37 + seed * 17) % 11) - 5) / 5.0
        out.append(scale * (1.0 + 0.25 * jitter))
    return out


def _conv_attrs(pad: int = 1) -> list[bytes]:
    return [
        _attr_ints("kernel_shape", [3, 3]),
        _attr_ints("pads", [pad, pad, pad, pad]),
        _attr_ints("strides", [1, 1]),
        _attr_ints("dilations", [1, 1]),
    ]


def _pool_attrs() -> list[bytes]:
    return [_attr_ints("kernel_shape", [2, 2]), _attr_ints("strides", [2, 2])]


def build_test_yolo(path: str) -> None:
    # Output [1, 2, 6]: two detections (x1, y1, x2, y2, score, class_id)
    det_vals = [
        8.0, 10.0, 40.0, 44.0, 0.88, 0.0,
        20.0, 18.0, 52.0, 50.0, 0.48, 1.0,  # mid-confidence for hard-example collector
    ]
    nodes = [
        _node_proto(["images", "conv1_w", "conv1_b"], ["conv1"], "conv1", "Conv", _conv_attrs()),
        _node_proto(["conv1"], ["relu1"], "relu1", "Relu", []),
        _node_proto(["relu1", "conv2_w", "conv2_b"], ["conv2"], "conv2", "Conv", _conv_attrs()),
        _node_proto(["conv2"], ["relu2"], "relu2", "Relu", []),
        _node_proto(["relu2", "conv3_w", "conv3_b"], ["conv3"], "conv3", "Conv", _conv_attrs()),
        _node_proto(["conv3"], ["relu3"], "relu3", "Relu", []),
        _node_proto(["relu3"], ["gap"], "gap", "GlobalAveragePool", []),
        _node_proto(["gap"], ["feat"], "feat", "Flatten", [_attr_int("axis", 1)]),
        _node_proto(["feat", "head_w"], ["delta"], "delta", "MatMul", []),
        _node_proto(["delta", "delta_scale"], ["scaled"], "scaled", "Mul", []),
        _node_proto(["scaled", "dets_shape"], ["delta_3d"], "delta_3d", "Reshape", []),
        _node_proto(["delta_3d", "base_dets"], ["detections"], "add_base", "Add", []),
    ]
    inits = [
        _float_tensor_proto("conv1_w", [16, 3, 3, 3], _weights(16 * 3 * 3 * 3, 1, 0.012)),
        _float_tensor_proto("conv1_b", [16], [0.0] * 16),
        _float_tensor_proto("conv2_w", [32, 16, 3, 3], _weights(32 * 16 * 3 * 3, 6, 0.010)),
        _float_tensor_proto("conv2_b", [32], [0.0] * 32),
        _float_tensor_proto("conv3_w", [32, 32, 3, 3], _weights(32 * 32 * 3 * 3, 7, 0.010)),
        _float_tensor_proto("conv3_b", [32], [0.0] * 32),
        _float_tensor_proto("head_w", [32, 12], _weights(32 * 12, 2, 0.05)),
        _float_tensor_proto("delta_scale", [1], [1.0e-4]),
        _int64_tensor_proto("dets_shape", [3], [1, 2, 6]),
        _float_tensor_proto("base_dets", [1, 2, 6], det_vals),
    ]
    inp = _value_info_proto("images", 1, [1, 3, 64, 64])
    out = _value_info_proto("detections", 1, [1, 2, 6])
    graph = (
        b"".join(_bytes_field(1, n) for n in nodes)
        + _str_field(2, "test_yolo_graph")
        + b"".join(_bytes_field(5, init) for init in inits)
        + _bytes_field(11, inp)
        + _bytes_field(12, out)
    )
    with open(path, "wb") as f:
        f.write(_model_proto(graph))


def build_test_cls(path: str) -> None:
    nodes = [
        _node_proto(["images", "conv1_w", "conv1_b"], ["conv1"], "conv1", "Conv", _conv_attrs()),
        _node_proto(["conv1"], ["relu1"], "relu1", "Relu", []),
        _node_proto(["relu1", "conv2_w", "conv2_b"], ["conv2"], "conv2", "Conv", _conv_attrs()),
        _node_proto(["conv2"], ["relu2"], "relu2", "Relu", []),
        _node_proto(["relu2"], ["pool1"], "pool1", "MaxPool", _pool_attrs()),
        _node_proto(["pool1", "conv3_w", "conv3_b"], ["conv3"], "conv3", "Conv", _conv_attrs()),
        _node_proto(["conv3"], ["relu3"], "relu3", "Relu", []),
        _node_proto(["relu3"], ["gap"], "gap", "GlobalAveragePool", []),
        _node_proto(["gap"], ["feat"], "feat", "Flatten", [_attr_int("axis", 1)]),
        _node_proto(["feat", "fc_w"], ["logits0"], "fc", "MatMul", []),
        _node_proto(["logits0", "fc_b"], ["logits"], "add_bias", "Add", []),
    ]
    inits = [
        _float_tensor_proto("conv1_w", [32, 3, 3, 3], _weights(32 * 3 * 3 * 3, 3, 0.012)),
        _float_tensor_proto("conv1_b", [32], [0.0] * 32),
        _float_tensor_proto("conv2_w", [64, 32, 3, 3], _weights(64 * 32 * 3 * 3, 4, 0.010)),
        _float_tensor_proto("conv2_b", [64], [0.0] * 64),
        _float_tensor_proto("conv3_w", [64, 64, 3, 3], _weights(64 * 64 * 3 * 3, 8, 0.010)),
        _float_tensor_proto("conv3_b", [64], [0.0] * 64),
        _float_tensor_proto("fc_w", [64, 3], _weights(64 * 3, 5, 0.05)),
        _float_tensor_proto("fc_b", [3], [0.10, 0.20, 0.30]),
    ]
    inp = _value_info_proto("images", 1, [1, 3, 32, 32])
    out = _value_info_proto("logits", 1, [1, 3])
    graph = (
        b"".join(_bytes_field(1, n) for n in nodes)
        + _str_field(2, "test_cls_graph")
        + b"".join(_bytes_field(5, init) for init in inits)
        + _bytes_field(11, inp)
        + _bytes_field(12, out)
    )
    with open(path, "wb") as f:
        f.write(_model_proto(graph))


def main() -> int:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)
    build_test_yolo(os.path.join(out_dir, "test_yolo.onnx"))
    build_test_cls(os.path.join(out_dir, "test_cls.onnx"))
    print(f"Generated test_yolo.onnx and test_cls.onnx in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
