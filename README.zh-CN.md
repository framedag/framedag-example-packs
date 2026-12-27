<p align="center">
  <img src="https://raw.githubusercontent.com/framedag/framedag/main/brand/framedag-mark.svg" alt="FrameDAG Packs" width="72" height="72" />
</p>

<h1 align="center">FrameDAG Packs</h1>

<p align="center">
  <strong><a href="https://github.com/framedag/framedag">FrameDAG</a> 官方与社区算子、推理后端与训练扩展包</strong>
</p>

<p align="center">
  <a href="https://github.com/framedag/framedag-packs/actions/workflows/ci.yml"><img src="https://github.com/framedag/framedag-packs/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-10B981.svg" alt="License: Apache-2.0" /></a>
  <a href="https://github.com/framedag/framedag-packs/labels/good%20first%20issue"><img src="https://img.shields.io/github/issues/framedag/framedag-packs/good%20first%20issue?color=7C3AED&label=good%20first%20issue" alt="Good First Issues" /></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> · <a href="https://github.com/framedag/framedag">FrameDAG 核心平台</a> · <a href="CONTRIBUTING.md">Pack 编写指南</a>
</p>

---

本仓库通过 [FrameDAG](https://github.com/framedag/framedag) 的 **Python SDK**（`python.custom_op`、`/dev/shm` 零拷贝、`Event v1`、Artifacts）与 **原生 C ABI 插件/训练器接口**（ONNX Runtime、OpenVINO、TensorRT、LibTorch）扩展平台能力。所有重依赖 SDK 和研究模型均独立于核心仓库之外，保证核心纯净与许可证隔离。

## 现有扩展包（8 个）

| 扩展包 | ID | 算子 | 运行时 | 文档 |
| --- | --- | --- | --- | --- |
| **ONNX Runtime** | `example.onnx-inference` | `ort.yolo_detect`, `ort.classifier` | C++ 原生插件 + benchmark ABI | [`packs/onnx-inference`](packs/onnx-inference/README.md) |
| **OpenVINO** | `example.openvino-inference` | `ov.yolo_detect`, `ov.classifier` | C++ 原生插件（CPU/GPU/NPU） | [`packs/openvino-inference`](packs/openvino-inference/README.md) |
| **TensorRT** | `example.tensorrt-inference` | `trt.yolo_detect`, `trt.classifier` | C++ 原生插件（CUDA/FP16） | [`packs/tensorrt-inference`](packs/tensorrt-inference/README.md) |
| **LibTorch 训练** | `example.libtorch-training` | `torch.classifier` + 训练器 | C++ 原生插件 + `framedag_trainer` | [`packs/libtorch-training`](packs/libtorch-training/README.md) |
| **SAM 分割** | `foundation.sam` | `sam_segment_py` | Python SDK（SlimSAM / SAM ONNX） | [`packs/sam`](packs/sam/README.md) |
| **VGGT 多视角重建** | `foundation.vggt` | `vggt_reconstruct_py` | Python SDK（多视角 3D，*CC-BY-NC-4.0 权重*） | [`packs/vggt`](packs/vggt/README.md) |
| **4D 高斯泼溅** | `foundation.fourdgs` | `fourdgs_reconstruct_py` | Python SDK（单/多视角动态 3D 重建） | [`packs/fourdgs`](packs/fourdgs/README.md) |
| **检测演示包** | `example.vision-detection-demo` | `demo_box_detect_py` | Python SDK（检测/训练演示） | [`packs/vision-detection-demo`](packs/vision-detection-demo/) |

详细指南：[`docs/FOUNDATION_MODELS.md`](docs/FOUNDATION_MODELS.md) · [`docs/4D_GAUSSIAN_SPLATTING.md`](docs/4D_GAUSSIAN_SPLATTING.md)

---

## 10 分钟提交你的第一个 Pack

编写单文件 Python `@operator` 扩展包是参与 FrameDAG 贡献最简单的方式——无需 C++ 编译环境！

**1. 创建 Manifest** `packs/<your-pack>/framedag-pack.json`（Schema：[`schemas/framedag-pack.v1.schema.json`](schemas/framedag-pack.v1.schema.json)）：

```json
{
  "schema": "framedag.pack.v1",
  "id": "community.my-op",
  "name": "My Awesome Operator",
  "version": "0.1.0",
  "license": "Apache-2.0",
  "requires": { "framedag": ">=0.1.0", "sdk": "framedag-sandbox>=0.1.0", "python": ">=3.10" },
  "operators": [
    {
      "id": "my_awesome_op",
      "entry": "src/my_awesome_op.py",
      "description": "一句话描述你的算子功能。",
      "capabilities": ["event_v1"]
    }
  ],
  "python": { "requirements": "requirements.txt" }
}
```

**2. 编写算子代码** `packs/<your-pack>/src/my_awesome_op.py`：

```python
from framedag_sdk import FrameView, operator, with_image, emit_event

@operator("my_awesome_op")
def my_awesome_op(frame: FrameView, config: dict):
    img = frame.array  # 基于 /dev/shm 的零拷贝 NumPy 视图 (BGR8)
    annotations = dict(frame.annotations)
    emit_event(annotations, event_type="custom.detected", category="vision", severity="info")
    return with_image(annotations, img, "BGR8")
```

**3. 本地校验并提交 PR**（仅依赖 Python 标准库）：

```bash
python3 tools/framedag_pack.py validate
python3 -m unittest discover -s tests -p 'test_pack_tool.py' -v
```

### 招募中的社区 Pack（`good first issue`）

| 方向 | 建议运行时 | 状态 |
| --- | --- | --- |
| **YOLO11 / Ultralytics ONNX** | Python SDK + ONNX Runtime | [欢迎认领](https://github.com/framedag/framedag-packs/labels/good%20first%20issue) |
| **PaddleOCR 文字检测与识别** | Python SDK | [欢迎认领](https://github.com/framedag/framedag-packs/labels/good%20first%20issue) |
| **Depth Anything V2 单目深度估计** | Python SDK | [欢迎认领](https://github.com/framedag/framedag-packs/labels/good%20first%20issue) |
| **SAM 2 视频提示分割** | Python SDK | [欢迎认领](https://github.com/framedag/framedag-packs/labels/good%20first%20issue) |
| **Whisper 音频侧路转写（`AudioView`）** | Python SDK | [欢迎认领](https://github.com/framedag/framedag-packs/labels/good%20first%20issue) |

---

## CLI 工具（`tools/framedag_pack.py`）

```bash
# 列出所有 pack 与算子
python3 tools/framedag_pack.py list [--json]

# 校验 manifest、引用文件、禁止提交权重规则与演示数据 SHA256
python3 tools/framedag_pack.py validate

# 注册 Python 算子到运行中的 FrameDAG 控制面
python3 tools/framedag_pack.py register --url http://127.0.0.1:4000 --token "$FRAMEDAG_TOKEN"
# 仅预览不上传：
python3 tools/framedag_pack.py register --dry-run

# 构建原生 C++ 插件 pack（需要同级 ../framedag 及已构建 SDK）
python3 tools/framedag_pack.py build example.onnx-inference \
  --platform-root ../framedag --build-dir ../framedag/build

# 构建并执行端到端测试
python3 tools/framedag_pack.py e2e --platform-root ../framedag --build-dir ../framedag/build
```

## 依赖安装与测试

Python 依赖需单独安装到 FrameDAG 运行时中（部署期绝不自动执行 `pip install`）：

```bash
uv pip install --python /opt/framedag-python/bin/python -r packs/sam/requirements.txt
```

```bash
# CLI 与契约单元测试（仅标准库，CI 自动执行）
python3 -m unittest discover -s tests -p 'test_pack_tool.py' -v

# 可选 GPU / 研究模型集成测试
FRAMEDAG_PLATFORM_DIR=../framedag FRAMEDAG_ENABLE_RESEARCH_MODELS=1 \
FRAMEDAG_ACCEPT_NONCOMMERCIAL_MODELS=1 \
  /opt/framedag-python/bin/python -m unittest discover -s tests -p 'test_*_example.py' -v
```

## 许可证与模型权重规则

- **Pack 源码与工具**：Apache-2.0（`LICENSE`、`NOTICE`、`REUSE.toml`）。
- **严禁提交模型权重**：CI 自动拦截 `.safetensors`、`.pt`、`.pth`、`.ckpt`、`.onnx`、`.gguf` 文件；请在 `packs/*/assets/models.json` 中固定上游 URI、revision 与 SHA256。
- **非商业权重显式门控**：VGGT-1B 为 CC-BY-NC-4.0，启用检查需显式设置 `FRAMEDAG_ACCEPT_NONCOMMERCIAL_MODELS=1`。详见 [`NOTICE.md`](NOTICE.md) 与 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
- **自动化合规检查**：CI 运行 `reuse lint`、`./scripts/package-notices.sh --check`、Syft CycloneDX SBOM 与 `scripts/license_policy.py`。
