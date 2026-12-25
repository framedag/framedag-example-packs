// Copyright (C) <2026> FrameDAG Platform
// SPDX-License-Identifier: Apache-2.0
//
// Optional plugin ABI exports: runtime capability reporting and model
// benchmarking. Keeping these in the pack plugin lets the platform worker stay
// independent of the ONNX Runtime SDK.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <onnxruntime_cxx_api.h>

#include "OrtBackend.h"
#include <framedag_sdk/framedag_inference.h>
#include <framedag_sdk/framedag_operator.h>

namespace {

using json = nlohmann::json;

void copyErr(char* errBuf, size_t len, const std::string& msg)
{
    if (!errBuf || len == 0) return;
    const size_t n = std::min(len - 1, msg.size());
    std::memcpy(errBuf, msg.data(), n);
    errBuf[n] = '\0';
}

void copyJson(char* buf, size_t len, const json& value)
{
    const std::string text = value.dump();
    const size_t n = std::min(len - 1, text.size());
    std::memcpy(buf, text.data(), n);
    buf[n] = '\0';
}

} // namespace

extern "C" FRAMEDAG_PLUGIN_EXPORT const char* framedag_plugin_capabilities()
{
    static const std::string capabilities = [] {
        json backends = json::array({"ort_cpu"});
        try {
            for (const auto& provider : framedag_ort::availableProviders()) {
                if (provider == "CUDAExecutionProvider") backends.push_back("ort_cuda");
                else if (provider == "TensorrtExecutionProvider") backends.push_back("ort_tensorrt");
                else if (provider == "OpenVINOExecutionProvider") backends.push_back("ort_openvino");
                else if (provider == "DmlExecutionProvider") backends.push_back("ort_directml");
                else if (provider == "ROCMExecutionProvider") backends.push_back("ort_rocm");
                else if (provider == "CoreMLExecutionProvider") backends.push_back("ort_coreml");
            }
        } catch (...) {
        }
        return json{{"backends", backends},
                    {"provider", "onnxruntime"},
                    {"description", "ONNX Runtime inference operators loaded from example.onnx-inference"}}
            .dump();
    }();
    return capabilities.c_str();
}

extern "C" FRAMEDAG_PLUGIN_EXPORT int framedag_benchmark_model(
    const char* requestJson,
    char* responseJson,
    size_t responseJsonSize,
    char* errBuf,
    size_t errBufSize)
{
    try {
        if (!requestJson || !responseJson || responseJsonSize == 0) {
            copyErr(errBuf, errBufSize, "invalid benchmark buffers");
            return -1;
        }
        auto request = json::parse(requestJson, nullptr, false);
        if (request.is_discarded() || !request.is_object()) {
            copyErr(errBuf, errBufSize, "invalid benchmark request JSON");
            return -1;
        }
        const std::string modelPath = request.value("model_path", "");
        if (modelPath.empty()) {
            copyErr(errBuf, errBufSize, "benchmark request missing model_path");
            return -1;
        }
        json cfg = json::object();
        cfg["backend"] = request.value("backend", "cpu");
        if (request.contains("backend_options") && request["backend_options"].is_object()) {
            cfg["backend_options"] = request["backend_options"];
        } else {
            cfg["backend_options"] = json::object();
        }

        std::string resolvedBackend = "cpu";
        std::string warning;
        std::string backendErr;
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "FrameDAGBenchmark");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(2);
        if (!framedag_ort::configureSessionOptions(
                opts, cfg, resolvedBackend, warning, backendErr)) {
            copyErr(errBuf, errBufSize, backendErr);
            return -1;
        }
        std::unique_ptr<Ort::Session> session;
        try {
            session = std::make_unique<Ort::Session>(env, modelPath.c_str(), opts);
        } catch (const std::exception&) {
            if (resolvedBackend != "cpu") {
                resolvedBackend = "cpu";
                Ort::SessionOptions fallback;
                fallback.SetIntraOpNumThreads(2);
                session = std::make_unique<Ort::Session>(env, modelPath.c_str(), fallback);
            } else {
                throw;
            }
        }

        const int inputWidth = request.value("input_width", 64);
        const int inputHeight = request.value("input_height", 64);
        Ort::AllocatorWithDefaultOptions alloc;
        json inNames = json::array();
        json inShapes = json::array();
        const size_t inputCount = session->GetInputCount();
        std::vector<std::string> inNameStrs;
        inNameStrs.reserve(inputCount);
        std::vector<std::vector<int64_t>> resolvedInShapes;
        resolvedInShapes.reserve(inputCount);
        for (size_t i = 0; i < inputCount; ++i) {
            auto name = session->GetInputNameAllocated(i, alloc);
            inNameStrs.emplace_back(name.get());
            inNames.push_back(name.get());
            auto shape = session->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
            inShapes.push_back(shape);
            for (size_t d = 0; d < shape.size(); ++d) {
                if (shape[d] <= 0) {
                    if (d == 0) shape[d] = 1;
                    else if (d == 2) shape[d] = inputHeight > 0 ? inputHeight : 640;
                    else if (d == 3) shape[d] = inputWidth > 0 ? inputWidth : 640;
                    else shape[d] = 3;
                }
            }
            resolvedInShapes.push_back(std::move(shape));
        }

        json outNames = json::array();
        json outShapes = json::array();
        const size_t outputCount = session->GetOutputCount();
        std::vector<std::string> outNameStrs;
        outNameStrs.reserve(outputCount);
        for (size_t i = 0; i < outputCount; ++i) {
            auto name = session->GetOutputNameAllocated(i, alloc);
            outNameStrs.emplace_back(name.get());
            outNames.push_back(name.get());
            outShapes.push_back(session->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape());
        }

        std::vector<const char*> inPtrs;
        inPtrs.reserve(inNameStrs.size());
        std::vector<std::vector<float>> buffers;
        buffers.reserve(inNameStrs.size());
        std::vector<Ort::Value> tensors;
        tensors.reserve(inNameStrs.size());
        Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        for (size_t i = 0; i < inNameStrs.size(); ++i) {
            inPtrs.push_back(inNameStrs[i].c_str());
            size_t total = 1;
            for (auto d : resolvedInShapes[i]) total *= static_cast<size_t>(std::max<int64_t>(1, d));
            buffers.emplace_back(total, 0.5f);
            tensors.push_back(Ort::Value::CreateTensor<float>(
                memInfo, buffers.back().data(), buffers.back().size(),
                resolvedInShapes[i].data(), resolvedInShapes[i].size()));
        }
        std::vector<const char*> outPtrs;
        outPtrs.reserve(outNameStrs.size());
        for (const auto& s : outNameStrs) outPtrs.push_back(s.c_str());

        json actualOutShapes = json::array();
        auto validateOutputs = [&](const std::vector<Ort::Value>& outputs) {
            if (outputs.size() < outputCount) {
                throw std::runtime_error("ONNX Runtime returned fewer outputs than declared");
            }
            actualOutShapes = json::array();
            for (size_t i = 0; i < outputs.size(); ++i) {
                if (!outputs[i].IsTensor()) {
                    throw std::runtime_error("ONNX Runtime returned a non-tensor output");
                }
                auto info = outputs[i].GetTensorTypeAndShapeInfo();
                const auto shape = info.GetShape();
                size_t elements = 1;
                for (auto d : shape) {
                    if (d < 0) throw std::runtime_error("ONNX Runtime output shape is invalid");
                    elements *= static_cast<size_t>(std::max<int64_t>(1, d));
                }
                if (elements == 0) {
                    throw std::runtime_error("ONNX Runtime returned an empty output tensor");
                }
                actualOutShapes.push_back(shape);
            }
        };

        const int warmup = std::clamp(request.value("warmup_runs", 3), 0, 20);
        const int runs = std::clamp(request.value("benchmark_runs", 10) > 0
                                        ? request.value("benchmark_runs", 10)
                                        : 10, 1, 100);
        for (int i = 0; i < warmup; ++i) {
            auto outputs = session->Run(Ort::RunOptions{nullptr}, inPtrs.data(), tensors.data(),
                                        tensors.size(), outPtrs.data(), outPtrs.size());
            if (i == 0) validateOutputs(outputs);
        }
        std::vector<double> latenciesMs;
        latenciesMs.reserve(static_cast<size_t>(runs));
        for (int i = 0; i < runs; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            auto outputs = session->Run(Ort::RunOptions{nullptr}, inPtrs.data(), tensors.data(),
                                        tensors.size(), outPtrs.data(), outPtrs.size());
            const auto elapsed = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - t0)
                                     .count();
            if (i == 0) validateOutputs(outputs);
            latenciesMs.push_back(elapsed);
        }
        const json result = framedag_sdk::inference::buildBenchmarkResult(
            request.value("backend", request.value("device", "cpu")), resolvedBackend,
            std::move(latenciesMs), warmup, inNames, outNames, inShapes,
            actualOutShapes.empty() ? outShapes : actualOutShapes);
        copyJson(responseJson, responseJsonSize, result);
        return 0;
    } catch (const std::exception& ex) {
        copyErr(errBuf, errBufSize, ex.what());
        return -1;
    } catch (...) {
        copyErr(errBuf, errBufSize, "unknown benchmark error");
        return -1;
    }
}
