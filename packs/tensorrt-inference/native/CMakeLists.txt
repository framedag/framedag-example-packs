cmake_minimum_required(VERSION 3.25)
project(framedag_example_tensorrt_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(FRAMEDAG_PLATFORM_ROOT "" CACHE PATH "Path to the framedag-platform source checkout")
set(FRAMEDAG_TENSORRT_DIR "" CACHE PATH "Path to unpacked TensorRT SDK (include/ and lib/)")
if(NOT FRAMEDAG_PLATFORM_ROOT)
  message(FATAL_ERROR "Set -DFRAMEDAG_PLATFORM_ROOT=<framedag-platform source checkout>")
endif()
find_package(OpenCV REQUIRED)
find_package(nlohmann_json 3 REQUIRED)
find_package(Threads REQUIRED)
find_path(FRAMEDAG_TENSORRT_INCLUDE_DIR NAMES NvInfer.h
  HINTS "${FRAMEDAG_TENSORRT_DIR}/include" "/usr/include/x86_64-linux-gnu" "/usr/include" "/usr/local/include")
find_path(FRAMEDAG_TENSORRT_ONNX_PARSER_INCLUDE_DIR NAMES NvOnnxParser.h
  HINTS "${FRAMEDAG_TENSORRT_DIR}/include" "/usr/include/x86_64-linux-gnu" "/usr/include" "/usr/local/include")
find_library(FRAMEDAG_TENSORRT_NVINFER_LIBRARY NAMES nvinfer
  HINTS "${FRAMEDAG_TENSORRT_DIR}/lib" "${FRAMEDAG_TENSORRT_DIR}/lib64" "/usr/lib/x86_64-linux-gnu" "/usr/lib" "/usr/local/lib")
find_library(FRAMEDAG_TENSORRT_NVONNXPARSER_LIBRARY NAMES nvonnxparser
  HINTS "${FRAMEDAG_TENSORRT_DIR}/lib" "${FRAMEDAG_TENSORRT_DIR}/lib64" "/usr/lib/x86_64-linux-gnu" "/usr/lib" "/usr/local/lib")
find_path(FRAMEDAG_CUDA_INCLUDE_DIR NAMES cuda_runtime_api.h
  HINTS "$ENV{CUDA_HOME}/include" "/usr/local/cuda/include" "/usr/include")
find_library(FRAMEDAG_CUDART_LIBRARY NAMES cudart
  HINTS "$ENV{CUDA_HOME}/lib64" "/usr/local/cuda/lib64" "/usr/lib/x86_64-linux-gnu" "/usr/lib")
if(NOT (FRAMEDAG_TENSORRT_INCLUDE_DIR AND FRAMEDAG_TENSORRT_ONNX_PARSER_INCLUDE_DIR AND
        FRAMEDAG_TENSORRT_NVINFER_LIBRARY AND FRAMEDAG_TENSORRT_NVONNXPARSER_LIBRARY AND
        FRAMEDAG_CUDA_INCLUDE_DIR AND FRAMEDAG_CUDART_LIBRARY))
  message(FATAL_ERROR "TensorRT/CUDA SDK not found under ${FRAMEDAG_TENSORRT_DIR}")
endif()

set(FRAMEDAG_PLATFORM_BUILD_DIR "${FRAMEDAG_PLATFORM_ROOT}/build" CACHE PATH "Path to framedag-platform build directory")
if(EXISTS "${FRAMEDAG_PLATFORM_BUILD_DIR}/libs/framedag_sdk/libframedag_sdk.a")
  add_library(framedag_sdk STATIC IMPORTED)
  set_target_properties(framedag_sdk PROPERTIES
    IMPORTED_LOCATION "${FRAMEDAG_PLATFORM_BUILD_DIR}/libs/framedag_sdk/libframedag_sdk.a"
    INTERFACE_INCLUDE_DIRECTORIES "${FRAMEDAG_PLATFORM_ROOT}/libs/framedag_sdk"
  )
else()
  add_library(framedag_sdk STATIC "${FRAMEDAG_PLATFORM_ROOT}/libs/framedag_sdk/framedag_inference.cpp")
  target_include_directories(framedag_sdk PUBLIC
    "${FRAMEDAG_PLATFORM_ROOT}/libs/framedag_sdk"
    ${OpenCV_INCLUDE_DIRS}
  )
  target_link_libraries(framedag_sdk PUBLIC
    ${OpenCV_LIBS}
    nlohmann_json::nlohmann_json
    Threads::Threads
  )
endif()

add_library(framedag_plugin_tensorrt SHARED
  src/TensorRtPlugin.cpp
)
target_include_directories(framedag_plugin_tensorrt
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${FRAMEDAG_PLATFORM_ROOT}/libs/framedag_sdk"
    "${FRAMEDAG_TENSORRT_INCLUDE_DIR}"
    "${FRAMEDAG_TENSORRT_ONNX_PARSER_INCLUDE_DIR}"
    "${FRAMEDAG_CUDA_INCLUDE_DIR}"
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(framedag_plugin_tensorrt
  PRIVATE
    framedag_sdk
    ${OpenCV_LIBS}
    nlohmann_json::nlohmann_json
    Threads::Threads
    "${FRAMEDAG_TENSORRT_NVINFER_LIBRARY}"
    "${FRAMEDAG_TENSORRT_NVONNXPARSER_LIBRARY}"
    "${FRAMEDAG_CUDART_LIBRARY}"
)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(framedag_plugin_tensorrt PRIVATE -Wno-deprecated-declarations)
endif()
get_filename_component(FRAMEDAG_TENSORRT_LIB_DIR "${FRAMEDAG_TENSORRT_NVINFER_LIBRARY}" DIRECTORY)
get_filename_component(FRAMEDAG_CUDA_LIB_DIR "${FRAMEDAG_CUDART_LIBRARY}" DIRECTORY)
set_target_properties(framedag_plugin_tensorrt PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  BUILD_RPATH "${FRAMEDAG_TENSORRT_LIB_DIR};${FRAMEDAG_CUDA_LIB_DIR}"
  INSTALL_RPATH "${FRAMEDAG_TENSORRT_LIB_DIR};${FRAMEDAG_CUDA_LIB_DIR}"
)
