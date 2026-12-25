cmake_minimum_required(VERSION 3.25)
project(framedag_example_onnx_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(FRAMEDAG_PLATFORM_ROOT "" CACHE PATH "Path to the framedag-platform source checkout")
set(FRAMEDAG_ORT_DIR "$ENV{FRAMEDAG_ORT_DIR}" CACHE PATH "Path to unpacked ONNX Runtime C++ SDK")
if(NOT FRAMEDAG_PLATFORM_ROOT)
  message(FATAL_ERROR "Set -DFRAMEDAG_PLATFORM_ROOT=<framedag-platform source checkout>")
endif()
if(NOT EXISTS "${FRAMEDAG_PLATFORM_ROOT}/libs/framedag_sdk/framedag_operator.h")
  message(FATAL_ERROR "framedag_operator.h not found under ${FRAMEDAG_PLATFORM_ROOT}")
endif()
if(NOT FRAMEDAG_ORT_DIR)
  message(FATAL_ERROR "Set -DFRAMEDAG_ORT_DIR=<onnxruntime SDK root> or FRAMEDAG_ORT_DIR")
endif()

find_package(OpenCV REQUIRED)
find_package(nlohmann_json 3 REQUIRED)
find_package(Threads REQUIRED)
find_path(FRAMEDAG_ORT_INCLUDE_DIR onnxruntime_cxx_api.h HINTS "${FRAMEDAG_ORT_DIR}/include" REQUIRED)
find_library(FRAMEDAG_ORT_LIBRARY NAMES onnxruntime HINTS "${FRAMEDAG_ORT_DIR}/lib" REQUIRED)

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

add_library(framedag_plugin_ort SHARED
  src/OrtPlugin.cpp
  src/OrtPluginExtensions.cpp
  src/OrtBackend.cpp
)

target_include_directories(framedag_plugin_ort
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${FRAMEDAG_PLATFORM_ROOT}/libs/framedag_sdk"
    "${FRAMEDAG_ORT_INCLUDE_DIR}"
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(framedag_plugin_ort
  PRIVATE
    framedag_sdk
    "${FRAMEDAG_ORT_LIBRARY}"
    ${OpenCV_LIBS}
    nlohmann_json::nlohmann_json
    Threads::Threads
)

get_filename_component(FRAMEDAG_ORT_LIB_DIR "${FRAMEDAG_ORT_LIBRARY}" DIRECTORY)
set_target_properties(framedag_plugin_ort PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  BUILD_RPATH "${FRAMEDAG_ORT_LIB_DIR}"
  INSTALL_RPATH "${FRAMEDAG_ORT_LIB_DIR}"
)
