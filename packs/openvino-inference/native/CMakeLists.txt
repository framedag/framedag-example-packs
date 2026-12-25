cmake_minimum_required(VERSION 3.25)
project(framedag_example_openvino_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(FRAMEDAG_PLATFORM_ROOT "" CACHE PATH "Path to the framedag-platform source checkout")
set(FRAMEDAG_OPENVINO_DIR "" CACHE PATH "Path to unpacked OpenVINO runtime SDK")
if(NOT FRAMEDAG_PLATFORM_ROOT)
  message(FATAL_ERROR "Set -DFRAMEDAG_PLATFORM_ROOT=<framedag-platform source checkout>")
endif()
find_package(OpenCV REQUIRED)
find_package(nlohmann_json 3 REQUIRED)
find_package(Threads REQUIRED)
find_path(FRAMEDAG_OPENVINO_INCLUDE_DIR
  NAMES openvino/openvino.hpp
  PATHS
    "${FRAMEDAG_OPENVINO_DIR}/include"
    "${FRAMEDAG_OPENVINO_DIR}/runtime/include"
    "$ENV{OpenVINO_DIR}/include"
    "/usr/include"
    "/usr/local/include"
)
find_library(FRAMEDAG_OPENVINO_LIBRARY
  NAMES openvino
  PATHS
    "${FRAMEDAG_OPENVINO_DIR}/lib"
    "${FRAMEDAG_OPENVINO_DIR}/libs"
    "${FRAMEDAG_OPENVINO_DIR}/runtime/lib"
    "${FRAMEDAG_OPENVINO_DIR}/runtime/lib/intel64"
    "$ENV{OpenVINO_DIR}/lib"
    "/usr/lib"
    "/usr/lib/x86_64-linux-gnu"
    "/usr/local/lib"
)
if(NOT FRAMEDAG_OPENVINO_INCLUDE_DIR OR NOT FRAMEDAG_OPENVINO_LIBRARY)
  message(FATAL_ERROR "OpenVINO SDK not found under ${FRAMEDAG_OPENVINO_DIR}")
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

add_library(framedag_plugin_openvino SHARED
  src/OpenVinoPlugin.cpp
)
target_include_directories(framedag_plugin_openvino
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${FRAMEDAG_PLATFORM_ROOT}/libs/framedag_sdk"
    "${FRAMEDAG_OPENVINO_INCLUDE_DIR}"
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(framedag_plugin_openvino
  PRIVATE
    framedag_sdk
    "${FRAMEDAG_OPENVINO_LIBRARY}"
    ${OpenCV_LIBS}
    nlohmann_json::nlohmann_json
    Threads::Threads
)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(framedag_plugin_openvino PRIVATE -Wno-unused-parameter -Wno-pedantic)
endif()
get_filename_component(FRAMEDAG_OPENVINO_LIB_DIR "${FRAMEDAG_OPENVINO_LIBRARY}" DIRECTORY)
set_target_properties(framedag_plugin_openvino PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  BUILD_RPATH "${FRAMEDAG_OPENVINO_LIB_DIR}"
  INSTALL_RPATH "${FRAMEDAG_OPENVINO_LIB_DIR}"
)
