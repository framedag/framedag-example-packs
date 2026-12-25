cmake_minimum_required(VERSION 3.25)
project(framedag_example_torch_pack LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(FRAMEDAG_PLATFORM_ROOT "" CACHE PATH "Path to the framedag-platform source checkout")
set(FRAMEDAG_LIBTORCH_DIR "$ENV{FRAMEDAG_LIBTORCH_DIR}" CACHE PATH "Path to unpacked LibTorch SDK")
if(NOT FRAMEDAG_PLATFORM_ROOT)
  message(FATAL_ERROR "Set -DFRAMEDAG_PLATFORM_ROOT=<framedag-platform source checkout>")
endif()
if(NOT EXISTS "${FRAMEDAG_PLATFORM_ROOT}/libs/framedag_sdk/framedag_operator.h")
  message(FATAL_ERROR "framedag_operator.h not found under ${FRAMEDAG_PLATFORM_ROOT}")
endif()
if(NOT FRAMEDAG_LIBTORCH_DIR)
  message(FATAL_ERROR "Set -DFRAMEDAG_LIBTORCH_DIR=<LibTorch SDK root> or FRAMEDAG_LIBTORCH_DIR")
endif()

find_package(Torch CONFIG REQUIRED HINTS "${FRAMEDAG_LIBTORCH_DIR}")
find_package(OpenCV REQUIRED)
find_package(nlohmann_json 3 REQUIRED)
find_package(Threads REQUIRED)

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

add_library(framedag_torch_pack STATIC
  plugin/TorchModels.cpp
)
target_include_directories(framedag_torch_pack
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/plugin"
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(framedag_torch_pack
  PUBLIC
    ${TORCH_LIBRARIES}
    ${OpenCV_LIBS}
    nlohmann_json::nlohmann_json
    Threads::Threads
)
target_compile_definitions(framedag_torch_pack PUBLIC FRAMEDAG_HAS_LIBTORCH=1)

add_library(framedag_plugin_torch SHARED
  plugin/TorchPlugin.cpp
)
target_include_directories(framedag_plugin_torch
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/plugin"
    "${FRAMEDAG_PLATFORM_ROOT}/libs/framedag_sdk"
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(framedag_plugin_torch
  PRIVATE
    framedag_torch_pack
    framedag_sdk
)
set_target_properties(framedag_plugin_torch PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  BUILD_RPATH "${FRAMEDAG_LIBTORCH_DIR}/lib"
  INSTALL_RPATH "${FRAMEDAG_LIBTORCH_DIR}/lib"
)

add_executable(framedag_trainer
  trainer/main.cpp
)
target_link_libraries(framedag_trainer
  PRIVATE
    framedag_torch_pack
)
set_target_properties(framedag_trainer PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  BUILD_RPATH "${FRAMEDAG_LIBTORCH_DIR}/lib"
  INSTALL_RPATH "${FRAMEDAG_LIBTORCH_DIR}/lib"
)

find_package(GTest QUIET)
if(GTest_FOUND)
  enable_testing()
  add_executable(test_libtorch_workflow
    ../tests/native/test_libtorch_workflow.cpp
  )
  target_include_directories(test_libtorch_workflow PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/plugin"
  )
  target_link_libraries(test_libtorch_workflow PRIVATE
    framedag_torch_pack
    GTest::gtest_main
  )
  set_target_properties(test_libtorch_workflow PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "${FRAMEDAG_LIBTORCH_DIR}/lib"
    INSTALL_RPATH "${FRAMEDAG_LIBTORCH_DIR}/lib"
  )
  add_test(NAME libtorch_workflow_native COMMAND test_libtorch_workflow)
endif()
