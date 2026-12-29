cmake_minimum_required(VERSION 3.25)

set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Build architecture for Apple Silicon" FORCE)
set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Minimum macOS deployment target" FORCE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

project(mlx_array VERSION 1.0.0 LANGUAGES C CXX OBJC)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJC_STANDARD 11)

# Read exact package version (including prerelease tags like -draft.0) from package.json
# Track package.json as a configure dependency so version bumps auto-rebuild binding.c!
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/package.json")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/package.json" MLX_ARRAY_PKG_JSON)
string(JSON MLX_ARRAY_PKG_VERSION GET "${MLX_ARRAY_PKG_JSON}" "version")

# Auto-detect Node.js N-API headers if NODE_INCLUDE_DIR was not passed explicitly
if(NOT NODE_INCLUDE_DIR)
  execute_process(
    COMMAND node -pe "path.join(process.execPath, '..', '..', 'include', 'node')"
    OUTPUT_VARIABLE NODE_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
endif()

if(NOT EXISTS "${NODE_INCLUDE_DIR}/node_api.h")
  message(FATAL_ERROR "Could not find node_api.h in NODE_INCLUDE_DIR='${NODE_INCLUDE_DIR}'")
endif()

# Static mlx + mlx-c options (single self-contained mlx.node + colocated metallib)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Statically link mlx and mlxc into mlx.node" FORCE)
set(MLX_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(MLX_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(MLX_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(MLX_BUILD_PYTHON_BINDINGS OFF CACHE BOOL "" FORCE)
set(MLX_BUILD_METAL ON CACHE BOOL "" FORCE)
set(MLX_BUILD_SAFETENSORS ON CACHE BOOL "" FORCE)
set(MLX_BUILD_GGUF OFF CACHE BOOL "" FORCE)
set(MLX_C_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(MLX_C_USE_SYSTEM_MLX OFF CACHE BOOL "" FORCE)

include(FetchContent)
FetchContent_Declare(
  mlx_c
  GIT_REPOSITORY https://github.com/ml-explore/mlx-c.git
  GIT_TAG v0.8.0
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(mlx_c)

add_library(mlx_node_addon MODULE
  native/binding.c
  native/bridge_common.c
  native/fast_quant.c
  native/random_ops.c
  native/fft_conv.c
  native/linalg_sort.c
  native/transforms.c
  native/metal_check.m
)

set_target_properties(mlx_node_addon PROPERTIES
  PREFIX ""
  OUTPUT_NAME "mlx"
  SUFFIX ".node"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

target_include_directories(mlx_node_addon PRIVATE
  "${NODE_INCLUDE_DIR}"
)

target_compile_definitions(mlx_node_addon PRIVATE
  NAPI_VERSION=8
  PACKAGE_VERSION="${MLX_ARRAY_PKG_VERSION}"
)

target_compile_options(mlx_node_addon PRIVATE
  -Wall
  -Wextra
  -Wformat=2
  -Wformat-security
  -fstack-protector-strong
)

target_link_libraries(mlx_node_addon PRIVATE
  mlxc
  "-framework Foundation"
  "-framework Metal"
  "-framework Accelerate"
  "-Wl,-undefined,dynamic_lookup"
)
