cmake_minimum_required(VERSION 3.24)
project(FlashExec LANGUAGES CXX)

include(GNUInstallDirs)

set(FLASH_EXEC_BACKEND "cpu" CACHE STRING "Execution backend (cpu, cuda, hopper)")
set_property(CACHE FLASH_EXEC_BACKEND PROPERTY STRINGS cpu cuda hopper)
option(FLASH_EXEC_BUILD_QWEN "Build the bundled Qwen models and their adapters" ON)
option(FLASH_EXEC_BUILD_TTS "Build the Qwen3-TTS CUDA graph pipeline" OFF)
option(FLASH_EXEC_BUILD_EXAMPLES "Build the example programs" ${PROJECT_IS_TOP_LEVEL})
option(FLASH_EXEC_BUILD_TESTS "Build the host test suite" ${PROJECT_IS_TOP_LEVEL})
option(FLASH_EXEC_INSTALL "Generate install rules" ${PROJECT_IS_TOP_LEVEL})
option(FLASH_EXEC_BUILD_BENCHMARKS "Build the native inference benchmarks" OFF)

if((CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 12)
   OR (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 16))
  message(FATAL_ERROR "The bundled stdexec requires GCC 12+ or Clang 16+. Set CXX and use a fresh build directory.")
endif()

find_package(Threads REQUIRED)
add_library(flash_engine STATIC src/engine/engine.cpp src/engine/token_stream.cpp)
add_library(FlashExec::engine ALIAS flash_engine)
set_target_properties(flash_engine PROPERTIES EXPORT_NAME engine POSITION_INDEPENDENT_CODE ON)
target_compile_features(flash_engine PUBLIC cxx_std_20)
target_sources(flash_engine PUBLIC FILE_SET HEADERS BASE_DIRS include FILES
  include/flash/batch.hpp
  include/flash/continuous.hpp
  include/flash/detail/completion.hpp
  include/flash/device_op.hpp
  include/flash/engine.hpp
  include/flash/execution.hpp
  include/flash/frames.hpp
  include/flash/graph.hpp
  include/flash/graph_loop.hpp
  include/flash/milestones.hpp
  include/flash/paged.hpp
  include/flash/progress.hpp
  include/flash/submit.hpp
  include/flash/token_stream.hpp
  include/flash/trace.hpp)
include(cmake/Stdexec.cmake)
target_link_libraries(flash_engine PUBLIC Threads::Threads)

if(PROJECT_IS_TOP_LEVEL AND NOT flash_needs_stdexec)
  find_package(Python3 3.10 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    set(dist_file "${CMAKE_CURRENT_BINARY_DIR}/flash-exec-source.zip")
    add_custom_target(source-dist
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/source_dist.py"
              "${flash_stdexec_dir}" "${dist_file}"
      BYPRODUCTS "${dist_file}"
      COMMENT "Packaging Flash Exec and the configured stdexec headers" VERBATIM)
  endif()
endif()

# The engine can be built and installed without a bundled model.
set(flash_install_targets flash_engine)
set(flash_needs_openmp OFF)
set(flash_needs_cuda OFF)
if(FLASH_EXEC_BACKEND MATCHES "^(cuda|hopper)$")
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(FLASH_EXEC_BACKEND STREQUAL "hopper")
      set(CMAKE_CUDA_ARCHITECTURES 90)
    else()
      set(CMAKE_CUDA_ARCHITECTURES 80)
    endif()
  endif()
  enable_language(CUDA)
  # CMake 3.24 predates NVCC 12's C++20 flags. Keep the normal
  # CUDA_STANDARD checks and fill in the missing dialect spelling.
  if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND
     CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12 AND
     NOT DEFINED CMAKE_CUDA20_STANDARD_COMPILE_OPTION)
    set(CMAKE_CUDA20_STANDARD_COMPILE_OPTION "-std=c++20")
    set(CMAKE_CUDA20_EXTENSION_COMPILE_OPTION "-std=c++20")
  endif()
  find_package(CUDAToolkit REQUIRED)
  if(FLASH_EXEC_BACKEND STREQUAL "hopper" AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.8
     AND (FLASH_EXEC_BUILD_TTS OR FLASH_EXEC_BUILD_QWEN))
    add_library(flash_projections OBJECT src/cuda/projections.cu)
    set_target_properties(flash_projections PROPERTIES POSITION_INDEPENDENT_CODE ON
                          CUDA_ARCHITECTURES OFF CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
    target_compile_options(flash_projections PRIVATE -arch=sm_90a)
  endif()
  # Only the text models and the standalone attention provider use FlashInfer.
  if(FLASH_EXEC_BACKEND STREQUAL "hopper" AND
     (FLASH_EXEC_BUILD_QWEN OR FLASH_EXEC_FLASHINFER_ROOT OR FLASH_EXEC_TEST_ATTENTION))
    include(cmake/Hopper.cmake)
  endif()
elseif(NOT FLASH_EXEC_BACKEND STREQUAL "cpu")
  message(FATAL_ERROR "Choose FLASH_EXEC_BACKEND=cpu, cuda or hopper")
endif()
if(FLASH_EXEC_BUILD_QWEN)
  include(cmake/Qwen.cmake)
endif()
option(FLASH_EXEC_BUILD_OMNI "Build the Qwen2.5-Omni CUDA graph pipeline" OFF)
include(cmake/GraphPackage.cmake)
if(FLASH_EXEC_BUILD_OMNI)
  add_subdirectory(src/models/qwen25_omni)
endif()
if(FLASH_EXEC_BUILD_TTS)
  add_subdirectory(src/models/qwen3_tts)
endif()
include(cmake/Adapters.cmake)

# Keep the existing executable paths when building from a subdirectory.
if(NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
endif()
if(FLASH_EXEC_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()
if(FLASH_EXEC_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()
if(FLASH_EXEC_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
if(FLASH_EXEC_INSTALL)
  include(cmake/Install.cmake)
endif()
