option(FLASH_EXEC_ENABLE_NVEXEC "Enable the Qwen3 nvexec stream backend with Clang CUDA" OFF)
if(FLASH_EXEC_ENABLE_NVEXEC AND NOT FLASH_EXEC_BACKEND STREQUAL "cuda")
  message(FATAL_ERROR "nvexec needs FLASH_EXEC_BACKEND=cuda and a Clang CUDA compiler.")
endif()

add_library(flash_qwen STATIC src/models/qwen3/options.cpp)
add_library(FlashExec::qwen ALIAS flash_qwen)
list(APPEND flash_install_targets flash_qwen)
set_target_properties(flash_qwen PROPERTIES EXPORT_NAME qwen POSITION_INDEPENDENT_CODE ON)
target_link_libraries(flash_qwen PUBLIC FlashExec::engine)
target_sources(flash_qwen PUBLIC FILE_SET HEADERS BASE_DIRS include FILES
  include/flash/models/qwen3.hpp
  include/flash/models/qwen3/green.hpp
  include/flash/models/qwen3/model.hpp
  include/flash/models/qwen3/options.hpp
  include/flash/models/qwen3/recording.hpp)

if(FLASH_EXEC_BACKEND STREQUAL "cpu")
  target_sources(flash_qwen PRIVATE src/models/qwen3/cpu.cpp)
  option(FLASH_EXEC_OPENMP "Enable OpenMP on the CPU backend" OFF)
  if(FLASH_EXEC_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(flash_qwen PRIVATE OpenMP::OpenMP_CXX)
    set(flash_needs_openmp ON)
  endif()
else()
  set(flash_needs_cuda ON)
  target_include_directories(flash_qwen PRIVATE src)
  target_sources(flash_qwen PRIVATE src/models/qwen3/cuda.cu)
  if(FLASH_EXEC_ENABLE_NVEXEC)
    if(NOT CMAKE_CUDA_COMPILER_ID STREQUAL "Clang")
      message(FATAL_ERROR
        "nvexec needs Clang CUDA. Use a fresh build with -DCMAKE_CUDA_COMPILER=clang++ or turn off FLASH_EXEC_ENABLE_NVEXEC.")
    endif()
    target_compile_definitions(flash_qwen PRIVATE FLASH_NVEXEC)
  endif()
  option(FLASH_EXEC_BUILD_QWEN35 "Build the Qwen3.5-0.8B CUDA decoder and MTP head" ON)
  if(FLASH_EXEC_BUILD_QWEN35)
    target_sources(flash_qwen PRIVATE src/models/qwen35/cuda.cu
                   PUBLIC FILE_SET HEADERS FILES
                   include/flash/models/qwen35.hpp
                   include/flash/models/qwen35/model.hpp)
    target_compile_definitions(flash_qwen PUBLIC FLASH_EXEC_QWEN35=1)
  endif()
  set_target_properties(flash_qwen PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES
                        CUDA_RUNTIME_LIBRARY Shared CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  target_link_libraries(flash_qwen PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt)
  if(TARGET FlashExec::hopper_attention)
    if(TARGET flash_projections)
      target_sources(flash_qwen PRIVATE $<TARGET_OBJECTS:flash_projections>)
      target_compile_definitions(flash_qwen PRIVATE FLASH_QWEN_PROJECTIONS)
    endif()
    target_sources(flash_qwen PRIVATE src/cuda/sample.cu)
    target_compile_definitions(flash_qwen PRIVATE FLASH_HOPPER FLASH_COMPOSE)
    target_link_libraries(flash_qwen PRIVATE CUDA::cuda_driver
                          "$<BUILD_INTERFACE:FlashExec::hopper_attention>")
  endif()
endif()
