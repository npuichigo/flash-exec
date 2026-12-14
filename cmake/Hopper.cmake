# FlashInfer ships prefill kernels and their pinned C++ headers together.
set(FLASH_EXEC_FLASHINFER_ROOT "" CACHE PATH "Path to the flashinfer/data directory")
if(NOT EXISTS "${FLASH_EXEC_FLASHINFER_ROOT}/include/flashinfer")
  message(FATAL_ERROR "Set FLASH_EXEC_FLASHINFER_ROOT to the flashinfer/data directory from flashinfer-python 0.7.4.")
endif()
add_library(flash_hopper_kernels OBJECT src/hopper.cu)
set_target_properties(flash_hopper_kernels PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES
                      POSITION_INDEPENDENT_CODE ON CUDA_ARCHITECTURES OFF)
target_compile_options(flash_hopper_kernels PRIVATE
  -arch=sm_90a --expt-relaxed-constexpr --expt-extended-lambda)
target_include_directories(flash_hopper_kernels PRIVATE include)
# The wheel's CCCL headers must precede those in the CUDA toolkit.
foreach(path IN ITEMS cccl/libcudacxx/include cccl/cub cccl/thrust include cutlass/include
                      cutlass/tools/util/include spdlog/include)
  target_include_directories(flash_hopper_kernels PRIVATE "${FLASH_EXEC_FLASHINFER_ROOT}/${path}")
endforeach()
target_sources(flash_qwen PRIVATE src/sample.cu $<TARGET_OBJECTS:flash_hopper_kernels>)
target_compile_definitions(flash_qwen PRIVATE FLASH_HOPPER FLASH_COMPOSE)
target_link_libraries(flash_qwen PRIVATE CUDA::cuda_driver)
