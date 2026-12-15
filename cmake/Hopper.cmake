# FlashInfer ships prefill kernels and their pinned C++ headers together.
set(FLASH_EXEC_FLASHINFER_ROOT "" CACHE PATH "Path to the flashinfer/data directory")
set(flash_epilogue "${FLASH_EXEC_FLASHINFER_ROOT}/include/flashinfer/attention/hopper/epilogue.cuh")
if(NOT EXISTS "${flash_epilogue}")
  message(FATAL_ERROR "Set FLASH_EXEC_FLASHINFER_ROOT to the flashinfer/data directory from flashinfer-python 0.7.7.")
endif()

# flashinfer-ai/flashinfer#6160. Both arrive and sync counted the same
# warps, allowing reads of a partially written attention result. Check
# the source so a checkout with the fix backported also works.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${flash_epilogue}")
file(READ "${flash_epilogue}" flash_epilogue_source)
string(REGEX REPLACE "[ \t\r\n]+" "" flash_epilogue_source "${flash_epilogue_source}")
string(FIND "${flash_epilogue_source}"
       "NamedBarrier::arrive(NUM_MMA_THREADS,cutlass::arch::ReservedNamedBarriers::EpilogueBarrier)"
       flash_double_arrival)
if(NOT flash_double_arrival EQUAL -1)
  message(FATAL_ERROR
    "These FlashInfer Hopper headers can produce incorrect prefill results. "
    "Use flashinfer-python 0.7.7 or headers with https://github.com/flashinfer-ai/flashinfer/pull/6160 "
    "and update FLASH_EXEC_FLASHINFER_ROOT.")
endif()
unset(flash_epilogue_source)

# Each consumer embeds the same precompiled objects. The vendor headers
# and their conflicting CUTLASS versions stay private to each provider.
add_library(flash_hopper_attention INTERFACE)
add_library(FlashExec::hopper_attention ALIAS flash_hopper_attention)
target_compile_features(flash_hopper_attention INTERFACE cxx_std_20)
target_include_directories(flash_hopper_attention INTERFACE include src)
target_link_libraries(flash_hopper_attention INTERFACE CUDA::cudart)

function(flash_add_provider target)
  add_library(${target} OBJECT ${ARGN})
  set_target_properties(${target} PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES
                        POSITION_INDEPENDENT_CODE ON CUDA_ARCHITECTURES OFF)
  target_compile_options(${target} PRIVATE
    -arch=sm_90a --expt-relaxed-constexpr --expt-extended-lambda)
  target_include_directories(${target} PRIVATE include)
  target_sources(flash_hopper_attention INTERFACE $<TARGET_OBJECTS:${target}>)
endfunction()

flash_add_provider(flash_hopper_kernels src/cuda/attention/flashinfer.cu)
# The wheel's CCCL headers must precede those in the CUDA toolkit.
foreach(path IN ITEMS cccl/libcudacxx/include cccl/cub cccl/thrust include cutlass/include
                      cutlass/tools/util/include spdlog/include)
  target_include_directories(flash_hopper_kernels PRIVATE "${FLASH_EXEC_FLASHINFER_ROOT}/${path}")
endforeach()

# Compile providers in separate translation units. In particular, the
# FlashAttention source and the FlashInfer wheel pin different CUTLASS trees.
set(FLASH_EXEC_FLASH_ATTENTION_ROOT "" CACHE PATH
    "Optional flash-attention source checkout including csrc/cutlass")
set(FLASH_EXEC_XQA_GROUP "0" CACHE STRING "Optional FlashInfer XQA query heads per KV head (0, 2, 4)")
set_property(CACHE FLASH_EXEC_XQA_GROUP PROPERTY STRINGS 0 2 4)

if(FLASH_EXEC_FLASH_ATTENTION_ROOT)
  set(flash_fa3 "${FLASH_EXEC_FLASH_ATTENTION_ROOT}")
  foreach(path IN ITEMS hopper/flash_prepare_scheduler.cu hopper/flash_fwd_launch_template.h
                        csrc/cutlass/include/cutlass/cutlass.h)
    if(NOT EXISTS "${flash_fa3}/${path}")
      message(FATAL_ERROR "Missing ${path} in FLASH_EXEC_FLASH_ATTENTION_ROOT. Initialize csrc/cutlass.")
    endif()
  endforeach()
  flash_add_provider(flash_fa3_kernels src/cuda/attention/flash_attn.cu "${flash_fa3}/hopper/flash_prepare_scheduler.cu")
  target_include_directories(flash_fa3_kernels PRIVATE "${flash_fa3}/hopper" "${flash_fa3}/csrc/cutlass/include")
  target_compile_definitions(flash_hopper_attention INTERFACE FLASH_FA3)
endif()

if(NOT FLASH_EXEC_XQA_GROUP MATCHES "^(0|2|4)$")
  message(FATAL_ERROR "FLASH_EXEC_XQA_GROUP must be 0 (off), 2 or 4.")
endif()
if(FLASH_EXEC_XQA_GROUP)
  set(flash_xqa "${FLASH_EXEC_FLASHINFER_ROOT}/csrc/xqa")
  if(NOT EXISTS "${flash_xqa}/mha.cu" OR NOT EXISTS "${flash_xqa}/mha.h")
    message(FATAL_ERROR "FLASH_EXEC_XQA_GROUP requires a FlashInfer wheel with csrc/xqa sources.")
  endif()
  flash_add_provider(flash_xqa_kernels src/cuda/attention/xqa.cu "${flash_xqa}/mha.cu")
  target_include_directories(flash_xqa_kernels PRIVATE "${flash_xqa}" "${FLASH_EXEC_FLASHINFER_ROOT}/include")
  target_compile_definitions(flash_xqa_kernels PRIVATE
    NDEBUG=1 BEAM_WIDTH=1 USE_INPUT_KV=0 USE_CUSTOM_BARRIER=1 TOKENS_PER_PAGE=128 HEAD_ELEMS=128
    INPUT_FP16=0 DTYPE=__nv_bfloat16 CACHE_ELEM_ENUM=0 HEAD_GRP_SIZE=${FLASH_EXEC_XQA_GROUP}
    SLIDING_WINDOW=0 LOW_PREC_OUTPUT=0 SPEC_DEC=0 MLA_WRAPPER=0 USE_SM90_MHA=0)
  target_compile_definitions(flash_hopper_attention INTERFACE FLASH_XQA)
endif()
