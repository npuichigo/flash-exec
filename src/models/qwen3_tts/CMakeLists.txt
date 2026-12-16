flash_graph_package(flash_tts qwen3_tts
                    __init__.py __main__.py talk.py torch_backend.py runtime.py
                    cuda_backend.py weights.py ../../speech/batching.py ../../speech/torch_graph.py)
target_sources(flash_tts PRIVATE batch.cpp)

if(FLASH_EXEC_BACKEND MATCHES "^(cuda|hopper)$")
  target_sources(flash_tts PRIVATE native/backend.cu)
  target_link_libraries(flash_tts PRIVATE CUDA::cudart CUDA::cublas)
  set_target_properties(flash_tts PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES
                        CUDA_RUNTIME_LIBRARY Shared)
  if(FLASH_EXEC_BACKEND STREQUAL "hopper" AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.8)
    add_library(flash_projections OBJECT ../../cuda/projections.cu)
    set_target_properties(flash_projections PROPERTIES POSITION_INDEPENDENT_CODE ON
                          CUDA_ARCHITECTURES OFF CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
    target_compile_options(flash_projections PRIVATE -arch=sm_90a)
    target_sources(flash_tts PRIVATE $<TARGET_OBJECTS:flash_projections>)
    target_compile_definitions(flash_tts PRIVATE FLASH_TTS_HOPPER)
  endif()
endif()
