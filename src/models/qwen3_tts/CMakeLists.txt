flash_graph_package(flash_tts qwen3_tts
                    __init__.py __main__.py talk.py torch_backend.py runtime.py
                    cuda_backend.py weights.py ../../speech/batching.py ../../speech/torch_graph.py)
target_sources(flash_tts PRIVATE batch.cpp)

if(FLASH_EXEC_BACKEND MATCHES "^(cuda|hopper)$")
  target_sources(flash_tts PRIVATE native/backend.cu)
  target_link_libraries(flash_tts PRIVATE CUDA::cudart CUDA::cublas)
  set_target_properties(flash_tts PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES
                        CUDA_RUNTIME_LIBRARY Shared)
  if(TARGET flash_projections)
    target_sources(flash_tts PRIVATE $<TARGET_OBJECTS:flash_projections>)
    target_compile_definitions(flash_tts PRIVATE FLASH_TTS_HOPPER)
  endif()
endif()
