flash_graph_package(flash_omni qwen25_omni
                    __init__.py __main__.py decoder.py conditioning.py conditional.py waveform.py runtime.py
                    batch.py cache.py decode.py kernels.py projection.py vocoder.py
                    ../../speech/batching.py ../../speech/torch_graph.py)
target_sources(flash_omni PRIVATE batch.cpp)

if(FLASH_EXEC_BACKEND MATCHES "^(cuda|hopper)$" AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.8)
  target_sources(flash_omni PRIVATE conditional.cu projection.cu attention.cu vocoder.cu decode.cu)
  target_link_libraries(flash_omni PRIVATE CUDA::cudart)
  set_target_properties(flash_omni PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES
                        CUDA_RUNTIME_LIBRARY Shared FLASH_EXEC_CONDITIONAL ON)
endif()
