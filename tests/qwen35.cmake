if(TARGET bench-verify AND FLASH_EXEC_MANUAL_VERIFICATION)
  add_test(NAME verification-control COMMAND test-verification --manual)
  set_tests_properties(verification-control PROPERTIES TIMEOUT 30)
endif()

set(FLASH_EXEC_TEST_QWEN35 "" CACHE FILEPATH "Optional Qwen3.5-0.8B FX35 checkpoint")
if(FLASH_EXEC_TEST_QWEN35 OR FLASH_EXEC_TEST_ATTENTION)
  add_executable(test-gated-delta gated_delta.cu)
  target_include_directories(test-gated-delta PRIVATE "${PROJECT_SOURCE_DIR}/src"
                                                      "${PROJECT_SOURCE_DIR}/include")
  target_link_libraries(test-gated-delta PRIVATE CUDA::cudart CUDA::cublas)
  set_target_properties(test-gated-delta PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
  add_test(NAME gated-delta COMMAND test-gated-delta)
  set_tests_properties(gated-delta PROPERTIES TIMEOUT 30 RUN_SERIAL TRUE)
  if(FLASH_EXEC_BACKEND STREQUAL "hopper")
    add_executable(test-paired-attention paired_attention.cu)
    target_include_directories(test-paired-attention PRIVATE "${PROJECT_SOURCE_DIR}/src"
                                                            "${PROJECT_SOURCE_DIR}/include")
    target_link_libraries(test-paired-attention PRIVATE CUDA::cudart CUDA::cublas)
    set_target_properties(test-paired-attention PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
    add_test(NAME paired-attention COMMAND test-paired-attention)
    set_tests_properties(paired-attention PROPERTIES TIMEOUT 30 RUN_SERIAL TRUE)
  endif()
endif()
if(FLASH_EXEC_TEST_QWEN35)
  if(TARGET choose-city)
    add_test(NAME composed-inference COMMAND choose-city "${FLASH_EXEC_TEST_QWEN35}")
    set_tests_properties(composed-inference PROPERTIES TIMEOUT 60 RUN_SERIAL TRUE)
  endif()
  add_executable(test-qwen35 qwen35.cpp)
  target_link_libraries(test-qwen35 PRIVATE FlashExec::qwen)
  target_compile_options(test-qwen35 PRIVATE -UNDEBUG)
  add_test(NAME qwen35 COMMAND test-qwen35 "${FLASH_EXEC_TEST_QWEN35}")
  set_tests_properties(qwen35 PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
  if(TARGET bench-verify)
    add_test(NAME bench-verify COMMAND bench-verify "${FLASH_EXEC_TEST_QWEN35}"
      "${PROJECT_SOURCE_DIR}/benchmarks/qwen35.ids" 1)
    if(FLASH_EXEC_MANUAL_VERIFICATION)
      add_test(NAME paired-join COMMAND bench-verify --compare-joins "${FLASH_EXEC_TEST_QWEN35}"
        "${PROJECT_SOURCE_DIR}/benchmarks/qwen35.ids" 2)
      set_tests_properties(paired-join PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
    endif()
    add_test(NAME replay-qwen35 COMMAND bench-replay --qwen35 "${FLASH_EXEC_TEST_QWEN35}"
      "${PROJECT_SOURCE_DIR}/benchmarks/qwen35.ids" 12)
    add_test(NAME arrivals-qwen35 COMMAND bench-replay --arrivals
      "${PROJECT_SOURCE_DIR}/benchmarks/arrivals.us" --qwen35
      "${FLASH_EXEC_TEST_QWEN35}" "${PROJECT_SOURCE_DIR}/benchmarks/qwen35.ids" 12)
    add_test(NAME refill-qwen35 COMMAND bench-replay --compare-refill 2 --qwen35
      "${FLASH_EXEC_TEST_QWEN35}" "${PROJECT_SOURCE_DIR}/benchmarks/qwen35.ids" 12)
    add_test(NAME runtime-clients-qwen35 COMMAND bench-replay --clients 3 --poll-us 50 --prefill-delay-steps 2
      --limits 5 1020 1024 --repeat 2 --qwen35 "${FLASH_EXEC_TEST_QWEN35}"
      "${PROJECT_SOURCE_DIR}/benchmarks/qwen35.ids" 12)
    set_tests_properties(bench-verify replay-qwen35 arrivals-qwen35 refill-qwen35 runtime-clients-qwen35
      PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
  endif()
  if(TARGET flash_stream)
    find_package(Python3 3.10 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
      add_test(NAME qwen35-asyncio COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen35_asyncio.py"
        "$<TARGET_FILE:flash_stream>" "${FLASH_EXEC_TEST_QWEN35}")
      set_tests_properties(qwen35-asyncio PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
    endif()
  endif()
endif()
