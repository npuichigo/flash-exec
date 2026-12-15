set(host_tests arrivals continuous engine frames omni readback refill scheduler token_stream tts verification)
if(TARGET flash_qwen)
  list(APPEND host_tests operators trace)
endif()

foreach(name IN LISTS host_tests)
  add_executable(test-${name} ${name}.cpp)
  target_link_libraries(test-${name} PRIVATE FlashExec::engine)
  # These tests use assertions, including in Release builds.
  target_compile_options(test-${name} PRIVATE -UNDEBUG)
  add_test(NAME ${name} COMMAND test-${name})
  set_tests_properties(${name} PROPERTIES TIMEOUT 30)
endforeach()

if(TARGET first-token)
  add_test(NAME first-token COMMAND first-token)
  add_test(NAME failed-producer COMMAND first-token --fail)
  set_tests_properties(first-token failed-producer PROPERTIES TIMEOUT 10)
endif()

if(TARGET FlashExec::hopper_attention)
  option(FLASH_EXEC_TEST_ATTENTION "Run a weight-free paged attention check on a local H100" OFF)
  if(FLASH_EXEC_TEST_ATTENTION)
    add_executable(test-attention attention.cpp)
    target_link_libraries(test-attention PRIVATE FlashExec::hopper_attention)
    add_test(NAME attention COMMAND test-attention)
    set_tests_properties(attention PROPERTIES TIMEOUT 30 RUN_SERIAL TRUE)
  endif()
endif()

if(TARGET flash_qwen)
  include(qwen3.cmake)
  if(flash_needs_cuda AND FLASH_EXEC_BUILD_QWEN35)
    include(qwen35.cmake)
  endif()
endif()

if(TARGET flash_omni)
  set(FLASH_EXEC_TEST_OMNI "" CACHE PATH "Optional local Qwen2.5-Omni-3B snapshot")
  if(FLASH_EXEC_TEST_OMNI)
    find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
    add_test(NAME omni-checkpoint COMMAND "${Python3_EXECUTABLE}"
             "${CMAKE_CURRENT_SOURCE_DIR}/omni_gpu.py" "${FLASH_EXEC_TEST_OMNI}")
    set_tests_properties(omni-checkpoint PROPERTIES TIMEOUT 240 RUN_SERIAL TRUE
                         ENVIRONMENT "PYTHONPATH=${PROJECT_BINARY_DIR}")
  endif()
endif()

if(TARGET flash_tts)
  set(FLASH_EXEC_TEST_TTS "" CACHE PATH "Optional local Qwen3-TTS-12Hz-0.6B-CustomVoice snapshot")
  if(FLASH_EXEC_TEST_TTS)
    find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
    add_test(NAME tts-checkpoint COMMAND "${Python3_EXECUTABLE}"
             "${CMAKE_CURRENT_SOURCE_DIR}/tts_gpu.py" "${FLASH_EXEC_TEST_TTS}")
    set_tests_properties(tts-checkpoint PROPERTIES TIMEOUT 240 RUN_SERIAL TRUE
                         ENVIRONMENT "PYTHONPATH=${PROJECT_BINARY_DIR}")
  endif()
  if(FLASH_EXEC_BACKEND MATCHES "^(cuda|hopper)$")
    set(FLASH_EXEC_TEST_TTS_CUDA "" CACHE PATH "Local CustomVoice snapshot for native CUDA tests")
    if(FLASH_EXEC_TEST_TTS_CUDA)
      find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
      add_test(NAME tts-native COMMAND "${Python3_EXECUTABLE}"
               "${CMAKE_CURRENT_SOURCE_DIR}/tts_gpu.py" "${FLASH_EXEC_TEST_TTS_CUDA}" cuda)
      set_tests_properties(tts-native PROPERTIES TIMEOUT 240 RUN_SERIAL TRUE
                           ENVIRONMENT "PYTHONPATH=${PROJECT_BINARY_DIR}")
    endif()
  endif()
endif()
