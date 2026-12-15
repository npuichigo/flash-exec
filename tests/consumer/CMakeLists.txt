cmake_minimum_required(VERSION 3.24)
project(FlashExecConsumer LANGUAGES CXX)

find_package(FlashExec CONFIG REQUIRED)
enable_testing()

# Exercise the installed engine with a runner supplied by the application.
add_executable(consumer-engine ../../examples/first_token.cpp)
target_link_libraries(consumer-engine PRIVATE FlashExec::engine)
add_test(NAME external-runner COMMAND consumer-engine)
add_test(NAME external-error COMMAND consumer-engine --fail)
set_tests_properties(external-runner external-error PROPERTIES TIMEOUT 10)

if(TARGET FlashExec::qwen)
  add_executable(consumer main.cpp)
  target_link_libraries(consumer PRIVATE FlashExec::qwen)
endif()
