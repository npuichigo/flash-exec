cmake_minimum_required(VERSION 3.24)
project(FlashExecConsumer LANGUAGES CXX)

find_package(FlashExec CONFIG REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE FlashExec::qwen)
