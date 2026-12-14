# Reuse a parent's dependency if present. Standalone builds use the tested
# revision unless an installed package or a local checkout is requested.
option(FLASH_EXEC_USE_SYSTEM_STDEXEC "Require an installed STDEXEC package" OFF)
set(FLASH_EXEC_STDEXEC_ROOT "" CACHE PATH "Local NVIDIA/stdexec tree (with include/ and LICENSE.txt)")
set(flash_needs_stdexec OFF)
if(FLASH_EXEC_USE_SYSTEM_STDEXEC AND FLASH_EXEC_STDEXEC_ROOT)
  message(FATAL_ERROR "Choose either FLASH_EXEC_USE_SYSTEM_STDEXEC or FLASH_EXEC_STDEXEC_ROOT.")
endif()

if(FLASH_EXEC_USE_SYSTEM_STDEXEC AND NOT TARGET STDEXEC::stdexec)
  find_package(STDEXEC CONFIG REQUIRED NAMES STDEXEC stdexec)
endif()
if(TARGET STDEXEC::stdexec)
  target_link_libraries(flash_engine PUBLIC STDEXEC::stdexec)
  set(flash_needs_stdexec ON)
  message(STATUS "Flash Exec uses the provided STDEXEC::stdexec target")
  return()
endif()
if(FLASH_EXEC_USE_SYSTEM_STDEXEC)
  message(FATAL_ERROR "The STDEXEC package must provide STDEXEC::stdexec")
endif()

if(FLASH_EXEC_STDEXEC_ROOT)
  set(flash_stdexec_dir "${FLASH_EXEC_STDEXEC_ROOT}")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stdexec/include/stdexec/execution.hpp")
  # The offline source distribution contains the upstream headers and license.
  set(flash_stdexec_dir "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stdexec")
else()
  include(FetchContent)
  set(flash_stdexec_commit 3251827c2d6366e638820bbdf811eb71d02755db)
  FetchContent_Declare(flash_exec_stdexec
    URL "https://codeload.github.com/NVIDIA/stdexec/tar.gz/${flash_stdexec_commit}"
    URL_HASH SHA256=4dd4cc6ee4b224de2767be9d2346e52788561b5dc7e07b82c3c6573c7285866c
    # The headers are sufficient. Avoid configuring upstream tests and RAPIDS.
    SOURCE_SUBDIR include)
  FetchContent_MakeAvailable(flash_exec_stdexec)
  set(flash_stdexec_dir "${flash_exec_stdexec_SOURCE_DIR}")
endif()

foreach(path IN ITEMS include/stdexec/execution.hpp include/exec/finally.hpp LICENSE.txt)
  if(NOT EXISTS "${flash_stdexec_dir}/${path}")
    message(FATAL_ERROR "Missing ${path}. Set FLASH_EXEC_STDEXEC_ROOT to a complete stdexec checkout.")
  endif()
endforeach()
message(STATUS "Flash Exec uses stdexec headers from ${flash_stdexec_dir}")
target_include_directories(flash_engine SYSTEM PUBLIC
  "$<BUILD_INTERFACE:${flash_stdexec_dir}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/flash-exec/vendor>")
