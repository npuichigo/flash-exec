cmake_minimum_required(VERSION 3.24)
project(FlashExec LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
option(FLASH_EXEC_BUILD_EXAMPLES "Build the example programs" ${PROJECT_IS_TOP_LEVEL})
option(FLASH_EXEC_BUILD_TESTS "Build the host test suite" ${PROJECT_IS_TOP_LEVEL})
option(FLASH_EXEC_INSTALL "Generate install rules" ${PROJECT_IS_TOP_LEVEL})
if((CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 12)
   OR (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 16))
  message(FATAL_ERROR "The bundled stdexec requires GCC 12+ or Clang 16+. Set CXX and use a fresh build directory.")
endif()

find_package(Threads REQUIRED)
add_library(flash_engine STATIC src/engine.cpp src/token_stream.cpp)
add_library(FlashExec::engine ALIAS flash_engine)
set_target_properties(flash_engine PROPERTIES EXPORT_NAME engine POSITION_INDEPENDENT_CODE ON)
target_compile_features(flash_engine PUBLIC cxx_std_20)
target_include_directories(flash_engine PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
include(cmake/Stdexec.cmake)
target_link_libraries(flash_engine PUBLIC Threads::Threads)

set(flash_needs_cuda OFF)
set(flash_needs_openmp OFF)

if(FLASH_EXEC_BUILD_EXAMPLES)
  add_executable(first-token examples/first_token.cpp)
  target_link_libraries(first-token PRIVATE FlashExec::engine)
endif()

if(FLASH_EXEC_BUILD_TESTS)
  enable_testing()
  foreach(name IN ITEMS engine frames readback token_stream)
    add_executable(test-${name} tests/${name}.cpp)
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
endif()

if(NOT FLASH_EXEC_INSTALL)
  return()
endif()
set(flash_config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/FlashExec")
install(TARGETS flash_engine EXPORT FlashExecTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/flash DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/FlashExec)
if(NOT flash_needs_stdexec)
  foreach(dir IN ITEMS stdexec exec nvexec)
    install(DIRECTORY "${flash_stdexec_dir}/include/${dir}"
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/flash-exec/vendor)
  endforeach()
  install(FILES "${flash_stdexec_dir}/LICENSE.txt"
          DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/FlashExec/stdexec)
endif()
configure_package_config_file(cmake/FlashExecConfig.cmake.in FlashExecConfig.cmake
                              INSTALL_DESTINATION "${flash_config_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/FlashExecConfig.cmake" DESTINATION "${flash_config_dir}")
install(EXPORT FlashExecTargets NAMESPACE FlashExec:: DESTINATION "${flash_config_dir}")
