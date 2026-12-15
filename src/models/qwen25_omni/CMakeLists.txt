# PyTorch supplies the model graphs. This target needs the CUDA driver
# headers and library but does not compile a second copy of the kernels.
if(NOT TARGET CUDA::cuda_driver)
  find_package(CUDAToolkit REQUIRED)
endif()
add_library(flash_omni SHARED cuda.cpp)
target_link_libraries(flash_omni PRIVATE FlashExec::engine CUDA::cuda_driver)
set(package "${PROJECT_BINARY_DIR}/qwen25_omni")
set_target_properties(flash_omni PROPERTIES PREFIX "" OUTPUT_NAME _pipeline
                      LIBRARY_OUTPUT_DIRECTORY "${package}")
set(modules __init__.py __main__.py decoder.py waveform.py runtime.py)
foreach(module IN LISTS modules)
  configure_file("${module}" "${package}/${module}" COPYONLY)
endforeach()
if(FLASH_EXEC_INSTALL)
  set(destination "${CMAKE_INSTALL_LIBDIR}/flash-exec/qwen25_omni")
  install(TARGETS flash_omni LIBRARY DESTINATION "${destination}")
  install(FILES ${modules} DESTINATION "${destination}")
endif()
