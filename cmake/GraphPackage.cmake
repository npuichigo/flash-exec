# Build a Python package that owns graphs and a native adapter that borrows them.
function(flash_graph_package target name)
  if(NOT TARGET CUDA::cuda_driver)
    find_package(CUDAToolkit REQUIRED)
  endif()
  add_library(${target} SHARED cuda.cpp)
  target_link_libraries(${target} PRIVATE FlashExec::engine CUDA::cuda_driver)
  set(package "${PROJECT_BINARY_DIR}/${name}")
  set_target_properties(${target} PROPERTIES PREFIX "" OUTPUT_NAME _pipeline
                        LIBRARY_OUTPUT_DIRECTORY "${package}")
  set(package_files)
  foreach(module IN LISTS ARGN)
    get_filename_component(filename "${module}" NAME)
    configure_file("${module}" "${package}/${filename}" COPYONLY)
    # Source archives have fixed timestamps. Install the tested build copies
    # so CMake sees the new modification times when upgrading the package.
    list(APPEND package_files "${package}/${filename}")
  endforeach()
  if(FLASH_EXEC_INSTALL)
    set(destination "${CMAKE_INSTALL_LIBDIR}/flash-exec/${name}")
    install(TARGETS ${target} LIBRARY DESTINATION "${destination}")
    install(FILES ${package_files} DESTINATION "${destination}")
  endif()
endfunction()
