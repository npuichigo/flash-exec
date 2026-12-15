include(CMakePackageConfigHelpers)

if(TARGET flash-exec)
  install(TARGETS flash-exec RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
if(TARGET flash_stream)
  install(TARGETS flash_stream LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/flash-exec)
  install(FILES tools/flash_stream.py DESTINATION ${CMAKE_INSTALL_LIBDIR}/flash-exec)
endif()

set(flash_config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/FlashExec")
install(TARGETS ${flash_install_targets} EXPORT FlashExecTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        FILE_SET HEADERS DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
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
