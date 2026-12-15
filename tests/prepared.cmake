# Each prepared graph must serve the very first request for its width.
# Also check an unused bucket to catch accidental warmup launches.
foreach(mode IN ITEMS --prepare --prepare-raw)
  execute_process(COMMAND "${MIXED}" "${WEIGHTS}" "${mode}"
    ERROR_VARIABLE trace RESULT_VARIABLE status)
  if(NOT status STREQUAL "0")
    message(FATAL_ERROR "${mode} failed\n${trace}")
  endif()
  foreach(pair IN ITEMS "96:5" "128:0" "160:1" "192:1" "224:1" "256:1" "320:4"
                        "384:1" "448:1" "512:1" "576:2" "640:1" "704:1" "768:1"
                        "896:3" "1009:2")
    string(REPLACE ":" ";" fields "${pair}")
    list(GET fields 0 width)
    list(GET fields 1 count)
    if(NOT trace MATCHES "graph=backbone rows=${width} mixed=1 replays=${count}([\r\n]|$)")
      message(FATAL_ERROR "unexpected replay count for ${mode} at ${width} rows\n${trace}")
    endif()
  endforeach()
endforeach()
