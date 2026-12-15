# Four questions keep a refill in the three-client test. The short prompts
# also fit the CPU reference backend's test budget with two warmup passes.
# Qwen3 tokenization of "The capital of <country> is".
set(prompts "${CMAKE_CURRENT_BINARY_DIR}/replay-depth.ids")
file(WRITE "${prompts}"
  "785 6722 315 9625 374\n"   # France
  "785 6722 315 9856 374\n"   # Germany
  "785 6722 315 15344 374\n"  # Italy
  "785 6722 315 6323 374\n")  # Japan
execute_process(
  COMMAND "${REPLAY}" --depth 1 --poll-us 50 --limits 8 1024 256
          --prefill-delay-steps 3 --prefill-delay-min-decode 2
          --clients 3 --repeat 1 "${WEIGHTS}" "${prompts}" 2
  OUTPUT_VARIABLE output OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\n" ";" lines "${output}")
list(POP_FRONT lines header)
list(LENGTH lines replies)
string(JSON depth GET "${header}" depth)
string(JSON poll GET "${header}" poll_us)
string(JSON clients GET "${header}" clients)
string(JSON delay GET "${header}" prefill_delay_steps)
string(JSON minimum GET "${header}" prefill_delay_min_decode)
if(NOT (depth EQUAL 1 AND poll EQUAL 50 AND clients EQUAL 3 AND replies EQUAL 4
        AND delay EQUAL 3 AND minimum EQUAL 2))
  message(FATAL_ERROR "Unexpected replay settings or reply count (${replies}) for ${header}")
endif()

# Each city is one token. The following punctuation can vary by backend.
set(cities Paris Berlin Rome Tokyo)
set(tokens 12095 19846 21718 26194)
foreach(city expected reply IN ZIP_LISTS cities tokens lines)
  string(JSON actual GET "${reply}" ids 0)
  if(NOT actual EQUAL expected)
    message(FATAL_ERROR "Expected ${city} (token ${expected}), received ${reply}")
  endif()
endforeach()
