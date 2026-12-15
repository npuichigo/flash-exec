# Qwen3-TTS at up to 64 concurrent clients

[Study design](../batches.md) · Values are medians of three pass statistics. All counts are totals. The last series has one pass for comparison with an earlier run.

Times are in milliseconds. First measures the first PCM bytes. Gap-free uses every arrival, and audible adds the leading silence before computing the median. Stalls counts replies that would underrun if started at the first bytes. Shared steps count completed requests' contributions to batches with other requests.

## Flash Exec CUDA

Client records for each pass [1](flash-1.csv) · [2](flash-2.csv) · [3](flash-3.csv)

| Clients | OK | Req/s | Audio s/s | First | p95 first | Gap-free | p95 gap-free | Audible | Total | Stalls |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 573/576 | 18.50 | 123.93 | 10.97 | 15.12 | 10.97 | 15.12 | 450.37 | 331.51 | 0 |
| 16 | 574/576 | 33.23 | 215.38 | 11.99 | 16.65 | 11.99 | 16.65 | 451.11 | 362.75 | 0 |
| 32 | 571/576 | 54.91 | 354.68 | 14.04 | 18.88 | 14.04 | 18.88 | 452.62 | 403.81 | 0 |
| 48 | 575/576 | 68.85 | 455.87 | 15.92 | 21.90 | 15.92 | 21.90 | 454.79 | 457.22 | 0 |
| 64 | 569/576 | 72.73 | 482.72 | 17.37 | 25.92 | 17.37 | 25.92 | 455.77 | 491.99 | 0 |

Whisper matched 2,706 of 2,862 normalized prompts exactly. It recorded 239 word edits across 45,630 reference words. 0 completed responses reached 20.48 seconds.

| Clients | Audio s/s by pass | p95 gap-free by pass |
| ---: | ---: | ---: |
| 8 | 124.52, 123.93, 123.08 | 15.74, 15.12, 14.78 |
| 16 | 216.62, 212.74, 215.38 | 17.09, 16.65, 16.03 |
| 32 | 368.11, 350.80, 354.68 | 20.27, 18.88, 17.95 |
| 48 | 455.87, 449.75, 455.98 | 28.96, 21.90, 21.89 |
| 64 | 482.72, 524.31, 459.95 | 29.00, 25.92, 24.88 |

Server counters for each pass [1](flash-1-batches.csv) · [2](flash-2-batches.csv) · [3](flash-3-batches.csv)

| Clients | Peak Talker batch | Shared Talker steps | Peak codec batch | Shared codec steps |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 8 | 98.75% | 7 | 81.88% |
| 16 | 16 | 98.90% | 10 | 93.02% |
| 32 | 32 | 99.17% | 16 | 95.40% |
| 48 | 48 | 99.39% | 18 | 96.91% |
| 64 | 64 | 99.48% | 24 | 97.08% |

## vLLM-Omni with first-audio priority

Client records for each pass [1](vllm-1.csv) · [2](vllm-2.csv) · [3](vllm-3.csv)

| Clients | OK | Req/s | Audio s/s | First | p95 first | Gap-free | p95 gap-free | Audible | Total | Stalls |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 576/576 | 21.42 | 142.66 | 15.89 | 20.62 | 40.10 | 52.08 | 479.86 | 293.61 | 576 |
| 16 | 576/576 | 36.62 | 243.72 | 16.70 | 23.30 | 54.95 | 78.77 | 493.24 | 329.26 | 576 |
| 32 | 576/576 | 55.45 | 364.08 | 20.11 | 26.46 | 90.25 | 111.42 | 532.18 | 397.38 | 576 |
| 48 | 576/576 | 65.91 | 440.52 | 22.44 | 29.76 | 124.54 | 163.41 | 564.02 | 491.87 | 576 |
| 64 | 576/576 | 73.50 | 484.19 | 25.24 | 37.48 | 145.22 | 163.79 | 586.27 | 520.99 | 576 |

Whisper matched 2,688 of 2,880 normalized prompts exactly. It recorded 339 word edits across 46,080 reference words. 7 completed responses reached 20.48 seconds.

| Clients | Audio s/s by pass | p95 gap-free by pass |
| ---: | ---: | ---: |
| 8 | 146.24, 142.66, 141.22 | 49.27, 52.08, 56.10 |
| 16 | 232.88, 251.59, 243.72 | 78.77, 62.05, 89.16 |
| 32 | 364.08, 375.50, 349.05 | 111.84, 102.92, 111.42 |
| 48 | 440.52, 411.21, 453.33 | 188.03, 132.82, 163.41 |
| 64 | 484.19, 516.11, 455.72 | 163.79, 198.17, 160.61 |

## SGLang-Omni with CuTeDSL

Client records for each pass [1](sglang-1.csv) · [2](sglang-2.csv) · [3](sglang-3.csv)

| Clients | OK | Req/s | Audio s/s | First | p95 first | Gap-free | p95 gap-free | Audible | Total | Stalls |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 576/576 | 15.78 | 105.02 | 32.55 | 50.42 | 32.55 | 50.42 | 391.67 | 397.18 | 0 |
| 16 | 576/576 | 21.79 | 141.18 | 39.55 | 83.37 | 39.55 | 83.37 | 398.87 | 562.83 | 0 |
| 32 | 576/576 | 28.08 | 188.69 | 34.42 | 195.92 | 34.42 | 195.92 | 476.86 | 843.27 | 7 |
| 48 | 576/576 | 32.23 | 208.92 | 39.43 | 283.66 | 40.09 | 283.66 | 482.88 | 1089.15 | 30 |
| 64 | 576/576 | 33.50 | 226.92 | 42.16 | 369.41 | 44.14 | 369.41 | 487.85 | 1373.56 | 95 |

Whisper matched 2,711 of 2,880 normalized prompts exactly. It recorded 361 word edits across 46,080 reference words. 9 completed responses reached 20.48 seconds.

| Clients | Audio s/s by pass | p95 gap-free by pass |
| ---: | ---: | ---: |
| 8 | 103.65, 105.69, 105.02 | 58.85, 47.13, 50.42 |
| 16 | 141.18, 146.12, 140.35 | 81.91, 85.99, 83.37 |
| 32 | 183.01, 193.65, 188.69 | 195.92, 225.84, 188.01 |
| 48 | 208.25, 208.92, 218.18 | 289.19, 282.31, 283.66 |
| 64 | 226.92, 237.62, 224.37 | 369.41, 367.92, 372.65 |

## Flash Exec CUDA with the earlier load settings

Client records for each pass [1](flash-32.csv)

| Clients | OK | Req/s | Audio s/s | First | p95 first | Gap-free | p95 gap-free | Audible | Total | Stalls |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 95/96 | 3.59 | 23.39 | 7.90 | 8.96 | 7.90 | 8.96 | 447.59 | 207.52 | 0 |
| 2 | 96/96 | 5.44 | 36.30 | 11.14 | 12.41 | 11.14 | 12.41 | 450.81 | 299.43 | 0 |
| 4 | 96/96 | 10.15 | 66.77 | 10.59 | 14.98 | 10.59 | 14.98 | 449.84 | 316.71 | 0 |
| 8 | 96/96 | 18.41 | 120.56 | 11.04 | 15.51 | 11.04 | 15.51 | 449.76 | 331.30 | 0 |
| 12 | 96/96 | 24.53 | 165.04 | 11.50 | 15.75 | 11.50 | 15.75 | 450.51 | 356.30 | 0 |
| 16 | 95/96 | 31.08 | 205.19 | 12.07 | 17.28 | 12.07 | 17.28 | 451.75 | 367.16 | 0 |
| 24 | 95/96 | 37.78 | 250.97 | 12.93 | 17.67 | 12.93 | 17.67 | 453.08 | 369.44 | 0 |
| 32 | 95/96 | 45.05 | 292.79 | 15.52 | 21.70 | 15.52 | 21.70 | 455.41 | 407.74 | 0 |

Whisper matched 717 of 764 normalized prompts exactly. It recorded 70 word edits across 12,168 reference words. 0 completed responses reached 20.48 seconds.

Server counters for each pass [1](flash-32-batches.csv)

| Clients | Peak Talker batch | Shared Talker steps | Peak codec batch | Shared codec steps |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0.00% | 1 | 0.00% |
| 2 | 2 | 95.15% | 2 | 18.10% |
| 4 | 4 | 97.81% | 4 | 43.12% |
| 8 | 8 | 98.21% | 6 | 79.56% |
| 12 | 12 | 98.65% | 8 | 87.72% |
| 16 | 16 | 98.92% | 8 | 92.67% |
| 24 | 24 | 99.14% | 12 | 94.60% |
| 32 | 32 | 99.41% | 16 | 96.07% |
