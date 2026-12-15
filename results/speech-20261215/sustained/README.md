# Longer Qwen3-TTS runs

[Study and reproduction](../sustained.md) · [Rebuild](../sustained.py)

Each pass has 768 measured requests per load. Unseeded comparisons
use three passes per profile. The separate fixed-seed comparison uses
two passes per policy. Counts include all passes. Rates and latencies
are medians of pass statistics. Latencies are in milliseconds.

First is median time to the first PCM bytes. Start is median gap-free
start. Audible adds leading silence to gap-free start per request. Full
is the median time to receive a complete response. Gaps counts replies
where playback at first PCM would have stalled.

## 32 clients

| Profile | Complete | Req/s | Audio s/s | First | Start | p95 start | Audible | Full | Gaps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flash Exec · separate prompts | 2,292/2,304 | 61.54 | 405.38 | 13.45 | 13.45 | 18.11 | 452.59 | 401.0 | 0 |
| Flash Exec · mixed prompts | 2,296/2,304 | 66.03 | 433.75 | 17.46 | 17.46 | 21.61 | 456.39 | 369.9 | 0 |
| vLLM-Omni · fused | 2,304/2,304 | 62.88 | 418.09 | 22.69 | 81.26 | 105.75 | 520.72 | 395.0 | 2,304 |
| vLLM-Omni · first audio | 2,304/2,304 | 61.81 | 407.37 | 20.17 | 86.32 | 111.12 | 525.85 | 405.7 | 2,302 |
| vLLM-Omni · two stages with MPS | 2,304/2,304 | 39.44 | 263.38 | 28.68 | 185.54 | 205.63 | 625.93 | 631.8 | 2,304 |
| SGLang-Omni · CuTeDSL | 2,304/2,304 | 29.28 | 194.40 | 32.71 | 32.71 | 46.82 | 471.21 | 881.5 | 5 |
| Separate · fixed seeds | 1,532/1,536 | 61.38 | 402.78 | 14.65 | 14.65 | 19.93 | 453.68 | 410.7 | 0 |
| Mixed · fixed seeds | 1,532/1,536 | 66.50 | 434.70 | 16.86 | 16.86 | 21.38 | 456.00 | 370.7 | 5 |

## 64 clients

| Profile | Complete | Req/s | Audio s/s | First | Start | p95 start | Audible | Full | Gaps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flash Exec · separate prompts | 2,294/2,304 | 97.10 | 638.40 | 17.48 | 17.48 | 23.24 | 456.02 | 491.4 | 3 |
| Flash Exec · mixed prompts | 2,293/2,304 | 101.96 | 673.87 | 23.12 | 23.12 | 27.87 | 460.44 | 444.5 | 0 |
| vLLM-Omni · fused | 2,304/2,304 | 92.87 | 615.01 | 30.52 | 132.57 | 180.69 | 575.18 | 521.3 | 2,304 |
| vLLM-Omni · first audio | 2,304/2,304 | 93.49 | 620.71 | 24.98 | 132.04 | 213.98 | 572.33 | 519.7 | 2,304 |
| vLLM-Omni · two stages with MPS | 2,304/2,304 | 53.83 | 359.08 | 32.04 | 374.70 | 414.85 | 816.33 | 934.6 | 2,304 |
| SGLang-Omni · CuTeDSL | 2,304/2,304 | 35.58 | 238.47 | 36.85 | 37.09 | 153.97 | 476.98 | 1406.7 | 78 |
| Separate · fixed seeds | 1,529/1,536 | 93.33 | 621.03 | 18.17 | 18.17 | 24.48 | 456.95 | 498.6 | 0 |
| Mixed · fixed seeds | 1,528/1,536 | 104.39 | 689.02 | 22.66 | 22.66 | 27.15 | 461.11 | 440.6 | 0 |

## Same duration cutoff on all servers

Count only HTTP successes shorter than 20.48 seconds. Elapsed time
still includes all attempts. Compare these values with the tables
above to see how different responses at the frame limit affect rates.

| Clients | Profile | Below cap | Replies/s | Audio s/s |
| ---: | --- | ---: | ---: | ---: |
| 32 | Flash Exec · separate prompts | 2,292/2,304 | 61.54 | 405.38 |
| 32 | Flash Exec · mixed prompts | 2,296/2,304 | 66.03 | 433.75 |
| 32 | vLLM-Omni · fused | 2,293/2,304 | 62.64 | 413.06 |
| 32 | vLLM-Omni · first audio | 2,297/2,304 | 61.57 | 404.82 |
| 32 | vLLM-Omni · two stages with MPS | 2,294/2,304 | 39.34 | 261.27 |
| 32 | SGLang-Omni · CuTeDSL | 2,299/2,304 | 29.16 | 192.40 |
| 32 | Separate · fixed seeds | 1,532/1,536 | 61.38 | 402.78 |
| 32 | Mixed · fixed seeds | 1,532/1,536 | 66.50 | 434.70 |
| 64 | Flash Exec · separate prompts | 2,294/2,304 | 97.10 | 638.40 |
| 64 | Flash Exec · mixed prompts | 2,293/2,304 | 101.96 | 673.87 |
| 64 | vLLM-Omni · fused | 2,297/2,304 | 92.63 | 610.06 |
| 64 | vLLM-Omni · first audio | 2,296/2,304 | 93.13 | 613.23 |
| 64 | vLLM-Omni · two stages with MPS | 2,297/2,304 | 53.55 | 353.33 |
| 64 | SGLang-Omni · CuTeDSL | 2,290/2,304 | 35.35 | 233.72 |
| 64 | Separate · fixed seeds | 1,529/1,536 | 93.33 | 621.03 |
| 64 | Mixed · fixed seeds | 1,528/1,536 | 104.39 | 689.02 |

## Per-pass records

Follow a request or batch link to download a gzip-compressed CSV.
The request logs include chunk arrival times and byte counts,
audio digests, transcripts and failure classes. The batch logs show
the policy, slot and counts for every Flash Exec completion.
The maximum batch widths are per Talker and codec launch.

### Flash Exec · separate prompts

Whisper matched 4,337 of 4,586 normalized prompts exactly. It recorded 356 word edits across 73,110 reference words. 0 completed responses reached 20.48 seconds.

Errors included 22 IncompleteRead.

| Logs | Clients | Complete | Req/s | Audio s/s | First | p95 first | Start | p95 start | Full | Max widths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [Requests 1](flash-1.csv.gz) · [Batches](flash-1-batches.csv.gz) | 32 | 763 | 61.16 | 405.38 | 13.23 | 18.28 | 13.23 | 18.28 | 404.0 | 32 / 16 |
| [Requests 1](flash-1.csv.gz) · [Batches](flash-1-batches.csv.gz) | 64 | 765 | 98.13 | 641.63 | 17.48 | 23.06 | 17.48 | 23.06 | 493.6 | 64 / 31 |
| [Requests 2](flash-2.csv.gz) · [Batches](flash-2-batches.csv.gz) | 32 | 764 | 61.54 | 402.15 | 13.45 | 17.96 | 13.45 | 17.96 | 400.1 | 32 / 19 |
| [Requests 2](flash-2.csv.gz) · [Batches](flash-2-batches.csv.gz) | 64 | 766 | 97.10 | 638.40 | 17.28 | 23.87 | 17.32 | 23.87 | 487.3 | 64 / 29 |
| [Requests 3](flash-3.csv.gz) · [Batches](flash-3-batches.csv.gz) | 32 | 765 | 61.67 | 406.01 | 13.48 | 18.11 | 13.48 | 18.11 | 401.0 | 32 / 18 |
| [Requests 3](flash-3.csv.gz) · [Batches](flash-3-batches.csv.gz) | 64 | 763 | 96.45 | 631.96 | 17.55 | 23.24 | 17.55 | 23.24 | 491.4 | 64 / 28 |

### Flash Exec · mixed prompts

Whisper matched 4,341 of 4,589 normalized prompts exactly. It recorded 332 word edits across 73,290 reference words. 0 completed responses reached 20.48 seconds.

Errors included 19 IncompleteRead.

| Logs | Clients | Complete | Req/s | Audio s/s | First | p95 first | Start | p95 start | Full | Max widths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [Requests 1](mixed-1.csv.gz) · [Batches](mixed-1-batches.csv.gz) | 32 | 765 | 64.49 | 425.94 | 17.06 | 21.53 | 17.06 | 21.53 | 374.3 | 32 / 19 |
| [Requests 1](mixed-1.csv.gz) · [Batches](mixed-1-batches.csv.gz) | 64 | 766 | 106.49 | 699.95 | 23.12 | 27.93 | 23.12 | 27.93 | 442.5 | 64 / 30 |
| [Requests 2](mixed-2.csv.gz) · [Batches](mixed-2-batches.csv.gz) | 32 | 765 | 66.19 | 433.75 | 18.31 | 21.98 | 18.31 | 21.98 | 369.9 | 32 / 19 |
| [Requests 2](mixed-2.csv.gz) · [Batches](mixed-2-batches.csv.gz) | 64 | 764 | 101.96 | 673.87 | 23.83 | 27.87 | 23.83 | 27.87 | 451.1 | 64 / 29 |
| [Requests 3](mixed-3.csv.gz) · [Batches](mixed-3-batches.csv.gz) | 32 | 766 | 66.03 | 437.73 | 17.46 | 21.61 | 17.46 | 21.61 | 367.9 | 32 / 21 |
| [Requests 3](mixed-3.csv.gz) · [Batches](mixed-3-batches.csv.gz) | 64 | 763 | 100.68 | 664.38 | 22.70 | 27.21 | 22.70 | 27.21 | 444.5 | 64 / 36 |

### vLLM-Omni · fused

Whisper matched 4,348 of 4,608 normalized prompts exactly. It recorded 678 word edits across 73,728 reference words. 18 completed responses reached 20.48 seconds.

| Logs | Clients | Complete | Req/s | Audio s/s | First | p95 first | Start | p95 start | Full | Max widths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [Requests 1](vllm-1.csv.gz) | 32 | 768 | 61.96 | 414.11 | 24.45 | 32.36 | 84.93 | 105.75 | 407.9 | – |
| [Requests 1](vllm-1.csv.gz) | 64 | 768 | 92.87 | 615.01 | 31.85 | 49.54 | 132.57 | 189.18 | 521.3 | – |
| [Requests 2](vllm-2.csv.gz) | 32 | 768 | 64.11 | 423.42 | 22.62 | 31.60 | 78.15 | 110.54 | 392.7 | – |
| [Requests 2](vllm-2.csv.gz) | 64 | 768 | 89.91 | 601.18 | 30.52 | 44.63 | 134.55 | 180.69 | 537.7 | – |
| [Requests 3](vllm-3.csv.gz) | 32 | 768 | 62.88 | 418.09 | 22.69 | 29.71 | 81.26 | 100.52 | 395.0 | – |
| [Requests 3](vllm-3.csv.gz) | 64 | 768 | 93.94 | 618.83 | 29.55 | 38.12 | 128.32 | 164.05 | 514.1 | – |

### vLLM-Omni · first audio

Whisper matched 4,321 of 4,608 normalized prompts exactly. It recorded 605 word edits across 73,728 reference words. 15 completed responses reached 20.48 seconds.

| Logs | Clients | Complete | Req/s | Audio s/s | First | p95 first | Start | p95 start | Full | Max widths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [Requests 1](first-1.csv.gz) | 32 | 768 | 61.81 | 407.37 | 20.16 | 26.86 | 87.27 | 111.12 | 407.5 | – |
| [Requests 1](first-1.csv.gz) | 64 | 768 | 92.50 | 614.76 | 24.85 | 33.37 | 134.15 | 213.98 | 527.0 | – |
| [Requests 2](first-2.csv.gz) | 32 | 768 | 61.96 | 410.16 | 20.40 | 27.88 | 85.08 | 126.98 | 405.7 | – |
| [Requests 2](first-2.csv.gz) | 64 | 768 | 96.37 | 642.42 | 24.98 | 39.09 | 127.26 | 158.42 | 505.0 | – |
| [Requests 3](first-3.csv.gz) | 32 | 768 | 61.22 | 406.45 | 20.17 | 27.70 | 86.32 | 110.63 | 404.4 | – |
| [Requests 3](first-3.csv.gz) | 64 | 768 | 93.49 | 620.71 | 25.85 | 39.53 | 132.04 | 215.62 | 519.7 | – |

### vLLM-Omni · two stages with MPS

Whisper matched 4,327 of 4,608 normalized prompts exactly. It recorded 720 word edits across 73,728 reference words. 17 completed responses reached 20.48 seconds.

| Logs | Clients | Complete | Req/s | Audio s/s | First | p95 first | Start | p95 start | Full | Max widths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [Requests 1](mps-1.csv.gz) | 32 | 768 | 39.44 | 263.38 | 28.71 | 35.07 | 185.54 | 204.86 | 631.8 | – |
| [Requests 1](mps-1.csv.gz) | 64 | 768 | 54.97 | 361.76 | 32.04 | 43.64 | 374.70 | 414.85 | 934.6 | – |
| [Requests 2](mps-2.csv.gz) | 32 | 768 | 39.04 | 261.66 | 28.43 | 35.92 | 193.86 | 217.24 | 649.4 | – |
| [Requests 2](mps-2.csv.gz) | 64 | 768 | 53.83 | 359.08 | 31.69 | 39.71 | 372.03 | 408.26 | 932.9 | – |
| [Requests 3](mps-3.csv.gz) | 32 | 768 | 40.48 | 266.70 | 28.68 | 35.87 | 184.46 | 205.63 | 628.4 | – |
| [Requests 3](mps-3.csv.gz) | 64 | 768 | 53.02 | 350.97 | 32.04 | 42.96 | 383.66 | 423.48 | 964.6 | – |

### SGLang-Omni · CuTeDSL

Whisper matched 4,347 of 4,608 normalized prompts exactly. It recorded 587 word edits across 73,728 reference words. 19 completed responses reached 20.48 seconds.

| Logs | Clients | Complete | Req/s | Audio s/s | First | p95 first | Start | p95 start | Full | Max widths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [Requests 1](sglang-1.csv.gz) | 32 | 768 | 29.15 | 193.18 | 33.08 | 45.81 | 33.08 | 45.81 | 881.5 | – |
| [Requests 1](sglang-1.csv.gz) | 64 | 768 | 35.58 | 238.47 | 36.60 | 140.79 | 36.80 | 153.97 | 1406.7 | – |
| [Requests 2](sglang-2.csv.gz) | 32 | 768 | 29.28 | 194.40 | 32.71 | 46.82 | 32.71 | 46.82 | 884.0 | – |
| [Requests 2](sglang-2.csv.gz) | 64 | 768 | 35.32 | 235.61 | 37.11 | 63.65 | 37.13 | 127.38 | 1449.3 | – |
| [Requests 3](sglang-3.csv.gz) | 32 | 768 | 29.68 | 195.51 | 32.15 | 47.37 | 32.16 | 49.10 | 868.7 | – |
| [Requests 3](sglang-3.csv.gz) | 64 | 768 | 36.00 | 239.63 | 36.85 | 186.07 | 37.09 | 204.54 | 1385.2 | – |

### Separate · fixed seeds

Whisper matched 2,873 of 3,061 normalized prompts exactly. It recorded 294 word edits across 48,846 reference words. 0 completed responses reached 20.48 seconds.

Errors included 11 IncompleteRead.

| Logs | Clients | Complete | Req/s | Audio s/s | First | p95 first | Start | p95 start | Full | Max widths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [Requests 1](seeded-1.csv.gz) · [Batches](seeded-1-batches.csv.gz) | 32 | 766 | 60.69 | 398.27 | 15.40 | 21.27 | 15.40 | 21.27 | 416.6 | 32 / 18 |
| [Requests 1](seeded-1.csv.gz) · [Batches](seeded-1-batches.csv.gz) | 64 | 765 | 94.74 | 629.92 | 17.89 | 23.91 | 17.89 | 23.91 | 496.6 | 64 / 27 |
| [Requests 2](seeded-2.csv.gz) · [Batches](seeded-2-batches.csv.gz) | 32 | 766 | 62.07 | 407.28 | 13.90 | 18.59 | 13.90 | 18.59 | 404.8 | 32 / 15 |
| [Requests 2](seeded-2.csv.gz) · [Batches](seeded-2-batches.csv.gz) | 64 | 764 | 91.91 | 612.15 | 18.46 | 25.04 | 18.46 | 25.04 | 500.6 | 64 / 27 |

### Mixed · fixed seeds

Whisper matched 2,877 of 3,060 normalized prompts exactly. It recorded 246 word edits across 48,846 reference words. 0 completed responses reached 20.48 seconds.

Errors included 12 IncompleteRead.

| Logs | Clients | Complete | Req/s | Audio s/s | First | p95 first | Start | p95 start | Full | Max widths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [Requests 1](seeded-mixed-1.csv.gz) · [Batches](seeded-mixed-1-batches.csv.gz) | 32 | 766 | 66.02 | 434.96 | 16.77 | 21.41 | 16.77 | 21.41 | 369.9 | 32 / 15 |
| [Requests 1](seeded-mixed-1.csv.gz) · [Batches](seeded-mixed-1-batches.csv.gz) | 64 | 763 | 104.01 | 685.27 | 22.47 | 26.76 | 22.47 | 26.76 | 439.1 | 64 / 29 |
| [Requests 2](seeded-mixed-2.csv.gz) · [Batches](seeded-mixed-2-batches.csv.gz) | 32 | 766 | 66.98 | 434.44 | 16.94 | 21.32 | 16.95 | 21.34 | 371.5 | 32 / 18 |
| [Requests 2](seeded-mixed-2.csv.gz) · [Batches](seeded-mixed-2-batches.csv.gz) | 64 | 765 | 104.77 | 692.78 | 22.86 | 27.54 | 22.86 | 27.54 | 442.1 | 64 / 26 |
