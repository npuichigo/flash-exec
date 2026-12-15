# Continuous batching over loopback HTTP

[Study and reproduction](../load.md) · [TTS](#qwen3-tts) · [Omni](#qwen25-omni) · [Scheduling](#scheduling-control)

Each row measures a complete sweep at a given number of clients on one
H100. Rates use all elapsed time including failed attempts. OK counts
successful responses over attempts. Audio s/s counts seconds of completed
PCM per wall second. Durations are **milliseconds** over successes,
reported as medians except for nearest-rank p95.

* **First** measures the first PCM bytes. **Active** measures arrival of
  the first complete nonquiet 10 ms block.
* **Gap-free** is the earliest playback start possible without starving
  later. **Gaps** counts responses that would have stalled if playback
  began on the first bytes.
* **Audible** estimates when the first nonquiet block would play if
  starting at the gap-free time and preserving leading silence.
* **Total** includes the full response. Text times use parsed SSE events.
  Omni matches look for the expected city or color as a word.
* **Shared steps** count per-request rows in multirow replays divided by
  all rows of that stage for successful requests. Padding is excluded.

In the client CSVs, the arrivals column stores pairs of elapsed
microseconds and PCM bytes separated by a colon. Other time columns use
the unit in the header. Request indices start at zero within a level.
TTS prompt indices refer to [TEXTS](../../../benchmarks/speech/workloads.py).
A failed attempt has timing and an exception class. Server CSVs list
successful replies in completion order, with counters for each stage.
Use the client count and audio duration distribution to compare groups.
Individual rows in the two files may appear in different orders.

## Qwen3-TTS

### Flash Exec CUDA · 32 slots

[Client records](cuda.csv)

| Clients | OK | Req/s | Audio s/s | First | p95 first | Active | Gap-free | p95 gap-free | Audible | Total | Gaps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 94/96 | 3.40 | 22.53 | 8.0 | 8.9 | 33.2 | 8.0 | 8.9 | 447.9 | 220.0 | 0 |
| 2 | 96/96 | 5.50 | 35.71 | 11.5 | 12.7 | 45.7 | 11.5 | 12.7 | 450.9 | 292.2 | 0 |
| 4 | 96/96 | 9.38 | 62.26 | 11.0 | 15.1 | 50.1 | 11.0 | 15.1 | 450.3 | 335.1 | 0 |
| 8 | 95/96 | 16.69 | 106.37 | 11.7 | 15.7 | 54.9 | 11.7 | 15.7 | 451.7 | 353.2 | 0 |
| 12 | 96/96 | 22.58 | 148.60 | 12.9 | 17.1 | 59.7 | 12.9 | 17.1 | 451.6 | 398.2 | 0 |
| 16 | 96/96 | 27.57 | 179.42 | 13.9 | 19.3 | 63.4 | 13.9 | 19.3 | 451.8 | 425.9 | 0 |
| 24 | 96/96 | 33.96 | 222.11 | 15.9 | 20.5 | 71.7 | 15.9 | 20.5 | 455.6 | 476.7 | 0 |
| 32 | 95/96 | 34.07 | 232.70 | 17.4 | 24.5 | 79.5 | 17.4 | 24.5 | 455.6 | 533.5 | 0 |

Whisper matched 729/764 normalized prompts exactly with 81 word edits across 12,168 reference words. 0 completed replies reached 20.48 s.

[Server records](cuda-batches.csv) give the largest batch and fraction of steps shared with at least one other request.

| Clients | Talker | Codec |
| ---: | ---: | ---: |
| 1 | 1 · 0.0% | 1 · 0.0% |
| 2 | 2 · 95.3% | 2 · 20.2% |
| 4 | 4 · 98.0% | 4 · 54.7% |
| 8 | 8 · 98.5% | 6 · 82.5% |
| 12 | 12 · 98.6% | 7 · 90.3% |
| 16 | 16 · 98.7% | 9 · 91.3% |
| 24 | 24 · 98.9% | 12 · 92.5% |
| 32 | 32 · 99.3% | 15 · 96.1% |

### Flash Exec PyTorch · 32 slots

[Client records](torch.csv)

| Clients | OK | Req/s | Audio s/s | First | p95 first | Active | Gap-free | p95 gap-free | Audible | Total | Gaps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96/96 | 0.99 | 6.62 | 22.2 | 23.3 | 108.9 | 22.2 | 23.3 | 462.1 | 809.3 | 0 |
| 2 | 93/96 | 1.49 | 9.43 | 26.6 | 36.6 | 138.6 | 26.6 | 36.6 | 465.8 | 996.9 | 0 |
| 4 | 96/96 | 2.52 | 16.40 | 38.2 | 53.3 | 183.8 | 38.6 | 53.3 | 479.1 | 1280.2 | 7 |
| 8 | 95/96 | 3.33 | 22.16 | 50.7 | 76.7 | 260.0 | 75.1 | 104.3 | 514.2 | 1806.7 | 87 |
| 12 | 95/96 | 3.70 | 24.26 | 75.0 | 100.0 | 357.5 | 135.4 | 176.5 | 576.2 | 2375.2 | 95 |
| 16 | 96/96 | 4.33 | 28.50 | 84.3 | 131.1 | 415.0 | 169.2 | 225.0 | 612.8 | 2948.5 | 96 |
| 24 | 96/96 | 4.73 | 30.58 | 116.4 | 192.9 | 573.0 | 267.6 | 349.7 | 708.9 | 3861.3 | 96 |
| 32 | 95/96 | 4.89 | 31.96 | 134.1 | 201.6 | 686.8 | 332.8 | 417.3 | 772.7 | 4409.5 | 95 |

Whisper matched 715/762 normalized prompts exactly with 85 word edits across 12,132 reference words. 0 completed replies reached 20.48 s.

[Server records](torch-batches.csv) give the largest batch and fraction of steps shared with at least one other request.

| Clients | Talker | Codec |
| ---: | ---: | ---: |
| 1 | 1 · 0.0% | 1 · 0.0% |
| 2 | 2 · 97.6% | 2 · 7.5% |
| 4 | 4 · 98.2% | 3 · 17.5% |
| 8 | 8 · 98.3% | 4 · 35.7% |
| 12 | 12 · 99.0% | 6 · 50.0% |
| 16 | 16 · 99.1% | 6 · 64.3% |
| 24 | 24 · 99.3% | 10 · 75.6% |
| 32 | 32 · 99.5% | 12 · 87.1% |

### vLLM-Omni fused

[Client records](vllm.csv)

| Clients | OK | Req/s | Audio s/s | First | p95 first | Active | Gap-free | p95 gap-free | Audible | Total | Gaps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96/96 | 3.26 | 21.17 | 14.4 | 16.6 | 102.4 | 22.3 | 32.9 | 462.6 | 251.9 | 96 |
| 2 | 96/96 | 6.34 | 41.08 | 16.6 | 21.3 | 105.8 | 25.7 | 36.6 | 463.6 | 253.8 | 96 |
| 4 | 96/96 | 11.16 | 79.51 | 16.6 | 19.7 | 107.6 | 27.6 | 33.2 | 465.0 | 270.0 | 96 |
| 8 | 96/96 | 21.57 | 145.95 | 16.7 | 21.8 | 113.2 | 33.2 | 43.0 | 472.1 | 288.1 | 96 |
| 12 | 96/96 | 29.84 | 191.06 | 18.8 | 24.2 | 122.5 | 42.4 | 51.7 | 482.5 | 299.0 | 96 |
| 16 | 96/96 | 34.16 | 227.21 | 18.6 | 24.4 | 126.3 | 46.3 | 57.2 | 488.1 | 304.1 | 96 |
| 24 | 96/96 | 40.50 | 275.93 | 22.6 | 33.5 | 154.0 | 74.0 | 96.7 | 516.6 | 389.5 | 96 |
| 32 | 96/96 | 43.80 | 289.10 | 24.2 | 69.7 | 167.4 | 87.4 | 142.4 | 536.9 | 410.3 | 96 |

Whisper matched 723/768 normalized prompts exactly with 94 word edits across 12,288 reference words. 4 completed replies reached 20.48 s.

### vLLM-Omni first audio priority

[Client records](vllm-first.csv)

| Clients | OK | Req/s | Audio s/s | First | p95 first | Active | Gap-free | p95 gap-free | Audible | Total | Gaps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96/96 | 3.18 | 20.93 | 13.6 | 16.6 | 104.2 | 24.2 | 33.1 | 463.0 | 250.6 | 96 |
| 2 | 96/96 | 6.22 | 40.44 | 16.4 | 19.6 | 107.7 | 27.7 | 39.2 | 468.2 | 255.3 | 96 |
| 4 | 96/96 | 11.17 | 75.73 | 15.9 | 18.5 | 113.3 | 33.3 | 43.2 | 474.7 | 271.0 | 96 |
| 8 | 96/96 | 19.23 | 132.10 | 16.3 | 20.0 | 121.7 | 41.6 | 55.8 | 482.0 | 294.1 | 96 |
| 12 | 96/96 | 28.26 | 185.52 | 17.2 | 23.0 | 130.1 | 50.0 | 65.9 | 489.8 | 316.1 | 96 |
| 16 | 96/96 | 34.02 | 228.83 | 18.0 | 29.0 | 139.8 | 59.7 | 76.3 | 497.7 | 344.7 | 96 |
| 24 | 96/96 | 41.29 | 273.18 | 20.8 | 28.1 | 167.4 | 87.4 | 111.0 | 528.2 | 406.4 | 96 |
| 32 | 96/96 | 49.72 | 324.24 | 22.1 | 30.0 | 184.7 | 104.7 | 149.9 | 543.0 | 437.2 | 96 |

Whisper matched 719/768 normalized prompts exactly with 101 word edits across 12,288 reference words. 4 completed replies reached 20.48 s.

### SGLang-Omni

[Client records](sglang.csv)

| Clients | OK | Req/s | Audio s/s | First | p95 first | Active | Gap-free | p95 gap-free | Audible | Total | Gaps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96/96 | 2.99 | 19.48 | 23.5 | 27.1 | 50.9 | 23.5 | 27.1 | 382.3 | 272.9 | 0 |
| 2 | 96/96 | 5.47 | 35.20 | 26.4 | 31.3 | 55.0 | 26.4 | 31.3 | 385.6 | 300.4 | 0 |
| 4 | 96/96 | 9.61 | 61.53 | 29.5 | 38.4 | 60.6 | 29.5 | 38.4 | 387.3 | 341.8 | 0 |
| 8 | 96/96 | 14.24 | 92.88 | 35.7 | 61.6 | 75.1 | 35.7 | 61.6 | 400.9 | 432.1 | 0 |
| 12 | 96/96 | 17.03 | 113.75 | 37.8 | 82.6 | 85.0 | 37.8 | 82.6 | 398.4 | 557.3 | 0 |
| 16 | 96/96 | 20.38 | 134.07 | 41.3 | 108.9 | 98.7 | 41.3 | 108.9 | 403.5 | 599.1 | 0 |
| 24 | 96/96 | 22.87 | 153.72 | 49.6 | 199.3 | 132.2 | 49.6 | 199.3 | 416.6 | 814.9 | 0 |
| 32 | 96/96 | 23.87 | 161.01 | 36.9 | 214.5 | 126.0 | 36.9 | 214.5 | 484.7 | 895.0 | 0 |

Whisper matched 719/768 normalized prompts exactly with 207 word edits across 12,288 reference words. 2 completed replies reached 20.48 s.

### SGLang-Omni CuTeDSL

[Client records](sglang-cute.csv)

| Clients | OK | Req/s | Audio s/s | First | p95 first | Active | Gap-free | p95 gap-free | Audible | Total | Gaps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96/96 | 3.35 | 22.30 | 23.3 | 27.6 | 48.1 | 23.3 | 27.6 | 383.1 | 240.2 | 0 |
| 2 | 96/96 | 6.22 | 40.55 | 26.6 | 35.0 | 51.3 | 26.6 | 35.0 | 387.5 | 253.6 | 0 |
| 4 | 96/96 | 10.60 | 68.13 | 29.8 | 38.4 | 57.2 | 29.8 | 38.4 | 388.9 | 306.4 | 0 |
| 8 | 96/96 | 15.69 | 102.56 | 32.1 | 59.7 | 67.5 | 32.1 | 59.7 | 391.4 | 392.6 | 0 |
| 12 | 96/96 | 19.30 | 123.59 | 36.9 | 75.2 | 80.0 | 36.9 | 75.2 | 399.2 | 490.4 | 0 |
| 16 | 96/96 | 20.21 | 129.74 | 42.8 | 103.5 | 98.3 | 42.8 | 103.5 | 406.5 | 602.8 | 0 |
| 24 | 96/96 | 23.98 | 153.24 | 50.0 | 164.7 | 119.1 | 50.0 | 164.7 | 412.0 | 744.6 | 0 |
| 32 | 96/96 | 24.29 | 162.88 | 38.5 | 212.0 | 135.6 | 38.5 | 212.0 | 483.4 | 897.7 | 0 |

Whisper matched 723/768 normalized prompts exactly with 59 word edits across 12,288 reference words. 1 completed replies reached 20.48 s.

### Flash Exec CUDA · 8 slots

[Client records](cuda8.csv)

| Clients | OK | Req/s | Audio s/s | First | p95 first | Active | Gap-free | p95 gap-free | Audible | Total | Gaps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 95/96 | 3.51 | 23.08 | 8.4 | 9.6 | 33.7 | 8.4 | 9.6 | 448.2 | 220.8 | 0 |
| 2 | 96/96 | 5.48 | 35.33 | 11.3 | 13.3 | 45.9 | 11.3 | 13.3 | 451.3 | 295.1 | 0 |
| 4 | 96/96 | 9.57 | 62.12 | 12.3 | 15.4 | 51.4 | 12.3 | 15.4 | 450.5 | 334.5 | 0 |
| 8 | 94/96 | 15.69 | 103.06 | 13.8 | 17.3 | 56.7 | 13.8 | 17.3 | 450.7 | 370.2 | 0 |
| 12 | 95/96 | 16.27 | 106.25 | 238.9 | 321.2 | 282.5 | 238.9 | 321.2 | 678.9 | 594.1 | 0 |
| 16 | 96/96 | 16.65 | 111.64 | 445.8 | 591.5 | 486.9 | 445.8 | 591.5 | 888.0 | 818.2 | 0 |
| 24 | 96/96 | 16.11 | 106.63 | 897.4 | 1005.9 | 941.0 | 897.4 | 1005.9 | 1345.7 | 1239.7 | 0 |
| 32 | 94/96 | 14.89 | 100.41 | 1431.8 | 1674.3 | 1476.2 | 1431.8 | 1674.3 | 1872.5 | 1789.9 | 0 |

Whisper matched 718/762 normalized prompts exactly with 69 word edits across 12,126 reference words. 0 completed replies reached 20.48 s.

[Server records](cuda8-batches.csv) give the largest batch and fraction of steps shared with at least one other request.

| Clients | Talker | Codec |
| ---: | ---: | ---: |
| 1 | 1 · 0.0% | 1 · 0.0% |
| 2 | 2 · 94.9% | 2 · 27.4% |
| 4 | 4 · 97.9% | 4 · 55.3% |
| 8 | 8 · 98.8% | 6 · 81.6% |
| 12 | 8 · 98.1% | 6 · 79.1% |
| 16 | 8 · 98.7% | 7 · 77.3% |
| 24 | 8 · 98.0% | 6 · 79.1% |
| 32 | 8 · 98.5% | 6 · 78.5% |

### Flash Exec CUDA · 16 slots

[Client records](cuda16.csv)

| Clients | OK | Req/s | Audio s/s | First | p95 first | Active | Gap-free | p95 gap-free | Audible | Total | Gaps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 95/96 | 3.53 | 23.44 | 7.6 | 8.4 | 32.7 | 7.6 | 8.4 | 447.4 | 222.0 | 0 |
| 2 | 96/96 | 5.41 | 35.56 | 11.2 | 12.4 | 45.5 | 11.2 | 12.4 | 450.2 | 296.9 | 0 |
| 4 | 96/96 | 9.26 | 62.08 | 10.7 | 14.8 | 49.8 | 10.7 | 14.8 | 450.4 | 338.5 | 0 |
| 8 | 96/96 | 16.16 | 104.93 | 12.1 | 16.6 | 55.2 | 12.1 | 16.6 | 451.0 | 365.6 | 0 |
| 12 | 96/96 | 20.12 | 137.72 | 12.7 | 17.5 | 60.0 | 12.7 | 17.5 | 452.4 | 383.6 | 0 |
| 16 | 96/96 | 27.61 | 179.48 | 13.4 | 18.8 | 63.8 | 13.4 | 18.8 | 451.0 | 416.3 | 0 |
| 24 | 96/96 | 26.85 | 182.22 | 264.7 | 362.5 | 314.9 | 264.7 | 362.5 | 703.3 | 677.1 | 0 |
| 32 | 96/96 | 27.79 | 182.59 | 517.1 | 603.3 | 567.1 | 517.1 | 603.3 | 960.1 | 938.1 | 0 |

Whisper matched 728/767 normalized prompts exactly with 52 word edits across 12,282 reference words. 0 completed replies reached 20.48 s.

[Server records](cuda16-batches.csv) give the largest batch and fraction of steps shared with at least one other request.

| Clients | Talker | Codec |
| ---: | ---: | ---: |
| 1 | 1 · 0.0% | 1 · 0.0% |
| 2 | 2 · 94.8% | 2 · 19.0% |
| 4 | 4 · 98.0% | 4 · 55.3% |
| 8 | 8 · 97.1% | 6 · 78.3% |
| 12 | 12 · 97.7% | 6 · 87.5% |
| 16 | 16 · 98.9% | 8 · 91.9% |
| 24 | 16 · 98.9% | 9 · 93.5% |
| 32 | 16 · 98.9% | 11 · 92.6% |

## Qwen2.5-Omni

### Flash Exec · 16 slots

[Client records](omni.csv)

| Clients | OK | Req/s | Audio s/s | First | p95 first | Active | Gap-free | p95 gap-free | Audible | Total | Gaps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 24/24 | 0.36 | 1.99 | 763.5 | 864.0 | 763.5 | 763.5 | 864.0 | 863.5 | 2807.7 | 0 |
| 2 | 24/24 | 0.42 | 2.32 | 1176.6 | 1242.7 | 1176.6 | 1372.8 | 1440.0 | 1467.0 | 4909.7 | 23 |
| 4 | 24/24 | 0.53 | 2.93 | 1819.3 | 1919.7 | 1819.3 | 2883.6 | 3882.4 | 2973.6 | 7466.4 | 24 |
| 8 | 24/24 | 0.58 | 3.33 | 2697.2 | 3062.7 | 2697.2 | 8470.6 | 10898.7 | 8570.6 | 12347.1 | 24 |
| 16 | 24/24 | 0.64 | 3.47 | 3587.1 | 6009.5 | 3587.1 | 16997.0 | 21778.8 | 17097.0 | 20557.8 | 24 |

| Clients | First text | Last text | Text matches | Speech matches |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 154.2 | 271.0 | 24/24 | 24/24 |
| 2 | 160.1 | 306.6 | 24/24 | 24/24 |
| 4 | 181.1 | 363.1 | 24/24 | 24/24 |
| 8 | 206.9 | 390.7 | 24/24 | 24/24 |
| 16 | 366.7 | 817.4 | 24/24 | 24/24 |

[Server records](omni-batches.csv) give the largest batch and fraction of steps shared with at least one other request.

| Clients | Thinker | Talker | Waveform |
| ---: | ---: | ---: | ---: |
| 1 | 1 · 0.0% | 1 · 0.0% | 1 · 0.0% |
| 2 | 1 · 0.0% | 2 · 23.1% | 1 · 0.0% |
| 4 | 2 · 22.4% | 4 · 80.5% | 3 · 67.4% |
| 8 | 4 · 39.4% | 8 · 92.8% | 7 · 86.6% |
| 16 | 11 · 83.8% | 16 · 97.9% | 11 · 97.2% |

### vLLM-Omni

[Client records](omni-vllm.csv)

| Clients | OK | Req/s | Audio s/s | First | p95 first | Active | Gap-free | p95 gap-free | Audible | Total | Gaps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 24/24 | 0.39 | 2.30 | 2368.2 | 3095.1 | 2368.2 | 2368.2 | 3095.1 | 2463.4 | 2368.7 | 0 |
| 2 | 24/24 | 0.62 | 3.67 | 2934.0 | 3849.3 | 2934.0 | 2934.0 | 3849.3 | 3034.0 | 2935.0 | 0 |
| 4 | 24/24 | 0.83 | 4.82 | 4703.9 | 5977.1 | 4703.9 | 4703.9 | 5977.1 | 4795.4 | 4704.7 | 0 |
| 8 | 24/24 | 0.86 | 5.07 | 8523.5 | 10847.2 | 8523.5 | 8523.5 | 10847.2 | 8618.5 | 8524.2 | 0 |
| 16 | 24/24 | 0.93 | 5.70 | 13940.3 | 18622.8 | 13940.3 | 13940.3 | 18622.8 | 14035.3 | 13941.5 | 0 |

| Clients | First text | Last text | Text matches | Speech matches |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 169.8 | 613.3 | 24/24 | 24/24 |
| 2 | 204.1 | 651.1 | 24/24 | 24/24 |
| 4 | 267.8 | 653.8 | 24/24 | 24/24 |
| 8 | 283.2 | 712.2 | 24/24 | 24/24 |
| 16 | 287.8 | 1140.1 | 24/24 | 24/24 |

## Scheduling control

Four passes per policy on the same 32-slot native service. Each cell below reports the median of four pass statistics. OK sums completions across passes. The seed for each request is 42 plus the integer quotient of its index by three.

| Clients | Policy | OK | Req/s | Audio s/s | First | p95 first | Gap-free | Total |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | serial | 384/384 | 15.45 | 102.54 | 362.2 | 792.4 | 362.2 | 398.4 |
| 8 | overlap | 384/384 | 16.63 | 110.39 | 12.8 | 17.3 | 12.8 | 369.8 |
| 32 | serial | 384/384 | 35.07 | 232.44 | 506.5 | 1147.0 | 506.5 | 569.6 |
| 32 | overlap | 384/384 | 38.37 | 254.52 | 19.0 | 25.2 | 19.0 | 529.5 |

| Pass | Clients | Policy | OK | Req/s | Audio s/s | First | Gap-free | Word edits / words |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | [overlap](overlap-1.csv) | 96/96 | 16.65 | 110.63 | 12.0 | 12.0 | 7/1536 |
| 1 | 32 | [overlap](overlap-1.csv) | 96/96 | 37.60 | 249.75 | 19.3 | 19.3 | 5/1536 |
| 1 | 8 | [serial](serial-1.csv) | 96/96 | 15.37 | 102.17 | 363.5 | 363.5 | 7/1536 |
| 1 | 32 | [serial](serial-1.csv) | 96/96 | 35.09 | 232.61 | 506.6 | 506.6 | 7/1536 |
| 2 | 8 | [serial](serial-2.csv) | 96/96 | 15.46 | 102.61 | 362.6 | 362.6 | 7/1536 |
| 2 | 32 | [serial](serial-2.csv) | 96/96 | 35.04 | 232.05 | 507.4 | 507.4 | 7/1536 |
| 2 | 8 | [overlap](overlap-2.csv) | 96/96 | 16.49 | 109.64 | 12.9 | 12.9 | 7/1536 |
| 2 | 32 | [overlap](overlap-2.csv) | 96/96 | 38.42 | 254.79 | 18.7 | 18.7 | 7/1536 |
| 3 | 8 | [overlap](overlap-3.csv) | 96/96 | 16.62 | 110.19 | 12.8 | 12.8 | 7/1536 |
| 3 | 32 | [overlap](overlap-3.csv) | 96/96 | 38.84 | 257.45 | 18.4 | 18.4 | 6/1536 |
| 3 | 8 | [serial](serial-3.csv) | 96/96 | 15.46 | 102.70 | 360.6 | 360.6 | 7/1536 |
| 3 | 32 | [serial](serial-3.csv) | 96/96 | 35.04 | 232.27 | 504.2 | 504.2 | 7/1536 |
| 4 | 8 | [serial](serial-4.csv) | 96/96 | 15.44 | 102.47 | 361.9 | 361.9 | 7/1536 |
| 4 | 32 | [serial](serial-4.csv) | 96/96 | 35.13 | 232.97 | 506.4 | 506.4 | 7/1536 |
| 4 | 8 | [overlap](overlap-4.csv) | 96/96 | 16.67 | 110.60 | 13.1 | 13.1 | 7/1536 |
| 4 | 32 | [overlap](overlap-4.csv) | 96/96 | 38.32 | 254.26 | 19.6 | 19.6 | 6/1536 |
