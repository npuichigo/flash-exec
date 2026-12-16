# Qwen3-TTS projections on one H100

[Study and reproduction](../projections.md) · [Rebuild](../sustained.py)

Each profile includes three fresh server runs with 768 attempts at
each load. Both profiles mix prompt and frame rows. Counts include
all passes. Rates and latencies are medians of pass statistics.
Latencies are in milliseconds.

First is median time to the first PCM bytes. Start is median gap-free
start. Audible adds leading silence to gap-free start per request. Full
is the median time to receive a complete response. Gaps counts replies
where playback at first PCM would have stalled.

## 32 clients

| Profile | Complete | Req/s | Audio s/s | First | Start | p95 start | Audible | Full | Gaps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA · cuBLAS | 2,283/2,304 | 64.70 | 423.36 | 19.45 | 19.45 | 21.97 | 458.65 | 375.5 | 0 |
| Hopper · fused projections | 2,290/2,304 | 76.42 | 501.66 | 16.97 | 16.97 | 20.07 | 456.36 | 319.7 | 0 |

**CUDA · cuBLAS** · Whisper matched 2,143 of 2,283 normalized prompts exactly. It recorded 207 word edits across 36,324 reference words. 0 completed responses reached 20.48 seconds.

**Hopper · fused projections** · Whisper matched 2,165 of 2,290 normalized prompts exactly. It recorded 184 word edits across 36,522 reference words. 0 completed responses reached 20.48 seconds.

## 64 clients

| Profile | Complete | Req/s | Audio s/s | First | Start | p95 start | Audible | Full | Gaps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA · cuBLAS | 2,297/2,304 | 106.61 | 701.97 | 23.62 | 23.62 | 26.94 | 462.37 | 446.0 | 0 |
| Hopper · fused projections | 2,288/2,304 | 117.12 | 767.44 | 21.51 | 21.51 | 25.14 | 460.43 | 396.5 | 0 |

**CUDA · cuBLAS** · Whisper matched 2,164 of 2,297 normalized prompts exactly. It recorded 206 word edits across 36,678 reference words. 0 completed responses reached 20.48 seconds.

**Hopper · fused projections** · Whisper matched 2,144 of 2,288 normalized prompts exactly. It recorded 200 word edits across 36,528 reference words. 0 completed responses reached 20.48 seconds.

## Per-pass records

Follow a request or batch link to download a gzip-compressed CSV.
The request logs include chunk arrival times and byte counts,
audio digests, transcripts and failure classes. The batch logs show
the policy, slot and counts for every Flash Exec completion.
The maximum batch widths are per Talker and codec launch.

### CUDA · cuBLAS

Whisper matched 4,307 of 4,580 normalized prompts exactly. It recorded 413 word edits across 73,002 reference words. 0 completed responses reached 20.48 seconds.

Errors included 28 IncompleteRead.

| Logs | Clients | Complete | Req/s | Audio s/s | First | p95 first | Start | p95 start | Full | Max widths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [Requests 1](cuda-1.csv.gz) · [Batches](cuda-1-batches.csv.gz) | 32 | 760 | 64.70 | 423.36 | 19.45 | 21.88 | 19.45 | 21.88 | 376.9 | 32 / 15 |
| [Requests 1](cuda-1.csv.gz) · [Batches](cuda-1-batches.csv.gz) | 64 | 765 | 107.08 | 707.21 | 23.53 | 26.78 | 23.53 | 26.78 | 446.0 | 64 / 28 |
| [Requests 2](cuda-2.csv.gz) · [Batches](cuda-2-batches.csv.gz) | 32 | 758 | 64.09 | 421.78 | 19.45 | 21.97 | 19.45 | 21.97 | 375.5 | 32 / 17 |
| [Requests 2](cuda-2.csv.gz) · [Batches](cuda-2-batches.csv.gz) | 64 | 767 | 106.21 | 700.49 | 23.62 | 26.94 | 23.62 | 26.94 | 440.1 | 64 / 28 |
| [Requests 3](cuda-3.csv.gz) · [Batches](cuda-3-batches.csv.gz) | 32 | 765 | 66.25 | 436.59 | 19.43 | 21.98 | 19.43 | 21.98 | 373.8 | 32 / 18 |
| [Requests 3](cuda-3.csv.gz) · [Batches](cuda-3-batches.csv.gz) | 64 | 765 | 106.61 | 701.97 | 23.74 | 27.13 | 23.74 | 27.13 | 449.8 | 64 / 27 |

### Hopper · fused projections

Whisper matched 4,309 of 4,578 normalized prompts exactly. It recorded 384 word edits across 73,050 reference words. 0 completed responses reached 20.48 seconds.

Errors included 30 IncompleteRead.

| Logs | Clients | Complete | Req/s | Audio s/s | First | p95 first | Start | p95 start | Full | Max widths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [Requests 1](hopper-1.csv.gz) · [Batches](hopper-1-batches.csv.gz) | 32 | 764 | 76.42 | 501.66 | 16.97 | 20.07 | 16.97 | 20.07 | 317.4 | 32 / 15 |
| [Requests 1](hopper-1.csv.gz) · [Batches](hopper-1-batches.csv.gz) | 64 | 760 | 117.12 | 773.07 | 21.61 | 25.46 | 21.61 | 25.46 | 396.5 | 64 / 25 |
| [Requests 2](hopper-2.csv.gz) · [Batches](hopper-2-batches.csv.gz) | 32 | 760 | 72.35 | 480.98 | 17.13 | 20.14 | 17.13 | 20.14 | 319.7 | 32 / 16 |
| [Requests 2](hopper-2.csv.gz) · [Batches](hopper-2-batches.csv.gz) | 64 | 764 | 116.44 | 767.24 | 21.48 | 24.92 | 21.48 | 24.92 | 399.0 | 64 / 25 |
| [Requests 3](hopper-3.csv.gz) · [Batches](hopper-3-batches.csv.gz) | 32 | 766 | 77.31 | 512.04 | 16.85 | 19.71 | 16.85 | 19.71 | 320.9 | 32 / 18 |
| [Requests 3](hopper-3.csv.gz) · [Batches](hopper-3-batches.csv.gz) | 64 | 764 | 117.16 | 767.44 | 21.51 | 25.14 | 21.51 | 25.14 | 393.6 | 64 / 27 |
