# Waveform measurements and request logs

[Interpretation and setup](../waveform.md) · [Audit script](../waveform.py)

Each row below takes the median of three passes of 24 requests each.
All 1,728 measured requests passed the text and speech checks.
The four delay columns give first PCM, gap-free start, its p95 and
full response in seconds. Other delays are medians. Audio s/s divides
the sum of generated audio durations by the full measurement interval.

| Policy | Clients | Req/s | Audio s/s | First | Gap-free | p95 | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed windows | 4 | 0.528 | 2.93 | 1.82 | 2.88 | 3.90 | 7.47 |
| Fixed windows | 8 | 0.580 | 3.28 | 2.53 | 8.23 | 11.60 | 12.70 |
| Fixed windows | 16 | 0.635 | 3.57 | 3.98 | 15.48 | 22.07 | 19.66 |
| Limit replay size | 4 | 0.528 | 2.93 | 1.83 | 2.89 | 3.90 | 7.44 |
| Limit replay size | 8 | 0.655 | 3.70 | 2.16 | 6.79 | 9.58 | 11.36 |
| Limit replay size | 16 | 0.766 | 4.17 | 2.97 | 12.14 | 18.54 | 16.73 |
| Combine pending codes | 4 | 0.695 | 3.86 | 1.89 | 3.02 | 4.36 | 5.59 |
| Combine pending codes | 8 | 0.803 | 4.55 | 2.64 | 6.74 | 8.34 | 9.27 |
| Combine pending codes | 16 | 0.879 | 4.84 | 3.13 | 11.85 | 16.11 | 14.18 |
| Add split BF16 projections | 4 | 0.934 | 5.19 | 1.15 | 1.24 | 1.51 | 4.16 |
| Add split BF16 projections | 8 | 1.180 | 6.74 | 1.92 | 2.86 | 3.91 | 6.24 |
| Add split BF16 projections | 16 | 1.413 | 7.79 | 2.11 | 6.21 | 8.24 | 9.23 |
| Split BF16, repeated | 4 | 0.932 | 5.18 | 1.21 | 1.29 | 1.63 | 4.18 |
| Split BF16, repeated | 8 | 1.168 | 6.76 | 1.93 | 2.91 | 4.07 | 6.30 |
| Split BF16, repeated | 16 | 1.440 | 7.87 | 2.72 | 5.97 | 7.80 | 9.06 |
| Fused diffusion blocks | 4 | 1.284 | 7.13 | 0.79 | 0.79 | 0.92 | 3.01 |
| Fused diffusion blocks | 8 | 1.559 | 9.03 | 1.19 | 1.36 | 1.62 | 4.91 |
| Fused diffusion blocks | 16 | 1.957 | 10.44 | 1.70 | 2.68 | 3.08 | 6.46 |
| Add CUDA vocoder activation | 4 | 1.367 | 7.59 | 0.75 | 0.75 | 0.87 | 2.77 |
| Add CUDA vocoder activation | 8 | 1.740 | 9.97 | 1.06 | 1.20 | 1.35 | 4.37 |
| Add CUDA vocoder activation | 16 | 2.188 | 11.95 | 1.57 | 2.05 | 2.49 | 5.56 |
| vLLM-Omni | 4 | 0.811 | 4.74 | 4.79 | 4.79 | 6.20 | 4.79 |
| vLLM-Omni | 8 | 0.850 | 5.04 | 8.68 | 8.68 | 10.99 | 8.68 |
| vLLM-Omni | 16 | 0.920 | 5.49 | 13.81 | 13.81 | 19.01 | 13.81 |

## Where the work went

Each replay has a code width, real rows and padded lanes. Positions
sum width × lanes. Padding counts only the unused lanes times width.
An event belongs to one request. Several events can share a replay.
Each value is a separate median over the three passes.

| Policy | Clients | Replays | Events | Shared events | Peak real rows | Positions | Padding |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed windows | 4 | 87 | 144 | 97 | 3 | 14,256 | 1,584 |
| Fixed windows | 8 | 49 | 144 | 125 | 7 | 16,560 | 3,600 |
| Fixed windows | 16 | 32 | 145 | 138 | 12 | 17,472 | 4,512 |
| Limit replay size | 4 | 87 | 144 | 97 | 3 | 14,256 | 1,584 |
| Limit replay size | 8 | 50 | 147 | 141 | 6 | 13,872 | 864 |
| Limit replay size | 16 | 39 | 142 | 138 | 8 | 12,768 | 240 |
| Combine pending codes | 4 | 59 | 78 | 35 | 3 | 9,696 | 192 |
| Combine pending codes | 8 | 40 | 74 | 53 | 6 | 9,888 | 384 |
| Combine pending codes | 16 | 35 | 77 | 63 | 8 | 9,600 | 144 |
| Add split BF16 projections | 4 | 89 | 135 | 83 | 3 | 13,152 | 1,056 |
| Add split BF16 projections | 8 | 51 | 110 | 90 | 5 | 12,096 | 864 |
| Add split BF16 projections | 16 | 37 | 92 | 82 | 8 | 10,416 | 144 |
| Split BF16, repeated | 4 | 90 | 132 | 72 | 3 | 12,960 | 768 |
| Split BF16, repeated | 8 | 51 | 109 | 96 | 4 | 11,856 | 720 |
| Split BF16, repeated | 16 | 37 | 93 | 84 | 8 | 10,320 | 240 |
| Fused diffusion blocks | 4 | 136 | 144 | 15 | 2 | 12,672 | 0 |
| Fused diffusion blocks | 8 | 100 | 148 | 84 | 4 | 13,776 | 720 |
| Fused diffusion blocks | 16 | 59 | 143 | 121 | 8 | 13,200 | 624 |
| Add CUDA vocoder activation | 4 | 141 | 144 | 6 | 2 | 12,672 | 0 |
| Add CUDA vocoder activation | 8 | 101 | 146 | 79 | 4 | 13,536 | 672 |
| Add CUDA vocoder activation | 16 | 65 | 141 | 110 | 8 | 12,912 | 336 |

## Individual passes

The [client and server fields](../load/README.md) use
the same units as the wider load study. The replay CSVs list launches
in execution order with warmup launches removed. The first text and
audio times are request medians, length is the mean audio duration
per request and wall is the interval for all 24 requests. Times are
in seconds. Each p95 is the 23rd ordered gap-free start in that pass.

### Fixed windows

Pass 1 · [Requests](default-1.csv) · [Batches](default-1-batches.csv) · [Replays](default-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 45.26 | 0.530 | 2.94 | 0.157 | 1.77 | 3.77 | 7.52 | 5.55 | 144 |
| 8 | 40.32 | 0.595 | 3.29 | 0.165 | 2.63 | 11.58 | 12.40 | 5.52 | 143 |
| 16 | 33.32 | 0.720 | 3.84 | 0.343 | 3.35 | 19.30 | 17.47 | 5.33 | 140 |

Pass 2 · [Requests](default-2.csv) · [Batches](default-2-batches.csv) · [Replays](default-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 45.50 | 0.527 | 2.93 | 0.172 | 1.82 | 3.91 | 7.47 | 5.55 | 144 |
| 8 | 41.73 | 0.575 | 3.19 | 0.194 | 2.53 | 12.29 | 12.93 | 5.55 | 144 |
| 16 | 37.80 | 0.635 | 3.57 | 0.383 | 4.53 | 23.03 | 19.66 | 5.62 | 147 |

Pass 3 · [Requests](default-3.csv) · [Batches](default-3-batches.csv) · [Replays](default-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 45.49 | 0.528 | 2.93 | 0.160 | 1.83 | 3.90 | 7.46 | 5.55 | 144 |
| 8 | 41.39 | 0.580 | 3.28 | 0.178 | 2.39 | 11.60 | 12.70 | 5.66 | 147 |
| 16 | 38.06 | 0.631 | 3.50 | 0.291 | 3.98 | 22.07 | 20.47 | 5.55 | 145 |


### Limit replay size

Pass 1 · [Requests](budget-1.csv) · [Batches](budget-1-batches.csv) · [Replays](budget-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 45.52 | 0.527 | 2.93 | 0.147 | 1.83 | 3.90 | 7.47 | 5.55 | 144 |
| 8 | 36.21 | 0.663 | 3.72 | 0.179 | 1.99 | 9.20 | 10.97 | 5.61 | 146 |
| 16 | 32.41 | 0.741 | 4.02 | 0.287 | 2.97 | 20.47 | 18.26 | 5.43 | 142 |

Pass 2 · [Requests](budget-2.csv) · [Batches](budget-2-batches.csv) · [Replays](budget-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 45.44 | 0.528 | 2.93 | 0.156 | 1.83 | 3.90 | 7.44 | 5.55 | 144 |
| 8 | 37.40 | 0.642 | 3.67 | 0.191 | 2.16 | 9.58 | 11.36 | 5.73 | 150 |
| 16 | 31.25 | 0.768 | 4.17 | 0.231 | 2.77 | 17.92 | 16.73 | 5.43 | 142 |

Pass 3 · [Requests](budget-3.csv) · [Batches](budget-3-batches.csv) · [Replays](budget-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 45.33 | 0.529 | 2.94 | 0.158 | 1.87 | 3.89 | 7.33 | 5.55 | 144 |
| 8 | 36.64 | 0.655 | 3.70 | 0.200 | 2.19 | 9.67 | 11.48 | 5.65 | 147 |
| 16 | 31.35 | 0.766 | 4.17 | 0.372 | 4.00 | 18.54 | 16.32 | 5.44 | 143 |


### Combine pending codes

Pass 1 · [Requests](adaptive-1.csv) · [Batches](adaptive-1-batches.csv) · [Replays](adaptive-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 33.66 | 0.713 | 3.96 | 0.154 | 1.85 | 3.86 | 5.40 | 5.55 | 78 |
| 8 | 30.84 | 0.778 | 4.36 | 0.193 | 2.67 | 8.56 | 9.72 | 5.60 | 74 |
| 16 | 27.29 | 0.879 | 4.84 | 0.314 | 2.94 | 16.31 | 14.18 | 5.50 | 77 |

Pass 2 · [Requests](adaptive-2.csv) · [Batches](adaptive-2-batches.csv) · [Replays](adaptive-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 35.18 | 0.682 | 3.79 | 0.173 | 1.89 | 4.38 | 5.64 | 5.55 | 79 |
| 8 | 29.46 | 0.815 | 4.55 | 0.205 | 2.51 | 8.34 | 9.27 | 5.58 | 72 |
| 16 | 25.42 | 0.944 | 5.01 | 0.307 | 3.59 | 14.74 | 14.09 | 5.30 | 74 |

Pass 3 · [Requests](adaptive-3.csv) · [Batches](adaptive-3-batches.csv) · [Replays](adaptive-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 34.51 | 0.695 | 3.86 | 0.148 | 1.96 | 4.36 | 5.59 | 5.55 | 78 |
| 8 | 29.89 | 0.803 | 4.60 | 0.215 | 2.64 | 7.96 | 8.92 | 5.73 | 77 |
| 16 | 27.52 | 0.872 | 4.71 | 0.256 | 3.13 | 16.11 | 14.77 | 5.40 | 78 |


### Add split BF16 projections

Pass 1 · [Requests](split-1.csv) · [Batches](split-1-batches.csv) · [Replays](split-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 25.79 | 0.931 | 5.17 | 0.157 | 1.23 | 1.51 | 4.16 | 5.55 | 136 |
| 8 | 20.35 | 1.180 | 6.74 | 0.181 | 1.95 | 3.91 | 6.24 | 5.71 | 119 |
| 16 | 16.98 | 1.413 | 7.79 | 0.294 | 2.20 | 8.35 | 9.23 | 5.51 | 93 |

Pass 2 · [Requests](split-2.csv) · [Batches](split-2-batches.csv) · [Replays](split-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 25.69 | 0.934 | 5.19 | 0.152 | 1.12 | 1.43 | 4.12 | 5.55 | 135 |
| 8 | 20.87 | 1.150 | 6.62 | 0.195 | 1.92 | 3.98 | 6.58 | 5.75 | 110 |
| 16 | 16.32 | 1.471 | 7.98 | 0.248 | 2.04 | 8.24 | 8.50 | 5.42 | 90 |

Pass 3 · [Requests](split-3.csv) · [Batches](split-3-batches.csv) · [Replays](split-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 25.70 | 0.934 | 5.19 | 0.166 | 1.15 | 1.71 | 4.16 | 5.55 | 131 |
| 8 | 20.21 | 1.188 | 6.80 | 0.196 | 1.92 | 3.88 | 6.06 | 5.72 | 107 |
| 16 | 17.42 | 1.378 | 7.71 | 0.281 | 2.11 | 7.97 | 9.23 | 5.59 | 92 |


### Split BF16, repeated

Pass 1 · [Requests](prior-1.csv) · [Batches](prior-1-batches.csv) · [Replays](prior-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 25.37 | 0.946 | 5.25 | 0.157 | 1.12 | 1.56 | 4.18 | 5.55 | 134 |
| 8 | 20.73 | 1.158 | 6.69 | 0.175 | 1.93 | 4.40 | 6.41 | 5.78 | 107 |
| 16 | 16.28 | 1.474 | 8.03 | 0.498 | 2.78 | 8.27 | 9.06 | 5.45 | 86 |

Pass 2 · [Requests](prior-2.csv) · [Batches](prior-2-batches.csv) · [Replays](prior-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 25.75 | 0.932 | 5.18 | 0.158 | 1.26 | 1.74 | 4.18 | 5.55 | 126 |
| 8 | 20.55 | 1.168 | 6.76 | 0.200 | 1.69 | 4.07 | 6.30 | 5.79 | 115 |
| 16 | 16.79 | 1.430 | 7.87 | 0.281 | 2.06 | 7.80 | 8.28 | 5.51 | 96 |

Pass 3 · [Requests](prior-3.csv) · [Batches](prior-3-batches.csv) · [Replays](prior-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 26.01 | 0.923 | 5.12 | 0.149 | 1.21 | 1.63 | 4.05 | 5.55 | 132 |
| 8 | 20.13 | 1.192 | 6.83 | 0.206 | 1.97 | 3.72 | 6.24 | 5.72 | 109 |
| 16 | 16.67 | 1.440 | 7.84 | 0.319 | 2.72 | 7.52 | 9.12 | 5.45 | 93 |


### Fused diffusion blocks

Pass 1 · [Requests](attention-1.csv) · [Batches](attention-1-batches.csv) · [Replays](attention-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 18.75 | 1.280 | 7.11 | 0.173 | 0.79 | 1.04 | 3.02 | 5.55 | 144 |
| 8 | 15.40 | 1.559 | 8.99 | 0.194 | 1.19 | 1.60 | 4.91 | 5.77 | 148 |
| 16 | 12.39 | 1.938 | 10.44 | 0.373 | 1.80 | 3.14 | 6.46 | 5.39 | 143 |

Pass 2 · [Requests](attention-2.csv) · [Batches](attention-2-batches.csv) · [Replays](attention-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 18.66 | 1.286 | 7.14 | 0.168 | 0.81 | 0.92 | 2.97 | 5.55 | 144 |
| 8 | 15.47 | 1.551 | 9.03 | 0.199 | 1.15 | 1.63 | 4.94 | 5.82 | 149 |
| 16 | 12.21 | 1.965 | 10.89 | 0.294 | 1.70 | 3.01 | 6.58 | 5.54 | 145 |

Pass 3 · [Requests](attention-3.csv) · [Batches](attention-3-batches.csv) · [Replays](attention-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 18.69 | 1.284 | 7.13 | 0.161 | 0.78 | 0.88 | 3.01 | 5.55 | 144 |
| 8 | 15.30 | 1.568 | 9.04 | 0.182 | 1.22 | 1.62 | 4.88 | 5.77 | 148 |
| 16 | 12.26 | 1.957 | 10.31 | 0.277 | 1.66 | 3.08 | 6.11 | 5.27 | 139 |


### Add CUDA vocoder activation

Pass 1 · [Requests](vocoder-1.csv) · [Batches](vocoder-1-batches.csv) · [Replays](vocoder-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 17.56 | 1.367 | 7.59 | 0.167 | 0.75 | 0.87 | 2.80 | 5.55 | 144 |
| 8 | 13.47 | 1.782 | 9.95 | 0.202 | 1.06 | 1.34 | 4.16 | 5.58 | 142 |
| 16 | 10.57 | 2.271 | 11.98 | 0.328 | 1.58 | 2.52 | 5.56 | 5.27 | 139 |

Pass 2 · [Requests](vocoder-2.csv) · [Batches](vocoder-2-batches.csv) · [Replays](vocoder-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 17.55 | 1.367 | 7.59 | 0.157 | 0.75 | 0.88 | 2.77 | 5.55 | 144 |
| 8 | 13.79 | 1.740 | 9.97 | 0.205 | 1.10 | 1.37 | 4.37 | 5.73 | 146 |
| 16 | 10.97 | 2.188 | 11.72 | 0.280 | 1.42 | 2.49 | 5.55 | 5.36 | 141 |

Pass 3 · [Requests](vocoder-3.csv) · [Batches](vocoder-3-batches.csv) · [Replays](vocoder-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 17.57 | 1.366 | 7.58 | 0.157 | 0.75 | 0.84 | 2.73 | 5.55 | 144 |
| 8 | 13.88 | 1.729 | 9.97 | 0.197 | 1.05 | 1.35 | 4.41 | 5.77 | 147 |
| 16 | 11.02 | 2.178 | 11.95 | 0.322 | 1.57 | 2.42 | 5.76 | 5.49 | 143 |


### vLLM-Omni

Pass 1 · [Requests](vllm-1.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 29.68 | 0.809 | 4.68 | 0.277 | 4.82 | 6.23 | 4.82 | 5.78 | 24 |
| 8 | 29.53 | 0.813 | 4.87 | 0.280 | 8.94 | 11.45 | 8.94 | 5.99 | 24 |
| 16 | 26.14 | 0.918 | 5.42 | 0.290 | 13.81 | 19.01 | 13.81 | 5.90 | 24 |

Pass 2 · [Requests](vllm-2.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 29.60 | 0.811 | 4.76 | 0.265 | 4.78 | 6.09 | 4.78 | 5.87 | 24 |
| 8 | 28.17 | 0.852 | 5.04 | 0.307 | 8.60 | 10.99 | 8.60 | 5.92 | 24 |
| 16 | 25.91 | 0.926 | 5.49 | 0.291 | 14.22 | 18.14 | 14.22 | 5.92 | 24 |

Pass 3 · [Requests](vllm-3.csv)

| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 29.40 | 0.816 | 4.74 | 0.273 | 4.79 | 6.20 | 4.79 | 5.81 | 24 |
| 8 | 28.23 | 0.850 | 5.06 | 0.268 | 8.68 | 10.96 | 8.68 | 5.95 | 24 |
| 16 | 26.09 | 0.920 | 5.73 | 0.264 | 13.61 | 19.18 | 13.61 | 6.23 | 24 |
