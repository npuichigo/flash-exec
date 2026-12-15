# Concurrent schedules and CUDA streams with direct KV access

[Study and reproduction](../decode.md) · [Rebuild](../streams.py)

Each entry is the median of three passes with 24 responses each.
All 1,944 measured responses passed both text and speech checks.
Audio s/s includes the initial stagger and final drain. Latencies
are request medians in seconds, except for p95 gap-free start.
Text done measures the last text event at the client.

## 4 clients

| Schedule | Streams | Audio s/s | First text | Text done | First PCM | Gap-free | p95 | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| serial | 1 | 11.07 | 0.136 | 0.299 | 1.72 | 1.72 | 2.38 | 1.96 |
| serial | 2 | 12.92 | 0.133 | 0.253 | 1.46 | 1.46 | 1.74 | 1.82 |
| serial | 3 | 13.36 | 0.136 | 0.226 | 1.29 | 1.29 | 1.61 | 1.72 |
| text-first | 1 | 8.79 | 0.130 | 0.285 | 0.70 | 0.70 | 0.77 | 2.56 |
| text-first | 2 | 11.92 | 0.143 | 0.276 | 0.63 | 0.63 | 0.79 | 1.87 |
| text-first | 3 | 12.59 | 0.151 | 0.261 | 0.61 | 0.61 | 0.74 | 1.76 |
| overlap | 1 | 9.00 | 0.140 | 0.304 | 0.61 | 0.61 | 0.71 | 2.46 |
| overlap | 2 | 11.95 | 0.143 | 0.279 | 0.57 | 0.57 | 0.71 | 1.80 |
| overlap | 3 | 12.84 | 0.150 | 0.253 | 0.58 | 0.58 | 0.65 | 1.66 |

## 8 clients

| Schedule | Streams | Audio s/s | First text | Text done | First PCM | Gap-free | p95 | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| serial | 1 | 13.39 | 0.151 | 0.368 | 2.64 | 2.64 | 3.83 | 2.93 |
| serial | 2 | 16.65 | 0.152 | 0.338 | 1.74 | 1.74 | 2.67 | 2.43 |
| serial | 3 | 16.90 | 0.184 | 0.320 | 1.76 | 1.76 | 2.32 | 2.34 |
| text-first | 1 | 11.16 | 0.142 | 0.365 | 1.01 | 1.04 | 1.31 | 3.66 |
| text-first | 2 | 15.88 | 0.173 | 0.353 | 0.87 | 0.87 | 1.24 | 2.56 |
| text-first | 3 | 16.52 | 0.170 | 0.313 | 0.87 | 0.87 | 1.15 | 2.52 |
| overlap | 1 | 11.24 | 0.147 | 0.370 | 0.87 | 0.92 | 1.13 | 3.53 |
| overlap | 2 | 15.56 | 0.167 | 0.359 | 0.83 | 0.83 | 1.13 | 2.58 |
| overlap | 3 | 17.30 | 0.171 | 0.320 | 0.82 | 0.84 | 1.10 | 2.21 |

## 16 clients

| Schedule | Streams | Audio s/s | First text | Text done | First PCM | Gap-free | p95 | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| serial | 1 | 17.02 | 0.225 | 0.402 | 3.23 | 3.39 | 4.62 | 3.94 |
| serial | 2 | 20.07 | 0.271 | 0.449 | 2.13 | 2.38 | 3.33 | 3.34 |
| serial | 3 | 20.06 | 0.214 | 0.353 | 2.10 | 2.52 | 3.38 | 3.59 |
| text-first | 1 | 13.93 | 0.215 | 0.503 | 1.25 | 1.43 | 2.30 | 5.26 |
| text-first | 2 | 19.89 | 0.183 | 0.397 | 1.00 | 1.11 | 2.18 | 3.46 |
| text-first | 3 | 20.42 | 0.219 | 0.422 | 1.10 | 1.27 | 2.20 | 3.40 |
| overlap | 1 | 14.46 | 0.228 | 0.487 | 1.09 | 1.25 | 1.96 | 5.02 |
| overlap | 2 | 20.30 | 0.222 | 0.443 | 0.97 | 1.15 | 2.13 | 3.37 |
| overlap | 3 | 20.92 | 0.258 | 0.428 | 1.06 | 1.24 | 1.95 | 3.40 |

## Individual passes

Each server log reports the effective schedule and stream count
for every completion. The batch CSVs retain those settings alongside
the [stage counters](../load/README.md). The replay CSVs record code
width, filled rows and captured lanes after removing warmups.

Gap-free p95 is the 23rd ordered start in each group of 24 requests.
Length is the mean duration of one reply. Wall is the elapsed time
for the group. Events count delivered audio chunks. Positions count
all code positions executed, including padding and repeated context.

### serial · 1 stream

Pass 1 · [Requests](serial1-1.csv) · [Batches](serial1-1-batches.csv) · [Replays](serial1-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 12.36 | 1.942 | 11.07 | 1.72 | 2.38 | 1.96 | 5.70 | 72 | 9,600 |
| 8 | 10.05 | 2.387 | 13.39 | 2.64 | 3.82 | 2.93 | 5.61 | 72 | 9,504 |
| 16 | 7.80 | 3.076 | 17.52 | 3.16 | 4.62 | 3.94 | 5.70 | 65 | 9,360 |

Pass 2 · [Requests](serial1-2.csv) · [Batches](serial1-2-batches.csv) · [Replays](serial1-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 12.97 | 1.850 | 10.55 | 1.79 | 2.48 | 2.02 | 5.70 | 72 | 9,600 |
| 8 | 10.43 | 2.300 | 13.22 | 2.57 | 3.83 | 2.99 | 5.75 | 71 | 9,600 |
| 16 | 8.13 | 2.952 | 17.02 | 3.23 | 4.60 | 4.10 | 5.77 | 66 | 9,456 |

Pass 3 · [Requests](serial1-3.csv) · [Batches](serial1-3-batches.csv) · [Replays](serial1-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 12.30 | 1.952 | 11.12 | 1.72 | 2.32 | 1.96 | 5.70 | 72 | 9,600 |
| 8 | 10.00 | 2.399 | 13.46 | 2.66 | 3.90 | 2.90 | 5.61 | 72 | 9,504 |
| 16 | 8.01 | 2.995 | 16.82 | 3.65 | 4.78 | 3.93 | 5.62 | 67 | 9,360 |

### serial · 2 streams

Pass 1 · [Requests](serial2-1.csv) · [Batches](serial2-1-batches.csv) · [Replays](serial2-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.58 | 2.267 | 12.92 | 1.46 | 1.74 | 1.83 | 5.70 | 72 | 9,600 |
| 8 | 8.17 | 2.939 | 16.75 | 1.86 | 2.79 | 2.33 | 5.70 | 72 | 9,696 |
| 16 | 6.44 | 3.726 | 19.89 | 2.13 | 3.23 | 3.22 | 5.34 | 69 | 9,264 |

Pass 2 · [Requests](serial2-2.csv) · [Batches](serial2-2-batches.csv) · [Replays](serial2-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.98 | 2.187 | 12.46 | 1.52 | 1.87 | 1.82 | 5.70 | 72 | 9,600 |
| 8 | 8.13 | 2.953 | 16.07 | 1.74 | 2.67 | 2.51 | 5.44 | 72 | 9,408 |
| 16 | 6.86 | 3.500 | 20.07 | 2.14 | 3.33 | 3.41 | 5.74 | 67 | 9,360 |

Pass 3 · [Requests](serial2-3.csv) · [Batches](serial2-3-batches.csv) · [Replays](serial2-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.56 | 2.274 | 12.96 | 1.45 | 1.72 | 1.78 | 5.70 | 72 | 9,600 |
| 8 | 7.95 | 3.020 | 16.65 | 1.55 | 2.30 | 2.43 | 5.51 | 72 | 9,552 |
| 16 | 6.61 | 3.631 | 20.76 | 1.87 | 3.45 | 3.34 | 5.72 | 67 | 9,456 |

### serial · 3 streams

Pass 1 · [Requests](serial3-1.csv) · [Batches](serial3-1-batches.csv) · [Replays](serial3-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.24 | 2.343 | 13.36 | 1.29 | 1.61 | 1.72 | 5.70 | 72 | 9,600 |
| 8 | 7.83 | 3.065 | 17.20 | 1.76 | 2.26 | 2.21 | 5.61 | 72 | 9,744 |
| 16 | 6.71 | 3.576 | 19.76 | 2.10 | 3.38 | 3.59 | 5.52 | 70 | 9,264 |

Pass 2 · [Requests](serial3-2.csv) · [Batches](serial3-2-batches.csv) · [Replays](serial3-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.13 | 2.369 | 13.50 | 1.28 | 1.60 | 1.69 | 5.70 | 72 | 9,600 |
| 8 | 7.98 | 3.008 | 16.88 | 1.74 | 2.32 | 2.36 | 5.61 | 72 | 9,792 |
| 16 | 6.74 | 3.561 | 20.99 | 2.07 | 3.70 | 3.71 | 5.89 | 67 | 9,552 |

Pass 3 · [Requests](serial3-3.csv) · [Batches](serial3-3-batches.csv) · [Replays](serial3-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.47 | 2.293 | 13.07 | 1.35 | 1.65 | 1.75 | 5.70 | 72 | 9,600 |
| 8 | 7.97 | 3.011 | 16.90 | 1.77 | 2.35 | 2.34 | 5.61 | 72 | 9,504 |
| 16 | 6.32 | 3.799 | 20.06 | 2.27 | 3.15 | 3.50 | 5.28 | 69 | 9,120 |

### text-first · 1 stream

Pass 1 · [Requests](text-first1-1.csv) · [Batches](text-first1-1-batches.csv) · [Replays](text-first1-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 15.57 | 1.541 | 8.79 | 0.70 | 0.83 | 2.59 | 5.70 | 152 | 13,440 |
| 8 | 12.05 | 1.991 | 11.17 | 1.01 | 1.29 | 3.57 | 5.61 | 150 | 14,208 |
| 16 | 9.51 | 2.524 | 13.93 | 1.25 | 2.16 | 4.99 | 5.52 | 144 | 13,344 |

Pass 2 · [Requests](text-first1-2.csv) · [Batches](text-first1-2-batches.csv) · [Replays](text-first1-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 15.35 | 1.563 | 8.91 | 0.70 | 0.77 | 2.54 | 5.70 | 152 | 13,440 |
| 8 | 11.84 | 2.027 | 11.16 | 1.00 | 1.35 | 3.66 | 5.50 | 148 | 13,872 |
| 16 | 9.82 | 2.444 | 14.07 | 1.20 | 2.30 | 5.26 | 5.76 | 149 | 14,592 |

Pass 3 · [Requests](text-first1-3.csv) · [Batches](text-first1-3-batches.csv) · [Replays](text-first1-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 15.61 | 1.537 | 8.76 | 0.69 | 0.77 | 2.56 | 5.70 | 152 | 13,440 |
| 8 | 12.15 | 1.976 | 11.07 | 1.03 | 1.31 | 3.71 | 5.60 | 150 | 13,728 |
| 16 | 10.12 | 2.372 | 13.75 | 1.31 | 2.33 | 5.28 | 5.80 | 150 | 14,688 |

### text-first · 2 streams

Pass 1 · [Requests](text-first2-1.csv) · [Batches](text-first2-1-batches.csv) · [Replays](text-first2-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 11.44 | 2.097 | 11.95 | 0.63 | 0.78 | 1.89 | 5.70 | 144 | 13,632 |
| 8 | 8.49 | 2.826 | 16.25 | 0.85 | 1.10 | 2.56 | 5.75 | 121 | 12,624 |
| 16 | 6.57 | 3.650 | 20.25 | 1.00 | 2.18 | 3.41 | 5.55 | 91 | 10,224 |

Pass 2 · [Requests](text-first2-2.csv) · [Batches](text-first2-2-batches.csv) · [Replays](text-first2-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 11.83 | 2.029 | 11.56 | 0.65 | 0.80 | 1.87 | 5.70 | 144 | 14,112 |
| 8 | 8.48 | 2.831 | 15.88 | 0.90 | 1.24 | 2.40 | 5.61 | 123 | 12,912 |
| 16 | 6.81 | 3.525 | 19.36 | 1.18 | 2.16 | 3.55 | 5.49 | 95 | 10,944 |

Pass 3 · [Requests](text-first2-3.csv) · [Batches](text-first2-3-batches.csv) · [Replays](text-first2-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 11.48 | 2.091 | 11.92 | 0.63 | 0.79 | 1.87 | 5.70 | 147 | 13,584 |
| 8 | 8.50 | 2.823 | 15.81 | 0.87 | 1.34 | 2.57 | 5.60 | 127 | 12,816 |
| 16 | 6.58 | 3.649 | 19.89 | 0.98 | 2.23 | 3.46 | 5.45 | 95 | 10,464 |

### text-first · 3 streams

Pass 1 · [Requests](text-first3-1.csv) · [Batches](text-first3-1-batches.csv) · [Replays](text-first3-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.77 | 2.228 | 12.70 | 0.66 | 0.74 | 1.76 | 5.70 | 134 | 12,864 |
| 8 | 7.94 | 3.021 | 16.93 | 0.89 | 1.27 | 2.57 | 5.60 | 102 | 11,568 |
| 16 | 6.57 | 3.654 | 19.99 | 1.06 | 1.94 | 3.38 | 5.47 | 90 | 10,416 |

Pass 2 · [Requests](text-first3-2.csv) · [Batches](text-first3-2-batches.csv) · [Replays](text-first3-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 11.21 | 2.141 | 12.20 | 0.60 | 0.72 | 1.74 | 5.70 | 141 | 13,776 |
| 8 | 8.28 | 2.897 | 16.25 | 0.87 | 1.15 | 2.52 | 5.61 | 115 | 12,384 |
| 16 | 6.65 | 3.610 | 20.56 | 1.18 | 2.34 | 3.47 | 5.70 | 88 | 10,416 |

Pass 3 · [Requests](text-first3-3.csv) · [Batches](text-first3-3-batches.csv) · [Replays](text-first3-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.87 | 2.209 | 12.59 | 0.61 | 0.76 | 1.76 | 5.70 | 137 | 13,200 |
| 8 | 8.14 | 2.949 | 16.52 | 0.84 | 1.13 | 2.42 | 5.60 | 110 | 12,144 |
| 16 | 6.70 | 3.585 | 20.42 | 1.10 | 2.20 | 3.40 | 5.70 | 92 | 10,656 |

### overlap · 1 stream

Pass 1 · [Requests](overlap1-1.csv) · [Batches](overlap1-1-batches.csv) · [Replays](overlap1-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 14.67 | 1.635 | 9.32 | 0.60 | 0.71 | 2.39 | 5.70 | 152 | 13,440 |
| 8 | 11.88 | 2.021 | 11.34 | 0.87 | 1.09 | 3.52 | 5.61 | 150 | 14,208 |
| 16 | 9.50 | 2.526 | 14.62 | 1.00 | 1.96 | 5.02 | 5.79 | 150 | 13,776 |

Pass 2 · [Requests](overlap1-2.csv) · [Batches](overlap1-2-batches.csv) · [Replays](overlap1-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 15.27 | 1.572 | 8.96 | 0.64 | 0.72 | 2.46 | 5.70 | 152 | 13,440 |
| 8 | 11.98 | 2.004 | 11.24 | 0.86 | 1.13 | 3.53 | 5.61 | 150 | 14,016 |
| 16 | 9.23 | 2.600 | 14.46 | 1.09 | 1.91 | 4.93 | 5.56 | 145 | 13,296 |

Pass 3 · [Requests](overlap1-3.csv) · [Batches](overlap1-3-batches.csv) · [Replays](overlap1-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 15.19 | 1.580 | 9.00 | 0.61 | 0.66 | 2.48 | 5.70 | 152 | 13,440 |
| 8 | 12.52 | 1.917 | 10.93 | 0.91 | 1.20 | 3.91 | 5.70 | 152 | 14,304 |
| 16 | 9.59 | 2.503 | 14.12 | 1.09 | 1.98 | 5.11 | 5.64 | 147 | 13,632 |

### overlap · 2 streams

Pass 1 · [Requests](overlap2-1.csv) · [Batches](overlap2-1-batches.csv) · [Replays](overlap2-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 11.45 | 2.096 | 11.95 | 0.58 | 0.71 | 1.80 | 5.70 | 145 | 14,064 |
| 8 | 7.94 | 3.023 | 16.96 | 0.84 | 1.09 | 2.39 | 5.61 | 114 | 11,952 |
| 16 | 6.21 | 3.862 | 21.11 | 0.93 | 2.04 | 3.14 | 5.47 | 92 | 10,176 |

Pass 2 · [Requests](overlap2-2.csv) · [Batches](overlap2-2-batches.csv) · [Replays](overlap2-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 11.58 | 2.072 | 11.81 | 0.56 | 0.72 | 1.76 | 5.70 | 145 | 14,064 |
| 8 | 9.04 | 2.655 | 15.46 | 0.79 | 1.20 | 2.85 | 5.82 | 133 | 13,440 |
| 16 | 6.65 | 3.610 | 19.82 | 0.97 | 2.17 | 3.37 | 5.49 | 95 | 10,608 |

Pass 3 · [Requests](overlap2-3.csv) · [Batches](overlap2-3-batches.csv) · [Replays](overlap2-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 11.29 | 2.125 | 12.11 | 0.57 | 0.65 | 1.82 | 5.70 | 147 | 13,968 |
| 8 | 8.64 | 2.778 | 15.56 | 0.83 | 1.13 | 2.58 | 5.60 | 132 | 13,248 |
| 16 | 6.43 | 3.734 | 20.30 | 1.03 | 2.13 | 3.47 | 5.44 | 92 | 10,368 |

### overlap · 3 streams

Pass 1 · [Requests](overlap3-1.csv) · [Batches](overlap3-1-batches.csv) · [Replays](overlap3-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.62 | 2.259 | 12.88 | 0.59 | 0.65 | 1.68 | 5.70 | 132 | 12,864 |
| 8 | 7.71 | 3.112 | 17.46 | 0.84 | 1.21 | 2.21 | 5.61 | 103 | 11,520 |
| 16 | 6.57 | 3.654 | 20.92 | 1.07 | 2.12 | 3.40 | 5.72 | 92 | 10,800 |

Pass 2 · [Requests](overlap3-2.csv) · [Batches](overlap3-2-batches.csv) · [Replays](overlap3-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.95 | 2.192 | 12.50 | 0.58 | 0.74 | 1.66 | 5.70 | 136 | 13,344 |
| 8 | 7.97 | 3.012 | 16.90 | 0.80 | 1.10 | 2.33 | 5.61 | 111 | 12,240 |
| 16 | 6.77 | 3.544 | 20.53 | 1.06 | 1.95 | 3.25 | 5.79 | 97 | 11,328 |

Pass 3 · [Requests](overlap3-3.csv) · [Batches](overlap3-3-batches.csv) · [Replays](overlap3-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.65 | 2.253 | 12.84 | 0.56 | 0.64 | 1.66 | 5.70 | 132 | 13,248 |
| 8 | 7.78 | 3.084 | 17.30 | 0.82 | 1.10 | 2.19 | 5.61 | 106 | 11,280 |
| 16 | 6.60 | 3.635 | 21.26 | 0.98 | 1.72 | 3.54 | 5.85 | 94 | 10,992 |
