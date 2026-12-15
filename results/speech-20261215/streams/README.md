# Concurrent schedules and CUDA streams

[Study and reproduction](../streams.md) · [Rebuild](../streams.py)

Each entry is the median of three passes with 24 responses each.
All 1,944 measured responses passed both text and speech checks.
Audio s/s includes the initial stagger and final drain. Latencies
are request medians in seconds, except for p95 gap-free start.
Text done measures the last text event at the client.

## 4 clients

| Schedule | Streams | Audio s/s | First text | Text done | First PCM | Gap-free | p95 | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| serial | 1 | 6.43 | 0.132 | 0.364 | 3.09 | 3.09 | 3.73 | 3.41 |
| serial | 2 | 7.21 | 0.123 | 0.351 | 2.76 | 2.76 | 3.32 | 2.99 |
| serial | 3 | 7.68 | 0.133 | 0.300 | 2.54 | 2.54 | 3.03 | 2.78 |
| text-first | 1 | 5.71 | 0.136 | 0.384 | 1.10 | 1.15 | 1.29 | 3.72 |
| text-first | 2 | 6.79 | 0.139 | 0.367 | 0.92 | 0.93 | 1.11 | 3.18 |
| text-first | 3 | 7.35 | 0.137 | 0.302 | 0.85 | 0.85 | 0.98 | 2.87 |
| overlap | 1 | 5.89 | 0.131 | 0.380 | 0.93 | 0.97 | 1.17 | 3.61 |
| overlap | 2 | 7.10 | 0.138 | 0.359 | 0.80 | 0.80 | 0.96 | 2.92 |
| overlap | 3 | 7.66 | 0.140 | 0.303 | 0.74 | 0.74 | 0.84 | 2.79 |

## 8 clients

| Schedule | Streams | Audio s/s | First text | Text done | First PCM | Gap-free | p95 | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| serial | 1 | 8.71 | 0.148 | 0.492 | 4.60 | 4.60 | 5.72 | 4.90 |
| serial | 2 | 10.30 | 0.145 | 0.465 | 3.95 | 3.95 | 5.11 | 4.21 |
| serial | 3 | 10.50 | 0.151 | 0.433 | 3.85 | 3.85 | 4.64 | 4.06 |
| text-first | 1 | 7.61 | 0.151 | 0.507 | 1.51 | 1.88 | 2.24 | 5.66 |
| text-first | 2 | 9.17 | 0.162 | 0.485 | 1.24 | 1.37 | 1.72 | 4.75 |
| text-first | 3 | 9.78 | 0.154 | 0.414 | 1.18 | 1.29 | 1.55 | 4.56 |
| overlap | 1 | 7.94 | 0.146 | 0.508 | 1.27 | 1.63 | 1.99 | 5.54 |
| overlap | 2 | 9.30 | 0.160 | 0.505 | 1.10 | 1.25 | 1.50 | 4.63 |
| overlap | 3 | 9.94 | 0.169 | 0.459 | 1.02 | 1.14 | 1.37 | 4.40 |

## 16 clients

| Schedule | Streams | Audio s/s | First text | Text done | First PCM | Gap-free | p95 | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| serial | 1 | 10.19 | 0.240 | 0.641 | 5.61 | 5.71 | 7.71 | 6.75 |
| serial | 2 | 11.94 | 0.219 | 0.629 | 4.82 | 4.82 | 6.40 | 5.53 |
| serial | 3 | 12.42 | 0.199 | 0.525 | 4.56 | 4.57 | 6.23 | 5.43 |
| text-first | 1 | 9.34 | 0.237 | 0.657 | 1.88 | 3.29 | 3.91 | 7.10 |
| text-first | 2 | 11.40 | 0.219 | 0.620 | 1.65 | 2.25 | 3.01 | 5.85 |
| text-first | 3 | 11.42 | 0.225 | 0.627 | 1.70 | 2.18 | 2.62 | 5.70 |
| overlap | 1 | 9.60 | 0.197 | 0.660 | 1.67 | 3.18 | 3.69 | 7.02 |
| overlap | 2 | 11.64 | 0.209 | 0.659 | 1.49 | 2.21 | 2.73 | 5.74 |
| overlap | 3 | 11.81 | 0.220 | 0.652 | 1.44 | 2.06 | 2.44 | 5.59 |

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
| 4 | 21.19 | 1.133 | 6.29 | 3.13 | 3.87 | 3.49 | 5.55 | 64 | 8,832 |
| 8 | 15.85 | 1.515 | 8.68 | 4.69 | 5.72 | 4.98 | 5.73 | 58 | 8,640 |
| 16 | 12.73 | 1.885 | 10.19 | 5.61 | 7.51 | 6.65 | 5.41 | 67 | 9,168 |

Pass 2 · [Requests](serial1-2.csv) · [Batches](serial1-2-batches.csv) · [Replays](serial1-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 20.61 | 1.165 | 6.47 | 3.09 | 3.73 | 3.37 | 5.55 | 64 | 8,832 |
| 8 | 15.54 | 1.544 | 8.85 | 4.27 | 5.59 | 4.72 | 5.73 | 58 | 8,640 |
| 16 | 12.63 | 1.899 | 10.15 | 5.70 | 7.85 | 6.84 | 5.34 | 66 | 8,928 |

Pass 3 · [Requests](serial1-3.csv) · [Batches](serial1-3-batches.csv) · [Replays](serial1-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 20.72 | 1.158 | 6.43 | 3.09 | 3.59 | 3.41 | 5.55 | 64 | 8,832 |
| 8 | 15.80 | 1.519 | 8.71 | 4.60 | 5.77 | 4.90 | 5.73 | 58 | 8,640 |
| 16 | 12.95 | 1.854 | 10.31 | 5.53 | 7.71 | 6.75 | 5.56 | 68 | 9,360 |

### serial · 2 streams

Pass 1 · [Requests](serial2-1.csv) · [Batches](serial2-1-batches.csv) · [Replays](serial2-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 18.49 | 1.298 | 7.21 | 2.76 | 3.32 | 2.99 | 5.55 | 64 | 8,832 |
| 8 | 13.56 | 1.770 | 10.33 | 3.89 | 5.11 | 4.17 | 5.84 | 59 | 8,832 |
| 16 | 10.43 | 2.301 | 11.99 | 4.79 | 6.49 | 5.53 | 5.21 | 68 | 8,976 |

Pass 2 · [Requests](serial2-2.csv) · [Batches](serial2-2-batches.csv) · [Replays](serial2-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 18.11 | 1.325 | 7.36 | 2.70 | 3.32 | 2.95 | 5.55 | 64 | 8,832 |
| 8 | 13.52 | 1.775 | 10.30 | 3.95 | 4.84 | 4.21 | 5.80 | 58 | 8,736 |
| 16 | 10.85 | 2.211 | 11.94 | 4.94 | 6.13 | 5.55 | 5.40 | 70 | 9,264 |

Pass 3 · [Requests](serial2-3.csv) · [Batches](serial2-3-batches.csv) · [Replays](serial2-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 19.12 | 1.255 | 6.97 | 2.78 | 3.44 | 3.03 | 5.55 | 64 | 8,832 |
| 8 | 14.31 | 1.677 | 9.73 | 4.12 | 5.15 | 4.34 | 5.80 | 59 | 8,784 |
| 16 | 11.02 | 2.178 | 11.75 | 4.82 | 6.40 | 5.20 | 5.40 | 70 | 9,168 |

### serial · 3 streams

Pass 1 · [Requests](serial3-1.csv) · [Batches](serial3-1-batches.csv) · [Replays](serial3-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 16.92 | 1.419 | 7.88 | 2.47 | 2.98 | 2.71 | 5.55 | 64 | 8,832 |
| 8 | 12.84 | 1.869 | 10.84 | 3.76 | 4.53 | 3.96 | 5.80 | 59 | 8,784 |
| 16 | 10.19 | 2.355 | 12.50 | 4.47 | 5.84 | 5.47 | 5.31 | 68 | 9,024 |

Pass 2 · [Requests](serial3-2.csv) · [Batches](serial3-2-batches.csv) · [Replays](serial3-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 17.74 | 1.353 | 7.51 | 2.61 | 3.09 | 2.85 | 5.55 | 64 | 8,832 |
| 8 | 13.15 | 1.825 | 10.39 | 3.85 | 4.64 | 4.06 | 5.69 | 59 | 8,640 |
| 16 | 10.56 | 2.272 | 12.42 | 4.56 | 6.49 | 5.43 | 5.47 | 68 | 9,024 |

Pass 3 · [Requests](serial3-3.csv) · [Batches](serial3-3-batches.csv) · [Replays](serial3-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 17.36 | 1.383 | 7.68 | 2.54 | 3.03 | 2.78 | 5.55 | 64 | 8,832 |
| 8 | 13.30 | 1.804 | 10.50 | 3.93 | 4.72 | 4.15 | 5.82 | 60 | 8,880 |
| 16 | 10.48 | 2.290 | 12.17 | 4.64 | 6.23 | 5.25 | 5.32 | 68 | 8,880 |

### text-first · 1 stream

Pass 1 · [Requests](text-first1-1.csv) · [Batches](text-first1-1-batches.csv) · [Replays](text-first1-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 23.42 | 1.025 | 5.69 | 1.10 | 1.30 | 3.75 | 5.55 | 144 | 12,672 |
| 8 | 18.19 | 1.319 | 7.61 | 1.46 | 2.24 | 5.66 | 5.77 | 147 | 13,776 |
| 16 | 14.26 | 1.683 | 9.18 | 1.96 | 4.03 | 7.36 | 5.46 | 146 | 13,872 |

Pass 2 · [Requests](text-first1-2.csv) · [Batches](text-first1-2-batches.csv) · [Replays](text-first1-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 23.33 | 1.029 | 5.71 | 1.13 | 1.27 | 3.72 | 5.55 | 144 | 12,672 |
| 8 | 18.27 | 1.313 | 7.53 | 1.56 | 2.29 | 5.75 | 5.73 | 146 | 13,392 |
| 16 | 13.64 | 1.759 | 9.34 | 1.87 | 3.85 | 7.10 | 5.31 | 141 | 13,248 |

Pass 3 · [Requests](text-first1-3.csv) · [Batches](text-first1-3-batches.csv) · [Replays](text-first1-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 23.10 | 1.039 | 5.77 | 1.10 | 1.29 | 3.66 | 5.55 | 144 | 12,672 |
| 8 | 17.93 | 1.338 | 7.71 | 1.51 | 2.17 | 5.62 | 5.76 | 147 | 13,536 |
| 16 | 13.47 | 1.782 | 9.41 | 1.88 | 3.91 | 6.68 | 5.28 | 140 | 13,152 |

### text-first · 2 streams

Pass 1 · [Requests](text-first2-1.csv) · [Batches](text-first2-1-batches.csv) · [Replays](text-first2-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 19.62 | 1.223 | 6.79 | 0.92 | 1.11 | 3.19 | 5.55 | 144 | 12,672 |
| 8 | 15.26 | 1.573 | 9.06 | 1.20 | 1.77 | 4.93 | 5.76 | 147 | 13,488 |
| 16 | 11.14 | 2.154 | 11.41 | 1.65 | 2.94 | 5.85 | 5.30 | 139 | 12,672 |

Pass 2 · [Requests](text-first2-2.csv) · [Batches](text-first2-2-batches.csv) · [Replays](text-first2-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 19.40 | 1.237 | 6.87 | 0.90 | 1.09 | 3.02 | 5.55 | 144 | 12,672 |
| 8 | 14.85 | 1.616 | 9.32 | 1.28 | 1.72 | 4.67 | 5.77 | 147 | 13,584 |
| 16 | 11.31 | 2.122 | 11.40 | 1.69 | 3.09 | 5.77 | 5.37 | 142 | 13,056 |

Pass 3 · [Requests](text-first2-3.csv) · [Batches](text-first2-3-batches.csv) · [Replays](text-first2-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 19.69 | 1.219 | 6.77 | 0.94 | 1.11 | 3.18 | 5.55 | 144 | 12,768 |
| 8 | 15.09 | 1.590 | 9.17 | 1.24 | 1.70 | 4.75 | 5.77 | 147 | 13,632 |
| 16 | 11.34 | 2.116 | 11.25 | 1.65 | 3.01 | 5.97 | 5.32 | 140 | 12,816 |

### text-first · 3 streams

Pass 1 · [Requests](text-first3-1.csv) · [Batches](text-first3-1-batches.csv) · [Replays](text-first3-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 18.13 | 1.324 | 7.35 | 0.85 | 0.98 | 2.87 | 5.55 | 144 | 12,672 |
| 8 | 14.10 | 1.702 | 9.71 | 1.17 | 1.59 | 4.56 | 5.71 | 145 | 13,584 |
| 16 | 11.46 | 2.095 | 11.42 | 1.75 | 2.55 | 5.70 | 5.45 | 144 | 13,680 |

Pass 2 · [Requests](text-first3-2.csv) · [Batches](text-first3-2-batches.csv) · [Replays](text-first3-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 18.13 | 1.324 | 7.35 | 0.83 | 0.93 | 2.87 | 5.55 | 144 | 12,672 |
| 8 | 13.98 | 1.716 | 9.90 | 1.18 | 1.52 | 4.39 | 5.77 | 147 | 13,536 |
| 16 | 11.05 | 2.173 | 11.73 | 1.58 | 2.64 | 5.71 | 5.40 | 143 | 13,536 |

Pass 3 · [Requests](text-first3-3.csv) · [Batches](text-first3-3-batches.csv) · [Replays](text-first3-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 18.50 | 1.298 | 7.21 | 0.85 | 0.99 | 2.92 | 5.55 | 144 | 12,672 |
| 8 | 14.24 | 1.685 | 9.78 | 1.18 | 1.55 | 4.63 | 5.80 | 148 | 13,776 |
| 16 | 11.48 | 2.091 | 11.37 | 1.70 | 2.62 | 5.62 | 5.44 | 143 | 13,344 |

### overlap · 1 stream

Pass 1 · [Requests](overlap1-1.csv) · [Batches](overlap1-1-batches.csv) · [Replays](overlap1-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 22.41 | 1.071 | 5.95 | 0.90 | 1.11 | 3.58 | 5.55 | 144 | 12,672 |
| 8 | 17.89 | 1.342 | 7.69 | 1.27 | 1.99 | 5.54 | 5.73 | 146 | 13,680 |
| 16 | 13.15 | 1.825 | 9.60 | 1.61 | 3.69 | 7.04 | 5.26 | 140 | 13,200 |

Pass 2 · [Requests](overlap1-2.csv) · [Batches](overlap1-2-batches.csv) · [Replays](overlap1-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 22.62 | 1.061 | 5.89 | 0.93 | 1.17 | 3.61 | 5.55 | 144 | 12,672 |
| 8 | 17.37 | 1.382 | 8.02 | 1.27 | 1.90 | 5.55 | 5.80 | 148 | 13,920 |
| 16 | 13.19 | 1.819 | 9.68 | 1.67 | 3.59 | 7.02 | 5.32 | 141 | 13,008 |

Pass 3 · [Requests](overlap1-3.csv) · [Batches](overlap1-3-batches.csv) · [Replays](overlap1-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 23.07 | 1.040 | 5.78 | 0.93 | 1.28 | 3.70 | 5.55 | 144 | 12,672 |
| 8 | 17.54 | 1.369 | 7.94 | 1.22 | 1.99 | 5.51 | 5.80 | 148 | 13,920 |
| 16 | 13.40 | 1.791 | 9.55 | 1.75 | 3.86 | 6.77 | 5.33 | 142 | 13,104 |

### overlap · 2 streams

Pass 1 · [Requests](overlap2-1.csv) · [Batches](overlap2-1-batches.csv) · [Replays](overlap2-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 18.70 | 1.284 | 7.13 | 0.80 | 0.97 | 2.91 | 5.55 | 144 | 12,672 |
| 8 | 14.69 | 1.634 | 9.30 | 1.10 | 1.53 | 4.40 | 5.69 | 145 | 13,392 |
| 16 | 10.96 | 2.189 | 11.64 | 1.48 | 2.73 | 5.55 | 5.32 | 142 | 13,008 |

Pass 2 · [Requests](overlap2-2.csv) · [Batches](overlap2-2-batches.csv) · [Replays](overlap2-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 18.77 | 1.278 | 7.10 | 0.80 | 0.95 | 2.92 | 5.55 | 144 | 12,672 |
| 8 | 14.79 | 1.623 | 9.30 | 1.08 | 1.50 | 4.63 | 5.73 | 146 | 13,440 |
| 16 | 11.07 | 2.167 | 11.52 | 1.49 | 2.72 | 5.86 | 5.31 | 142 | 13,008 |

Pass 3 · [Requests](overlap2-3.csv) · [Batches](overlap2-3-batches.csv) · [Replays](overlap2-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 19.11 | 1.256 | 6.97 | 0.77 | 0.96 | 3.00 | 5.55 | 144 | 12,672 |
| 8 | 14.90 | 1.611 | 9.32 | 1.12 | 1.49 | 4.77 | 5.79 | 148 | 13,776 |
| 16 | 11.07 | 2.168 | 11.75 | 1.54 | 2.94 | 5.74 | 5.42 | 144 | 13,296 |

### overlap · 3 streams

Pass 1 · [Requests](overlap3-1.csv) · [Batches](overlap3-1-batches.csv) · [Replays](overlap3-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 17.37 | 1.381 | 7.67 | 0.72 | 0.85 | 2.76 | 5.55 | 144 | 12,672 |
| 8 | 13.97 | 1.719 | 9.90 | 1.04 | 1.42 | 4.46 | 5.76 | 147 | 13,824 |
| 16 | 10.72 | 2.240 | 12.00 | 1.42 | 2.44 | 5.59 | 5.36 | 141 | 13,200 |

Pass 2 · [Requests](overlap3-2.csv) · [Batches](overlap3-2-batches.csv) · [Replays](overlap3-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 17.40 | 1.379 | 7.66 | 0.74 | 0.83 | 2.81 | 5.55 | 144 | 12,672 |
| 8 | 13.74 | 1.746 | 10.07 | 1.00 | 1.26 | 4.40 | 5.77 | 147 | 14,160 |
| 16 | 10.64 | 2.257 | 11.81 | 1.44 | 2.54 | 5.58 | 5.23 | 139 | 13,536 |

Pass 3 · [Requests](overlap3-3.csv) · [Batches](overlap3-3-batches.csv) · [Replays](overlap3-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 17.54 | 1.368 | 7.60 | 0.75 | 0.84 | 2.79 | 5.55 | 144 | 12,672 |
| 8 | 13.92 | 1.724 | 9.94 | 1.02 | 1.37 | 4.38 | 5.77 | 147 | 13,776 |
| 16 | 11.37 | 2.110 | 11.71 | 1.49 | 2.33 | 5.86 | 5.55 | 144 | 13,392 |
