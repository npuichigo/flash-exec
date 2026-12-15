# Qwen2.5-Omni-3B served under load

[Setup and interpretation](../servers.md) · [Rebuild](../servers.py)

Each entry is the median of three passes with 24 measured replies
per load. All 2,376 replies passed the text and speech checks.
Latency columns are in seconds. Text and first PCM are the medians
of time to first text and audio. Gap-free and p95 measure the median
and 95th percentile of the earliest uninterrupted playback start.
Full is median response time. Length is mean audio duration.

## Server comparison

| Clients | Configuration | Req/s | Audio s/s | Text | First PCM | Gap-free | p95 | Full | Length |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | Flash Exec · SDPA | 1.373 | 7.62 | 0.143 | 0.73 | 0.73 | 0.87 | 2.78 | 5.55 |
| 4 | Flash Exec · direct KV | 2.246 | 12.80 | 0.162 | 0.59 | 0.59 | 0.73 | 1.70 | 5.70 |
| 4 | Flash Exec · direct KV, first 24 | 2.205 | 12.57 | 0.165 | 0.47 | 0.51 | 0.63 | 1.73 | 5.70 |
| 4 | vLLM-Omni | 0.822 | 4.83 | 0.259 | 4.73 | 4.73 | 6.15 | 4.73 | 5.89 |
| 8 | Flash Exec · SDPA | 1.759 | 10.04 | 0.165 | 1.02 | 1.13 | 1.35 | 4.37 | 5.77 |
| 8 | Flash Exec · direct KV | 3.088 | 17.08 | 0.190 | 0.87 | 0.87 | 1.12 | 2.37 | 5.60 |
| 8 | Flash Exec · direct KV, first 24 | 3.109 | 17.44 | 0.196 | 0.67 | 0.81 | 1.09 | 2.25 | 5.61 |
| 8 | vLLM-Omni | 0.862 | 5.07 | 0.267 | 8.60 | 8.60 | 10.98 | 8.60 | 5.88 |
| 16 | Flash Exec · SDPA | 2.240 | 12.14 | 0.250 | 1.56 | 2.02 | 2.50 | 5.48 | 5.40 |
| 16 | Flash Exec · direct KV | 3.636 | 20.46 | 0.270 | 1.15 | 1.30 | 1.97 | 3.32 | 5.67 |
| 16 | Flash Exec · direct KV, first 24 | 3.725 | 20.12 | 0.275 | 0.99 | 1.40 | 2.29 | 3.21 | 5.42 |
| 16 | vLLM-Omni | 0.949 | 5.69 | 0.262 | 13.78 | 13.78 | 18.13 | 13.78 | 5.97 |

## Diffusion graphs

These passes used a different H100. Each run uses direct KV access
and the same 48-code first window. Only diffusion capture changes.

| Clients | Configuration | Req/s | Audio s/s | Text | First PCM | Gap-free | p95 | Full | Length |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | One step per replay | 2.260 | 12.88 | 0.149 | 0.56 | 0.56 | 0.70 | 1.69 | 5.70 |
| 4 | Conditional loop | 2.234 | 12.73 | 0.145 | 0.53 | 0.53 | 0.68 | 1.73 | 5.70 |
| 4 | Unrolled window | 2.228 | 12.70 | 0.137 | 0.55 | 0.55 | 0.69 | 1.71 | 5.70 |
| 8 | One step per replay | 3.145 | 17.34 | 0.178 | 0.81 | 0.81 | 1.10 | 2.37 | 5.51 |
| 8 | Conditional loop | 3.074 | 17.22 | 0.171 | 0.80 | 0.80 | 1.11 | 2.33 | 5.61 |
| 8 | Unrolled window | 2.986 | 16.89 | 0.174 | 0.77 | 0.77 | 1.12 | 2.41 | 5.61 |
| 16 | One step per replay | 3.697 | 20.62 | 0.230 | 1.05 | 1.20 | 2.10 | 3.35 | 5.63 |
| 16 | Conditional loop | 3.633 | 20.27 | 0.258 | 1.10 | 1.24 | 2.00 | 3.22 | 5.58 |
| 16 | Unrolled window | 3.805 | 20.83 | 0.247 | 1.12 | 1.26 | 1.92 | 3.21 | 5.56 |

## Waveform batching and dependencies

All four configurations use the direct KV decoder, three streams,
16 live slots and the same code budget on the server comparison GPU.
Each single-row run limits only the renderer. The Talker and Thinker
can still combine work across requests.

| Clients | Configuration | Req/s | Audio s/s | Text | First PCM | Gap-free | p95 | Full | Length |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | Serial · one waveform row | 2.353 | 13.41 | 0.150 | 1.23 | 1.23 | 1.60 | 1.62 | 5.70 |
| 4 | Overlap · one waveform row | 2.249 | 12.82 | 0.152 | 0.63 | 0.63 | 0.72 | 1.71 | 5.70 |
| 4 | Serial · batched waveform | 2.387 | 13.61 | 0.139 | 1.28 | 1.28 | 1.58 | 1.64 | 5.70 |
| 4 | Overlap · batched waveform | 2.251 | 12.83 | 0.154 | 0.55 | 0.55 | 0.71 | 1.68 | 5.70 |
| 8 | Serial · one waveform row | 2.860 | 16.44 | 0.169 | 1.77 | 1.80 | 2.36 | 2.57 | 5.75 |
| 8 | Overlap · one waveform row | 2.916 | 16.36 | 0.171 | 0.94 | 0.99 | 1.33 | 2.51 | 5.61 |
| 8 | Serial · batched waveform | 3.039 | 17.23 | 0.186 | 1.70 | 1.75 | 2.28 | 2.26 | 5.65 |
| 8 | Overlap · batched waveform | 3.132 | 17.25 | 0.182 | 0.78 | 0.78 | 1.09 | 2.29 | 5.51 |
| 16 | Serial · one waveform row | 3.100 | 17.53 | 0.244 | 2.25 | 2.77 | 3.98 | 4.26 | 5.63 |
| 16 | Overlap · one waveform row | 3.175 | 17.67 | 0.243 | 1.48 | 2.02 | 2.92 | 4.18 | 5.54 |
| 16 | Serial · batched waveform | 3.587 | 20.23 | 0.241 | 2.04 | 2.24 | 3.37 | 3.57 | 5.66 |
| 16 | Overlap · batched waveform | 3.705 | 20.15 | 0.270 | 1.11 | 1.33 | 2.07 | 3.28 | 5.44 |

Each replay runs on one width. Events count client audio chunks
and shared counts chunks rendered with another client. Peak is the
largest number of real requests in one replay. Positions include
context and padded lanes. Values are medians of three pass counts.

| Clients | Schedule | Replays | Events | Shared | Peak | Positions |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4 | Serial · one waveform row | 72 | 72 | 0 | 1 | 9,600 |
| 4 | Overlap · one waveform row | 107 | 107 | 0 | 1 | 11,280 |
| 4 | Serial · batched waveform | 70 | 72 | 4 | 2 | 9,600 |
| 4 | Overlap · batched waveform | 97 | 133 | 65 | 3 | 13,200 |
| 8 | Serial · one waveform row | 71 | 71 | 0 | 1 | 9,600 |
| 8 | Overlap · one waveform row | 78 | 78 | 0 | 1 | 9,792 |
| 8 | Serial · batched waveform | 59 | 72 | 22 | 4 | 9,744 |
| 8 | Overlap · batched waveform | 50 | 107 | 90 | 5 | 11,856 |
| 16 | Serial · one waveform row | 68 | 68 | 0 | 1 | 9,168 |
| 16 | Overlap · one waveform row | 73 | 73 | 0 | 1 | 9,408 |
| 16 | Serial · batched waveform | 42 | 69 | 41 | 8 | 9,648 |
| 16 | Overlap · batched waveform | 39 | 90 | 76 | 8 | 10,512 |

## Individual passes

Wall includes the initial stagger and final drain. Events count
audio chunks. Positions include both context and padded lanes.

### Flash Exec · SDPA

Pass 1 · [Requests](sdpa-1.csv) · [Batches](sdpa-1-batches.csv) · [Replays](sdpa-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 17.48 | 1.373 | 7.62 | 0.73 | 0.73 | 0.85 | 2.77 | 5.55 | 144 | 12,672 |
| 8 | 13.79 | 1.741 | 10.04 | 1.02 | 1.13 | 1.36 | 4.37 | 5.77 | 147 | 14,064 |
| 16 | 10.72 | 2.240 | 11.93 | 1.56 | 2.03 | 2.46 | 5.48 | 5.33 | 141 | 13,344 |

Pass 2 · [Requests](sdpa-2.csv) · [Batches](sdpa-2-batches.csv) · [Replays](sdpa-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 17.49 | 1.372 | 7.62 | 0.76 | 0.76 | 0.90 | 2.78 | 5.55 | 144 | 12,672 |
| 8 | 13.61 | 1.763 | 10.17 | 1.06 | 1.17 | 1.28 | 4.45 | 5.77 | 147 | 13,344 |
| 16 | 10.56 | 2.273 | 12.27 | 1.59 | 1.93 | 2.50 | 5.29 | 5.40 | 142 | 13,008 |

Pass 3 · [Requests](sdpa-3.csv) · [Batches](sdpa-3-batches.csv) · [Replays](sdpa-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 17.42 | 1.377 | 7.65 | 0.71 | 0.71 | 0.87 | 2.79 | 5.55 | 144 | 12,672 |
| 8 | 13.64 | 1.759 | 10.01 | 1.01 | 1.13 | 1.35 | 4.12 | 5.69 | 145 | 13,440 |
| 16 | 10.73 | 2.237 | 12.14 | 1.46 | 2.02 | 2.61 | 5.65 | 5.43 | 143 | 13,440 |

### Flash Exec · direct KV

Pass 1 · [Requests](cuda-1.csv) · [Batches](cuda-1-batches.csv) · [Replays](cuda-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.69 | 2.246 | 12.80 | 0.59 | 0.59 | 0.73 | 1.71 | 5.70 | 133 | 13,200 |
| 8 | 7.73 | 3.103 | 17.08 | 0.84 | 0.84 | 1.05 | 2.35 | 5.50 | 101 | 11,664 |
| 16 | 6.57 | 3.655 | 20.73 | 1.17 | 1.33 | 1.94 | 3.32 | 5.67 | 95 | 10,944 |

Pass 2 · [Requests](cuda-2.csv) · [Batches](cuda-2-batches.csv) · [Replays](cuda-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.73 | 2.236 | 12.74 | 0.59 | 0.59 | 0.80 | 1.63 | 5.70 | 132 | 12,960 |
| 8 | 8.10 | 2.962 | 16.62 | 0.87 | 0.87 | 1.12 | 2.43 | 5.61 | 107 | 11,712 |
| 16 | 6.60 | 3.636 | 19.85 | 1.12 | 1.26 | 1.97 | 3.25 | 5.46 | 93 | 10,752 |

Pass 3 · [Requests](cuda-3.csv) · [Batches](cuda-3-batches.csv) · [Replays](cuda-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.65 | 2.252 | 12.84 | 0.59 | 0.59 | 0.71 | 1.70 | 5.70 | 127 | 12,912 |
| 8 | 7.77 | 3.088 | 17.30 | 0.87 | 0.87 | 1.24 | 2.37 | 5.60 | 96 | 11,136 |
| 16 | 6.65 | 3.611 | 20.46 | 1.15 | 1.30 | 2.04 | 3.37 | 5.67 | 92 | 10,704 |

### Flash Exec · direct KV, first 24

Pass 1 · [Requests](early-1.csv) · [Batches](early-1-batches.csv) · [Replays](early-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.88 | 2.205 | 12.57 | 0.46 | 0.49 | 0.65 | 1.77 | 5.70 | 143 | 13,392 |
| 8 | 7.82 | 3.067 | 17.21 | 0.75 | 0.88 | 1.14 | 2.31 | 5.61 | 113 | 11,832 |
| 16 | 6.53 | 3.677 | 20.12 | 0.99 | 1.50 | 2.29 | 3.21 | 5.47 | 94 | 10,344 |

Pass 2 · [Requests](early-2.csv) · [Batches](early-2-batches.csv) · [Replays](early-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.89 | 2.205 | 12.57 | 0.50 | 0.52 | 0.61 | 1.73 | 5.70 | 145 | 13,776 |
| 8 | 7.55 | 3.181 | 17.54 | 0.67 | 0.81 | 1.03 | 2.23 | 5.51 | 117 | 11,640 |
| 16 | 6.44 | 3.726 | 20.11 | 1.01 | 1.40 | 2.42 | 3.41 | 5.40 | 93 | 10,152 |

Pass 3 · [Requests](early-3.csv) · [Batches](early-3-batches.csv) · [Replays](early-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.75 | 2.232 | 12.72 | 0.47 | 0.51 | 0.63 | 1.69 | 5.70 | 136 | 12,960 |
| 8 | 7.72 | 3.109 | 17.44 | 0.61 | 0.76 | 1.09 | 2.25 | 5.61 | 115 | 11,400 |
| 16 | 6.44 | 3.725 | 20.18 | 0.99 | 1.32 | 2.26 | 3.18 | 5.42 | 97 | 10,344 |

### vLLM-Omni

Pass 1 · [Requests](vllm-1.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 28.94 | 0.829 | 4.88 | 4.70 | 4.70 | 6.02 | 4.70 | 5.89 | 24 | – |
| 8 | 27.53 | 0.872 | 5.19 | 8.50 | 8.50 | 10.69 | 8.50 | 5.96 | 24 | – |
| 16 | 25.22 | 0.952 | 5.69 | 13.64 | 13.64 | 18.13 | 13.64 | 5.97 | 24 | – |

Pass 2 · [Requests](vllm-2.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 29.20 | 0.822 | 4.83 | 4.73 | 4.73 | 6.15 | 4.73 | 5.88 | 24 | – |
| 8 | 27.83 | 0.862 | 5.07 | 8.60 | 8.60 | 10.98 | 8.60 | 5.88 | 24 | – |
| 16 | 25.30 | 0.949 | 5.80 | 13.78 | 13.78 | 18.52 | 13.78 | 6.11 | 24 | – |

Pass 3 · [Requests](vllm-3.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 30.94 | 0.776 | 4.61 | 5.12 | 5.12 | 6.63 | 5.13 | 5.95 | 24 | – |
| 8 | 30.20 | 0.795 | 4.62 | 9.15 | 9.15 | 11.69 | 9.15 | 5.81 | 24 | – |
| 16 | 25.89 | 0.927 | 5.51 | 13.79 | 13.79 | 18.05 | 13.79 | 5.94 | 24 | – |

### One step per replay

Pass 1 · [Requests](step-1.csv) · [Batches](step-1-batches.csv) · [Replays](step-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.62 | 2.260 | 12.88 | 0.56 | 0.56 | 0.68 | 1.69 | 5.70 | 131 | 12,912 |
| 8 | 7.63 | 3.145 | 17.34 | 0.81 | 0.81 | 1.10 | 2.37 | 5.51 | 106 | 11,808 |
| 16 | 6.56 | 3.660 | 20.62 | 1.14 | 1.30 | 2.10 | 3.26 | 5.63 | 92 | 10,608 |

Pass 2 · [Requests](step-2.csv) · [Batches](step-2-batches.csv) · [Replays](step-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.62 | 2.261 | 12.89 | 0.56 | 0.56 | 0.70 | 1.68 | 5.70 | 132 | 12,960 |
| 8 | 7.86 | 3.055 | 16.84 | 0.86 | 0.86 | 1.01 | 2.45 | 5.51 | 105 | 11,616 |
| 16 | 6.37 | 3.766 | 20.40 | 1.03 | 1.20 | 2.24 | 3.36 | 5.42 | 87 | 10,320 |

Pass 3 · [Requests](step-3.csv) · [Batches](step-3-batches.csv) · [Replays](step-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.63 | 2.257 | 12.87 | 0.58 | 0.58 | 0.71 | 1.72 | 5.70 | 131 | 13,104 |
| 8 | 7.61 | 3.153 | 17.36 | 0.81 | 0.81 | 1.13 | 2.24 | 5.50 | 100 | 11,328 |
| 16 | 6.49 | 3.697 | 20.89 | 1.05 | 1.12 | 2.10 | 3.35 | 5.65 | 91 | 10,656 |

### Conditional loop

Pass 1 · [Requests](conditional-1.csv) · [Batches](conditional-1-batches.csv) · [Replays](conditional-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.71 | 2.240 | 12.77 | 0.55 | 0.55 | 0.65 | 1.70 | 5.70 | 140 | 13,344 |
| 8 | 7.80 | 3.079 | 17.28 | 0.76 | 0.76 | 1.03 | 2.20 | 5.61 | 108 | 11,856 |
| 16 | 6.58 | 3.648 | 19.77 | 1.10 | 1.24 | 2.09 | 3.21 | 5.42 | 93 | 10,752 |

Pass 2 · [Requests](conditional-2.csv) · [Batches](conditional-2-batches.csv) · [Replays](conditional-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.74 | 2.234 | 12.73 | 0.52 | 0.52 | 0.70 | 1.73 | 5.70 | 141 | 13,584 |
| 8 | 7.91 | 3.035 | 17.03 | 0.81 | 0.81 | 1.15 | 2.34 | 5.61 | 115 | 12,336 |
| 16 | 6.65 | 3.610 | 20.67 | 1.02 | 1.08 | 1.97 | 3.52 | 5.73 | 96 | 10,992 |

Pass 3 · [Requests](conditional-3.csv) · [Batches](conditional-3-batches.csv) · [Replays](conditional-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.86 | 2.210 | 12.59 | 0.53 | 0.53 | 0.68 | 1.74 | 5.70 | 138 | 13,440 |
| 8 | 7.81 | 3.074 | 17.22 | 0.80 | 0.80 | 1.11 | 2.33 | 5.60 | 113 | 12,432 |
| 16 | 6.61 | 3.633 | 20.27 | 1.24 | 1.40 | 2.00 | 3.22 | 5.58 | 93 | 10,512 |

### Unrolled window

Pass 1 · [Requests](window-1.csv) · [Batches](window-1-batches.csv) · [Replays](window-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.77 | 2.228 | 12.70 | 0.56 | 0.56 | 0.69 | 1.71 | 5.70 | 140 | 13,344 |
| 8 | 8.04 | 2.986 | 16.73 | 0.77 | 0.77 | 1.08 | 2.39 | 5.60 | 116 | 12,048 |
| 16 | 6.54 | 3.671 | 20.40 | 1.18 | 1.39 | 2.18 | 3.28 | 5.56 | 89 | 10,224 |

Pass 2 · [Requests](window-2.csv) · [Batches](window-2-batches.csv) · [Replays](window-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.65 | 2.254 | 12.85 | 0.51 | 0.51 | 0.70 | 1.71 | 5.70 | 139 | 13,488 |
| 8 | 7.94 | 3.023 | 16.96 | 0.79 | 0.79 | 1.12 | 2.44 | 5.61 | 109 | 11,856 |
| 16 | 6.31 | 3.805 | 21.51 | 1.00 | 1.18 | 1.79 | 3.21 | 5.65 | 90 | 10,464 |

Pass 3 · [Requests](window-3.csv) · [Batches](window-3-batches.csv) · [Replays](window-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.96 | 2.190 | 12.48 | 0.55 | 0.55 | 0.66 | 1.74 | 5.70 | 143 | 14,064 |
| 8 | 8.10 | 2.964 | 16.89 | 0.75 | 0.75 | 1.15 | 2.41 | 5.70 | 118 | 12,480 |
| 16 | 6.24 | 3.846 | 20.83 | 1.12 | 1.26 | 1.92 | 2.94 | 5.42 | 90 | 10,320 |

### Serial · one waveform row

Pass 1 · [Requests](one-serial-1.csv) · [Batches](one-serial-1-batches.csv) · [Replays](one-serial-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.17 | 2.359 | 13.45 | 1.14 | 1.14 | 1.62 | 1.64 | 5.70 | 72 | 9,600 |
| 8 | 8.39 | 2.860 | 16.44 | 1.77 | 1.80 | 2.36 | 2.57 | 5.75 | 71 | 9,600 |
| 16 | 7.77 | 3.089 | 17.59 | 2.25 | 2.77 | 3.96 | 4.26 | 5.70 | 68 | 9,312 |

Pass 2 · [Requests](one-serial-2.csv) · [Batches](one-serial-2-batches.csv) · [Replays](one-serial-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.20 | 2.353 | 13.41 | 1.32 | 1.32 | 1.59 | 1.61 | 5.70 | 72 | 9,600 |
| 8 | 8.44 | 2.844 | 15.66 | 1.77 | 1.80 | 2.25 | 2.46 | 5.50 | 72 | 9,408 |
| 16 | 7.71 | 3.112 | 17.53 | 2.29 | 2.79 | 4.02 | 4.09 | 5.63 | 67 | 9,168 |

Pass 3 · [Requests](one-serial-3.csv) · [Batches](one-serial-3-batches.csv) · [Replays](one-serial-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.33 | 2.324 | 13.25 | 1.23 | 1.23 | 1.60 | 1.62 | 5.70 | 72 | 9,600 |
| 8 | 8.38 | 2.863 | 16.46 | 1.79 | 1.82 | 2.37 | 2.57 | 5.75 | 71 | 9,600 |
| 16 | 7.74 | 3.100 | 17.04 | 2.21 | 2.76 | 3.98 | 4.27 | 5.50 | 68 | 9,072 |

### Overlap · one waveform row

Pass 1 · [Requests](one-overlap-1.csv) · [Batches](one-overlap-1-batches.csv) · [Replays](one-overlap-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.67 | 2.249 | 12.82 | 0.65 | 0.65 | 0.72 | 1.75 | 5.70 | 107 | 11,280 |
| 8 | 8.23 | 2.917 | 16.34 | 0.94 | 0.99 | 1.33 | 2.51 | 5.60 | 78 | 9,792 |
| 16 | 7.56 | 3.175 | 17.30 | 1.46 | 1.86 | 2.85 | 4.26 | 5.45 | 75 | 9,408 |

Pass 2 · [Requests](one-overlap-2.csv) · [Batches](one-overlap-2-batches.csv) · [Replays](one-overlap-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.65 | 2.253 | 12.84 | 0.63 | 0.63 | 0.72 | 1.71 | 5.70 | 107 | 11,280 |
| 8 | 8.23 | 2.916 | 16.36 | 0.94 | 0.99 | 1.31 | 2.50 | 5.61 | 78 | 9,792 |
| 16 | 7.42 | 3.235 | 17.92 | 1.56 | 2.02 | 2.92 | 3.68 | 5.54 | 72 | 9,216 |

Pass 3 · [Requests](one-overlap-3.csv) · [Batches](one-overlap-3-batches.csv) · [Replays](one-overlap-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.72 | 2.239 | 12.76 | 0.62 | 0.62 | 0.76 | 1.71 | 5.70 | 108 | 11,328 |
| 8 | 8.29 | 2.893 | 16.64 | 0.95 | 0.98 | 1.34 | 2.51 | 5.75 | 78 | 9,936 |
| 16 | 7.65 | 3.137 | 17.67 | 1.48 | 2.15 | 3.10 | 4.18 | 5.63 | 73 | 9,456 |

### Serial · batched waveform

Pass 1 · [Requests](many-serial-1.csv) · [Batches](many-serial-1-batches.csv) · [Replays](many-serial-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.03 | 2.393 | 13.64 | 1.28 | 1.28 | 1.58 | 1.64 | 5.70 | 72 | 9,600 |
| 8 | 7.90 | 3.039 | 17.17 | 1.78 | 1.80 | 2.32 | 2.41 | 5.65 | 72 | 9,792 |
| 16 | 6.30 | 3.811 | 20.13 | 2.04 | 2.24 | 3.07 | 3.50 | 5.28 | 69 | 9,168 |

Pass 2 · [Requests](many-serial-2.csv) · [Batches](many-serial-2-batches.csv) · [Replays](many-serial-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.06 | 2.385 | 13.60 | 1.31 | 1.31 | 1.59 | 1.64 | 5.70 | 72 | 9,600 |
| 8 | 7.90 | 3.037 | 17.46 | 1.67 | 1.72 | 2.26 | 2.24 | 5.75 | 71 | 9,744 |
| 16 | 6.69 | 3.587 | 20.31 | 1.98 | 2.17 | 3.43 | 3.57 | 5.66 | 69 | 9,648 |

Pass 3 · [Requests](many-serial-3.csv) · [Batches](many-serial-3-batches.csv) · [Replays](many-serial-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.05 | 2.387 | 13.61 | 1.26 | 1.26 | 1.57 | 1.61 | 5.70 | 72 | 9,600 |
| 8 | 7.82 | 3.071 | 17.23 | 1.70 | 1.75 | 2.28 | 2.26 | 5.61 | 72 | 9,648 |
| 16 | 6.77 | 3.547 | 20.23 | 2.17 | 2.39 | 3.37 | 3.87 | 5.70 | 68 | 9,648 |

### Overlap · batched waveform

Pass 1 · [Requests](many-overlap-1.csv) · [Batches](many-overlap-1-batches.csv) · [Replays](many-overlap-1-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.62 | 2.261 | 12.89 | 0.56 | 0.56 | 0.71 | 1.59 | 5.70 | 129 | 13,008 |
| 8 | 7.66 | 3.132 | 17.24 | 0.78 | 0.78 | 1.08 | 2.33 | 5.50 | 113 | 12,096 |
| 16 | 6.44 | 3.727 | 20.15 | 1.11 | 1.33 | 1.97 | 3.24 | 5.41 | 90 | 10,656 |

Pass 2 · [Requests](many-overlap-2.csv) · [Batches](many-overlap-2-batches.csv) · [Replays](many-overlap-2-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.76 | 2.230 | 12.71 | 0.54 | 0.54 | 0.72 | 1.69 | 5.70 | 133 | 13,200 |
| 8 | 7.81 | 3.074 | 17.25 | 0.78 | 0.78 | 1.13 | 2.29 | 5.61 | 107 | 11,856 |
| 16 | 6.53 | 3.673 | 19.98 | 1.14 | 1.37 | 2.07 | 3.28 | 5.44 | 87 | 10,272 |

Pass 3 · [Requests](many-overlap-3.csv) · [Batches](many-overlap-3-batches.csv) · [Replays](many-overlap-3-replays.csv)

| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.66 | 2.251 | 12.83 | 0.55 | 0.55 | 0.67 | 1.68 | 5.70 | 139 | 13,488 |
| 8 | 7.63 | 3.146 | 17.34 | 0.86 | 0.86 | 1.09 | 2.28 | 5.51 | 105 | 11,664 |
| 16 | 6.48 | 3.705 | 20.37 | 1.10 | 1.30 | 2.08 | 3.35 | 5.50 | 90 | 10,512 |
