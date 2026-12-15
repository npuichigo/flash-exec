# Qwen3.5-0.8B prompt admission on one H100

[Interpretation](README.md) · [Reproduce](reproduce.md) · [CSV](summary.csv)

Each row covers six runs of 1,319 questions. Rates pool counts and wall time.
Every latency is a median of six per-run p95s in milliseconds.
First and finish start at scheduled arrival, or at submission for 64 continuous clients.
Dispatch measures time until the client starts the request. After measures time
from dispatch to first token. The two p95s can come from different requests.

| Load | Policy | Correct | Correct/s | Dispatch | After | First | Finish | Gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [64 clients](reports/qwen3.5-0.8b/scale-64) | Immediate | 675 | 76.10 | — | — | 31.30 | 974.97 | 5.67 |
| [64 clients](reports/qwen3.5-0.8b/scale-64) | Delay 4 | 674 | 88.46 | — | — | 24.55 | 822.16 | 5.99 |
| [64 clients](reports/qwen3.5-0.8b/scale-64) | Delay 4 at 32+ | 674 | 88.25 | — | — | 31.49 | 828.41 | 6.00 |
| [55/s](reports/qwen3.5-0.8b/arrivals-55) | Immediate | 679 | 27.98 | 1.02 | 6.42 | 6.97 | 488.37 | 3.91 |
| [55/s](reports/qwen3.5-0.8b/arrivals-55) | Delay 4 | 679 | 27.97 | 1.02 | 13.06 | 13.54 | 478.08 | 1.85 |
| [55/s](reports/qwen3.5-0.8b/arrivals-55) | Delay 4 at 32+ | 679 | 27.98 | 1.02 | 6.40 | 6.94 | 488.97 | 3.91 |
| [130/s](reports/qwen3.5-0.8b/arrivals-130) | Immediate | 676–682 | 64.28 | 30.57 | 8.17 | 37.76 | 804.26 | 5.33 |
| [130/s](reports/qwen3.5-0.8b/arrivals-130) | Delay 4 | 680–692 | 65.14 | 1.06 | 17.14 | 17.79 | 660.87 | 5.08 |
| [130/s](reports/qwen3.5-0.8b/arrivals-130) | Delay 4 at 32+ | 676–690 | 64.56 | 1.06 | 17.33 | 17.99 | 698.17 | 5.08 |
| [150/s](reports/qwen3.5-0.8b/arrivals-150) | Immediate | 674–678 | 71.44 | 242.32 | 8.81 | 248.74 | 992.55 | 5.59 |
| [150/s](reports/qwen3.5-0.8b/arrivals-150) | Delay 4 | 674–681 | 73.52 | 16.88 | 18.84 | 31.38 | 726.86 | 5.51 |
| [150/s](reports/qwen3.5-0.8b/arrivals-150) | Delay 4 at 32+ | 674–682 | 73.33 | 16.75 | 18.91 | 31.24 | 741.39 | 5.50 |
| [Burst A](reports/qwen3.5-0.8b/bursts) | Immediate | 678–680 | 48.30 | 118.41 | 8.56 | 124.62 | 841.16 | 5.51 |
| [Burst A](reports/qwen3.5-0.8b/bursts) | Delay 4 | 679–680 | 48.82 | 4.52 | 18.78 | 21.33 | 628.31 | 5.29 |
| [Burst A](reports/qwen3.5-0.8b/bursts) | Delay 4 at 32+ | 678–680 | 48.76 | 6.99 | 18.80 | 22.07 | 641.01 | 5.30 |
| [Burst B](reports/qwen3.5-0.8b/bursts2) | Immediate | 677–680 | 48.11 | 120.19 | 8.51 | 126.52 | 844.77 | 5.52 |
| [Burst B](reports/qwen3.5-0.8b/bursts2) | Delay 4 | 679–680 | 48.71 | 1.17 | 18.38 | 19.31 | 615.57 | 5.26 |
| [Burst B](reports/qwen3.5-0.8b/bursts2) | Delay 4 at 32+ | 678–680 | 48.67 | 1.18 | 18.46 | 19.41 | 623.26 | 5.27 |

## Inside each burst trace

Each trace alternates 40 and 160 arrivals/s twice. Group by scheduled arrival,
including requests that finished after a phase change. The first request belongs
to the light phase, giving 281 light and 1,038 busy requests per run.

| Trace | Phase | Policy | Dispatch | First | After | Finish |
|---|---|---|---:|---:|---:|---:|
| A | light | Immediate | 1.05 | 6.63 | 5.85 | 470.64 |
| A | light | Delay 4 | 1.05 | 12.54 | 12.08 | 467.84 |
| A | light | Delay 4 at 32+ | 1.03 | 7.09 | 6.55 | 471.11 |
| A | busy | Immediate | 123.71 | 129.32 | 8.66 | 922.89 |
| A | busy | Delay 4 | 11.48 | 24.29 | 19.12 | 695.92 |
| A | busy | Delay 4 at 32+ | 12.04 | 26.18 | 19.10 | 708.02 |
| B | light | Immediate | 1.04 | 6.42 | 5.79 | 489.50 |
| B | light | Delay 4 | 1.00 | 12.56 | 11.94 | 475.21 |
| B | light | Delay 4 at 32+ | 1.04 | 6.50 | 6.03 | 481.40 |
| B | busy | Immediate | 123.66 | 130.14 | 8.63 | 916.55 |
| B | busy | Delay 4 | 1.25 | 19.77 | 18.68 | 679.66 |
| B | busy | Delay 4 at 32+ | 1.25 | 19.89 | 18.71 | 684.64 |
