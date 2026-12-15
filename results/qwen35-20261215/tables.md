# Qwen3.5-0.8B on GSM8K

See [the method and run order](README.md#method) before comparing rows.
Pooled rates include all 1,319 questions in each pass. The range gives
the slowest and fastest single-pass rates. Both p95 columns show the
median of per-pass percentiles in milliseconds. Hits are per pass.

## Engines and CUDA changes

Six full passes per row.

| Clients | Case | Correct/s | Range | Tokens/s | First p95 | Gap p95 | Hits |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | Original | 15.99 | 15.85–16.12 | 6,368 | 13.02 | 2.11 | 674–675 |
| 8 | Parallel convolution | 17.25 | 17.05–17.37 | 6,875 | 7.99 | 2.10 | 674–675 |
| 8 | Parallel, fresh process | 17.38 | 17.23–17.49 | 6,921 | 8.07 | 2.09 | 674–676 |
| 8 | Grouped prompt graphs | 17.54 | 17.46–17.70 | 7,031 | 7.17 | 2.09 | 670 |
| 8 | Grouped, fresh process | 17.64 | 17.59–17.70 | 7,072 | 7.15 | 2.08 | 670 |
| 8 | Fused decode | 18.38 | 18.22–18.48 | 7,368 | 7.09 | 1.99 | 670 |
| 8 | vLLM · K=4 | 14.13 | 13.04–14.90 | 5,517 | 45.96 | 3.18 | 680–694 |
| 8 | SGLang · K=4 | 11.16 | 9.89–12.43 | 4,327 | 45.27 | 5.88 | 692–694 |
| 32 | Original | 35.80 | 34.18–37.07 | 14,206 | 15.79 | 8.50 | 677 |
| 32 | Parallel convolution | 42.65 | 39.65–44.36 | 16,925 | 9.58 | 5.71 | 677 |
| 32 | Parallel, fresh process | 42.64 | 39.55–44.28 | 16,920 | 9.65 | 5.72 | 677 |
| 32 | Grouped prompt graphs | 44.08 | 43.20–44.72 | 17,666 | 9.54 | 5.45 | 670 |
| 32 | Grouped, fresh process | 44.17 | 42.93–44.68 | 17,702 | 9.50 | 5.42 | 670 |
| 32 | Fused decode | 45.15 | 44.24–45.47 | 18,095 | 9.35 | 5.37 | 670 |
| 32 | vLLM · K=4 | 29.28 | 27.47–30.36 | 11,410 | 60.05 | 19.73 | 680–693 |
| 32 | SGLang · K=4 | 23.76 | 22.59–24.27 | 9,272 | 48.73 | 18.48 | 686–691 |
| 64 | Original | 47.99 | 44.58–50.02 | 18,793 | 21.95 | 10.01 | 680 |
| 64 | Parallel convolution | 57.97 | 51.58–61.34 | 22,697 | 14.22 | 6.97 | 680–681 |
| 64 | Parallel, fresh process | 58.36 | 53.18–61.29 | 22,853 | 11.94 | 6.97 | 680 |
| 64 | Grouped prompt graphs | 62.16 | 59.51–63.20 | 24,392 | 13.15 | 6.53 | 678 |
| 64 | Grouped, fresh process | 61.87 | 59.09–63.19 | 24,277 | 13.11 | 6.54 | 678 |
| 64 | Fused decode | 63.80 | 61.03–65.11 | 25,035 | 12.82 | 6.40 | 678 |
| 64 | vLLM · K=4 | 34.42 | 33.27–36.14 | 13,427 | 94.95 | 29.56 | 681–698 |
| 64 | SGLang · K=5 | 31.15 | 30.38–32.04 | 12,140 | 53.43 | 23.57 | 684–692 |

## Verification schedules

Six full passes per row.

| Clients | Case | Correct/s | Range | Tokens/s | First p95 | Gap p95 | Hits |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | Autoregressive · 2 frames | 12.00 | 11.87–12.07 | 4,779 | 8.69 | 1.70 | 674–675 |
| 8 | Late readback · 1 frame | 17.11 | 16.91–17.22 | 6,817 | 7.84 | 2.12 | 674–675 |
| 8 | Early readback · 1 frame | 17.22 | 16.87–17.36 | 6,853 | 7.60 | 2.11 | 673–676 |
| 8 | Late readback · 2 frames | 17.03 | 16.65–17.21 | 6,789 | 8.06 | 2.14 | 673–675 |
| 8 | Early readback · 2 frames | 17.24 | 17.06–17.36 | 6,865 | 8.12 | 2.11 | 674–675 |
| 8 | Launch ahead · 2 frames | 17.03 | 16.82–17.19 | 6,779 | 11.23 | 2.14 | 673–676 |
| 32 | Autoregressive · 2 frames | 31.72 | 29.87–32.68 | 12,596 | 12.67 | 4.87 | 674–677 |
| 32 | Late readback · 1 frame | 41.25 | 37.31–43.74 | 16,400 | 14.38 | 5.80 | 673–677 |
| 32 | Early readback · 1 frame | 41.87 | 38.61–43.88 | 16,682 | 14.17 | 5.82 | 670–676 |
| 32 | Late readback · 2 frames | 41.31 | 37.36–43.38 | 16,412 | 14.26 | 5.87 | 675–677 |
| 32 | Early readback · 2 frames | 42.05 | 38.58–43.77 | 16,707 | 10.95 | 5.82 | 673–677 |
| 32 | Launch ahead · 2 frames | 41.41 | 38.49–42.74 | 16,509 | 17.53 | 5.93 | 672–677 |
| 64 | Autoregressive · 2 frames | 46.12 | 43.48–47.76 | 18,315 | 21.20 | 5.66 | 673–677 |
| 64 | Late readback · 1 frame | 58.19 | 52.54–61.55 | 22,783 | 12.55 | 6.97 | 680–681 |
| 64 | Early readback · 1 frame | 56.97 | 50.10–60.79 | 22,328 | 25.52 | 6.97 | 678–681 |
| 64 | Late readback · 2 frames | 55.89 | 48.59–61.18 | 21,918 | 24.30 | 7.00 | 678–680 |
| 64 | Early readback · 2 frames | 56.55 | 49.01–61.46 | 22,198 | 22.18 | 6.99 | 674–680 |
| 64 | Launch ahead · 2 frames | 59.18 | 55.04–62.54 | 23,269 | 31.76 | 7.06 | 673–680 |

## Decode fusion with MTP disabled

Four full passes per row.

| Clients | Case | Correct/s | Range | Tokens/s | First p95 | Gap p95 | Hits |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | Grouped, fresh process | 12.02 | 12.02–12.03 | 4,819 | 8.15 | 1.69 | 670 |
| 8 | Fused decode | 12.51 | 12.50–12.53 | 5,016 | 8.01 | 1.63 | 670 |
| 32 | Grouped, fresh process | 32.35 | 31.79–32.89 | 12,965 | 11.36 | 4.65 | 670 |
| 32 | Fused decode | 32.46 | 32.02–32.77 | 13,008 | 11.31 | 4.62 | 670 |
| 64 | Grouped, fresh process | 47.18 | 46.54–47.82 | 18,908 | 24.08 | 5.43 | 670 |
| 64 | Fused decode | 47.05 | 46.51–47.73 | 18,857 | 21.36 | 5.40 | 670 |

## Paired changes

A gain is a previously incorrect answer that becomes correct. A loss is the reverse.
Counts include all passes, paired by process order, pass and question. Each CUDA
change uses a new run of the preceding build. Each schedule uses the same
autoregressive control at that load.

| Clients | Case | Control | Correct/s change | Gained | Lost |
| ---: | --- | --- | ---: | ---: | ---: |
| 8 | Parallel convolution | Original | +7.9% | 1 | 1 |
| 8 | Grouped prompt graphs | Parallel, fresh process | +0.9% | 54 | 81 |
| 8 | Fused decode | Grouped, fresh process | +4.2% | 0 | 0 |
| 32 | Parallel convolution | Original | +19.1% | 0 | 0 |
| 32 | Grouped prompt graphs | Parallel, fresh process | +3.4% | 42 | 84 |
| 32 | Fused decode | Grouped, fresh process | +2.2% | 0 | 0 |
| 64 | Parallel convolution | Original | +20.8% | 4 | 3 |
| 64 | Grouped prompt graphs | Parallel, fresh process | +6.5% | 30 | 42 |
| 64 | Fused decode | Grouped, fresh process | +3.1% | 0 | 0 |
| 8 | Late readback · 1 frame | Autoregressive · 2 frames | +42.6% | 5 | 5 |
| 8 | Early readback · 1 frame | Autoregressive · 2 frames | +43.5% | 11 | 7 |
| 8 | Late readback · 2 frames | Autoregressive · 2 frames | +42.0% | 6 | 8 |
| 8 | Early readback · 2 frames | Autoregressive · 2 frames | +43.7% | 6 | 6 |
| 8 | Launch ahead · 2 frames | Autoregressive · 2 frames | +42.0% | 14 | 13 |
| 32 | Late readback · 1 frame | Autoregressive · 2 frames | +30.0% | 14 | 12 |
| 32 | Early readback · 1 frame | Autoregressive · 2 frames | +32.0% | 20 | 30 |
| 32 | Late readback · 2 frames | Autoregressive · 2 frames | +30.2% | 14 | 10 |
| 32 | Early readback · 2 frames | Autoregressive · 2 frames | +32.6% | 16 | 12 |
| 32 | Launch ahead · 2 frames | Autoregressive · 2 frames | +30.6% | 24 | 33 |
| 64 | Late readback · 1 frame | Autoregressive · 2 frames | +26.2% | 277 | 250 |
| 64 | Early readback · 1 frame | Autoregressive · 2 frames | +23.5% | 276 | 251 |
| 64 | Late readback · 2 frames | Autoregressive · 2 frames | +21.2% | 273 | 251 |
| 64 | Early readback · 2 frames | Autoregressive · 2 frames | +22.6% | 275 | 257 |
| 64 | Launch ahead · 2 frames | Autoregressive · 2 frames | +28.3% | 269 | 256 |
| 8 | Fused decode · AR | Grouped, fresh process | +4.1% | 0 | 0 |
| 32 | Fused decode · AR | Grouped, fresh process | +0.3% | 0 | 0 |
| 64 | Fused decode · AR | Grouped, fresh process | -0.3% | 0 | 0 |
