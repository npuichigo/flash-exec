# Qwen3.5-0.8B recurrent update results

Each row pools six GSM8K passes. Hits are strict matches per 1,319 questions.
Times are medians of per-pass p95s in milliseconds. CPU µs/token includes
the streaming client and its workers. [Methods and settings](reproduce.md)

## 8 clients

| Configuration | Hits | Correct/s | Tokens/s | First | Gap | Completion | CPU µs/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix write | 679 | 21.71 | 8,555 | 6.90 | 1.62 | 455.74 | 128.04 |
| Compact | 679 | 22.16 | 8,732 | 6.89 | 1.58 | 446.31 | 125.55 |
| Matrix write · delay 4 | 679 | 21.54 | 8,490 | 11.75 | 1.58 | 453.79 | 129.02 |
| Compact · delay 4 | 679 | 21.96 | 8,654 | 11.61 | 1.55 | 445.38 | 126.59 |
| Read after draft · delay 4 | 679 | 21.80 | 8,591 | 11.46 | 1.56 | 448.85 | 127.51 |
| Launch ahead · delay 4 | 679 | 21.63 | 8,525 | 15.09 | 1.55 | 446.79 | 128.23 |
| Compact · delay 4 · short | 679 | 23.88 | 9,411 | 10.55 | 1.40 | 404.75 | 116.51 |
| vLLM · K=4 | 673–695 | 14.78 | 5,806 | 40.83 | 3.16 | 600.89 | 187.01 |
| SGLang · K=4 | 693–694 | 12.83 | 4,972 | 36.43 | 4.80 | 709.43 | 225.35 |

## 32 clients

| Configuration | Hits | Correct/s | Tokens/s | First | Gap | Completion | CPU µs/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix write | 679 | 51.28 | 20,209 | 8.53 | 5.02 | 758.83 | 54.45 |
| Compact | 679 | 53.86 | 21,224 | 8.38 | 4.87 | 720.48 | 52.31 |
| Matrix write · delay 4 | 679 | 55.21 | 21,757 | 18.21 | 4.90 | 690.00 | 50.70 |
| Compact · delay 4 | 679 | 58.31 | 22,979 | 17.38 | 4.79 | 655.53 | 48.54 |
| Read after draft · delay 4 | 679 | 57.17 | 22,530 | 17.71 | 4.82 | 669.86 | 49.27 |
| Launch ahead · delay 4 | 679 | 58.80 | 23,171 | 20.77 | 4.83 | 644.62 | 47.97 |
| Compact · delay 4 · short | 679 | 61.03 | 24,051 | 16.80 | 4.49 | 622.68 | 46.14 |
| vLLM · K=4 | 678–695 | 17.73 | 6,946 | 99.82 | 29.55 | 2028.47 | 155.92 |
| SGLang · K=4 | 682–689 | 17.90 | 7,025 | 69.72 | 26.72 | 2039.41 | 154.98 |

## 64 clients

| Configuration | Hits | Correct/s | Tokens/s | First | Gap | Completion | CPU µs/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix write | 675 | 70.94 | 28,236 | 19.58 | 5.94 | 1048.16 | 39.09 |
| Compact | 675 | 76.24 | 30,347 | 16.23 | 5.63 | 967.89 | 36.61 |
| Matrix write · delay 4 | 674 | 80.38 | 32,051 | 39.08 | 6.30 | 915.04 | 35.76 |
| Compact · delay 4 | 674 | 87.96 | 35,074 | 31.87 | 6.00 | 829.81 | 33.09 |
| Read after draft · delay 4 | 674 | 87.19 | 34,765 | 24.95 | 6.03 | 828.15 | 32.78 |
| Launch ahead · delay 4 | 674 | 87.42 | 34,848 | 38.53 | 6.16 | 826.60 | 32.38 |
| Compact · delay 4 · short | 674 | 92.43 | 36,849 | 26.59 | 5.69 | 784.30 | 31.54 |
| vLLM · K=4 | 684–698 | 29.07 | 11,290 | 123.56 | 34.23 | 2470.63 | 100.41 |
| SGLang · K=5 | 687–693 | 30.24 | 11,733 | 62.47 | 25.98 | 2306.04 | 98.90 |

## 25 arrivals/s

| Configuration | Hits | Correct/s | Tokens/s | First | Gap | Completion | CPU µs/token | Dispatch | First after dispatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact | 679 | 12.84 | 5,060 | 6.05 | 1.60 | 413.52 | 208.91 | 1.06 | 5.42 |
| Compact · delay 4 | 679 | 12.84 | 5,059 | 11.94 | 1.59 | 417.73 | 209.17 | 1.06 | 11.36 |
| vLLM · K=4 | 684–691 | 12.95 | 5,054 | 54.12 | 3.28 | 599.02 | 207.03 | 1.28 | 53.50 |
| SGLang · K=4 | 679–689 | 12.87 | 5,048 | 42.56 | 4.56 | 753.53 | 222.86 | 1.22 | 41.89 |

## 55 arrivals/s

| Configuration | Hits | Correct/s | Tokens/s | First | Gap | Completion | CPU µs/token | Dispatch | First after dispatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact | 679 | 27.98 | 11,024 | 6.95 | 3.92 | 488.83 | 99.46 | 1.03 | 6.39 |
| Compact · delay 4 | 679 | 27.97 | 11,023 | 13.49 | 1.85 | 477.00 | 99.21 | 1.03 | 12.93 |
| vLLM · K=4 | 682–698 | 28.11 | 10,915 | 86.55 | 21.57 | 1475.60 | 103.09 | 11.24 | 76.55 |
| SGLang · K=4 | 686–693 | 27.70 | 10,761 | 511.75 | 23.61 | 2261.45 | 108.23 | 475.40 | 52.12 |

## 130 arrivals/s

| Configuration | Hits | Correct/s | Tokens/s | First | Gap | Completion | CPU µs/token | Dispatch | First after dispatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix write | 676–681 | 64.02 | 25,386 | 106.54 | 5.73 | 919.77 | 43.98 | 99.92 | 8.65 |
| Compact | 676–681 | 64.17 | 25,478 | 32.44 | 5.34 | 805.87 | 44.41 | 25.31 | 8.17 |
| Matrix write · delay 4 | 678–684 | 64.38 | 25,480 | 20.09 | 5.42 | 743.37 | 44.16 | 1.15 | 18.80 |
| Compact · delay 4 | 682–693 | 65.02 | 25,420 | 17.81 | 5.06 | 656.68 | 43.67 | 1.04 | 17.15 |
| Read after draft · delay 4 | 681–687 | 64.75 | 25,420 | 17.74 | 5.12 | 669.41 | 44.13 | 1.06 | 17.08 |
| Launch ahead · delay 4 | 680–688 | 64.69 | 25,381 | 21.93 | 5.16 | 660.30 | 43.79 | 1.05 | 21.38 |
| Compact · delay 4 · short | 679–689 | 65.05 | 25,554 | 16.05 | 4.65 | 604.30 | 44.47 | 1.02 | 15.56 |

## 150 arrivals/s

| Configuration | Hits | Correct/s | Tokens/s | First | Gap | Completion | CPU µs/token | Dispatch | First after dispatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix write | 677–678 | 69.07 | 27,345 | 509.72 | 5.89 | 1167.61 | 41.03 | 503.51 | 8.93 |
| Compact | 676–679 | 71.43 | 28,345 | 255.75 | 5.62 | 1001.78 | 40.38 | 248.83 | 8.66 |
| Matrix write · delay 4 | 678–682 | 73.25 | 29,053 | 109.01 | 5.95 | 836.85 | 39.51 | 94.97 | 20.63 |
| Compact · delay 4 | 675–682 | 73.54 | 29,113 | 31.57 | 5.49 | 716.14 | 39.52 | 17.00 | 18.97 |
| Compact · delay 4 · short | 679–686 | 74.29 | 29,297 | 18.50 | 4.99 | 651.89 | 38.83 | 1.15 | 16.79 |

## 64 clients on a second GPU

| Configuration | Hits | Correct/s | Tokens/s | First | Gap | Completion | CPU µs/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact | 675 | 75.19 | 29,927 | 13.81 | 5.74 | 983.90 | 38.17 |
| Compact · delay 4 | 674 | 87.82 | 35,018 | 24.90 | 6.04 | 826.07 | 33.22 |
| vLLM · K=4 | 672–691 | 34.21 | 13,434 | 88.16 | 29.41 | 2064.80 | 87.08 |
| vLLM · CUDA 13 JIT | 674–696 | 34.61 | 13,527 | 88.11 | 28.77 | 2166.02 | 86.43 |
| vLLM · CUDA 13 JIT · full graphs | 681–699 | 28.32 | 11,034 | 107.24 | 31.51 | 2536.18 | 103.82 |
| SGLang · K=5 | 688–695 | 31.16 | 12,083 | 52.97 | 22.92 | 2256.70 | 97.25 |
| SGLang · mixed chunks | 672–693 | 24.93 | 9,727 | 61.32 | 25.86 | 2910.49 | 122.15 |

## Changing only the recurrent update

Compare compact updates and matrix writes at the same load and prompt delay.
Gains and losses count all 7,914 question comparisons per row, matched by
question, order and pass. The same questions recur in each pass.

| Load | Delay | Correct/s | Tokens/s | Newly correct | Newly incorrect |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 clients | 0 | +2.1% | +2.1% | 0 | 0 |
| 8 clients | 4 | +1.9% | +1.9% | 0 | 0 |
| 32 clients | 0 | +5.0% | +5.0% | 0 | 0 |
| 32 clients | 4 | +5.6% | +5.6% | 0 | 0 |
| 64 clients | 0 | +7.5% | +7.5% | 0 | 0 |
| 64 clients | 4 | +9.4% | +9.4% | 0 | 0 |
| 130/s | 0 | +0.2% | +0.4% | 46 | 51 |
| 130/s | 4 | +1.0% | -0.2% | 73 | 39 |
| 150/s | 0 | +3.4% | +3.7% | 11 | 9 |
| 150/s | 4 | +0.4% | +0.2% | 45 | 46 |
