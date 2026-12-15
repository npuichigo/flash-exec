# Qwen3.5-0.8B paired attention results

Each row pools six GSM8K passes. Hits are strict matches per 1,319 questions.
Times are medians of per-pass p95s in milliseconds. CPU µs/token includes
the streaming client and its workers. [Methods and settings](reproduce.md)

## 8 clients

| Configuration | Hits | Correct/s | Tokens/s | First | Gap | Completion | CPU µs/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate | 670 | 18.31 | 7,337 | 7.15 | 2.00 | 540.18 | 148.58 |
| Paired | 679 | 21.74 | 8,568 | 6.89 | 1.61 | 455.11 | 127.62 |
| Separate · delay 4 | 670 | 18.10 | 7,256 | 13.67 | 1.99 | 538.42 | 149.89 |
| Paired · delay 4 | 679 | 21.60 | 8,510 | 11.78 | 1.58 | 452.22 | 128.56 |
| Paired · delay 4 · short | 679 | 23.41 | 9,225 | 10.64 | 1.43 | 413.59 | 118.87 |
| vLLM · K=4 | 676–691 | 14.87 | 5,822 | 41.71 | 3.08 | 602.19 | 186.05 |
| SGLang · K=4 | 692–694 | 12.93 | 5,011 | 36.41 | 4.78 | 707.07 | 224.01 |

## 32 clients

| Configuration | Hits | Correct/s | Tokens/s | First | Gap | Completion | CPU µs/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate | 670 | 45.41 | 18,201 | 8.86 | 5.38 | 848.01 | 60.98 |
| Paired | 679 | 52.29 | 20,605 | 8.39 | 4.96 | 742.99 | 54.11 |
| Separate · delay 4 | 670 | 48.93 | 19,610 | 19.75 | 5.29 | 775.35 | 56.56 |
| Paired · delay 4 | 679 | 56.21 | 22,151 | 17.71 | 4.94 | 682.15 | 50.25 |
| Paired · delay 4 · short | 679 | 59.86 | 23,590 | 16.60 | 4.60 | 636.76 | 47.25 |
| vLLM · K=4 | 674–695 | 29.21 | 11,451 | 60.50 | 19.82 | 1251.33 | 100.77 |
| SGLang · K=4 | 685–691 | 23.80 | 9,325 | 49.61 | 18.78 | 1547.92 | 123.01 |

## 64 clients

| Configuration | Hits | Correct/s | Tokens/s | First | Gap | Completion | CPU µs/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate | 678 | 64.35 | 25,256 | 12.69 | 6.41 | 1095.52 | 43.73 |
| Paired | 675 | 70.66 | 28,125 | 25.08 | 5.95 | 1047.96 | 40.09 |
| Separate · delay 4 | 677 | 73.43 | 28,886 | 38.83 | 6.65 | 946.57 | 38.68 |
| Paired · delay 4 | 674 | 81.03 | 32,308 | 26.34 | 6.31 | 899.65 | 34.94 |
| Paired · delay 4 · short | 674 | 84.81 | 33,811 | 25.14 | 5.98 | 862.97 | 33.06 |
| vLLM · K=4 | 683–698 | 36.14 | 14,102 | 85.63 | 28.40 | 2035.88 | 83.07 |
| SGLang · K=5 | 687–691 | 31.55 | 12,277 | 52.63 | 22.01 | 2224.49 | 95.74 |

## 25 arrivals/s

| Configuration | Hits | Correct/s | Tokens/s | First | Gap | Completion | CPU µs/token | Dispatch | First after dispatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired | 679 | 12.84 | 5,059 | 6.06 | 1.65 | 418.17 | 208.48 | 1.06 | 5.37 |
| Paired · delay 4 | 679 | 12.84 | 5,059 | 12.07 | 1.65 | 423.09 | 208.91 | 1.06 | 11.45 |
| vLLM · K=4 | 685–695 | 13.02 | 5,047 | 73.10 | 3.86 | 699.71 | 211.07 | 1.29 | 72.31 |
| SGLang · K=4 | 679–692 | 12.88 | 5,045 | 46.05 | 4.87 | 816.62 | 221.47 | 1.24 | 45.45 |

## 55 arrivals/s

| Configuration | Hits | Correct/s | Tokens/s | First | Gap | Completion | CPU µs/token | Dispatch | First after dispatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired | 679 | 27.97 | 11,020 | 7.06 | 4.04 | 513.37 | 99.66 | 1.03 | 6.51 |
| Paired · delay 4 | 679 | 27.96 | 11,019 | 13.88 | 1.96 | 497.12 | 99.66 | 1.02 | 13.33 |
| vLLM · K=4 | 681–689 | 27.90 | 10,857 | 69.72 | 20.01 | 1261.97 | 103.13 | 1.81 | 67.50 |
| SGLang · K=4 | 686–690 | 27.94 | 10,879 | 367.05 | 21.28 | 2088.68 | 106.95 | 331.63 | 49.42 |

## 130 arrivals/s

| Configuration | Hits | Correct/s | Tokens/s | First | Gap | Completion | CPU µs/token | Dispatch | First after dispatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate | 674–677 | 60.70 | 23,891 | 383.75 | 6.27 | 1173.49 | 47.14 | 375.97 | 9.20 |
| Paired | 676–682 | 63.97 | 25,390 | 100.64 | 5.72 | 920.24 | 44.54 | 93.71 | 8.53 |
| Separate · delay 4 | 671–676 | 62.91 | 24,854 | 71.38 | 6.19 | 859.37 | 45.57 | 53.73 | 21.61 |
| Paired · delay 4 | 678–682 | 64.36 | 25,436 | 19.81 | 5.39 | 722.74 | 44.05 | 1.10 | 18.55 |

## 150 arrivals/s

| Configuration | Hits | Correct/s | Tokens/s | First | Gap | Completion | CPU µs/token | Dispatch | First after dispatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate | 675–676 | 64.08 | 25,238 | 1055.65 | 6.32 | 1625.42 | 44.80 | 1048.04 | 9.39 |
| Paired | 676–677 | 69.20 | 27,415 | 487.25 | 5.85 | 1155.21 | 41.61 | 480.66 | 8.78 |
| Separate · delay 4 | 674–677 | 69.55 | 27,356 | 339.66 | 6.49 | 1026.18 | 41.95 | 323.27 | 23.39 |
| Paired · delay 4 | 677–682 | 73.55 | 29,130 | 94.83 | 5.87 | 830.68 | 38.92 | 79.81 | 20.46 |

## Changing only attention

For each delay, compare paired against separate attention at the same load.
Gains and losses count all 7,914 question comparisons per row, matched by
question, order and pass. The same questions recur in each pass.

| Load | Delay | Correct/s | Tokens/s | Newly correct | Newly incorrect |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 clients | 0 | +18.8% | +16.8% | 288 | 234 |
| 8 clients | 4 | +19.3% | +17.3% | 288 | 234 |
| 32 clients | 0 | +15.1% | +13.2% | 288 | 234 |
| 32 clients | 4 | +14.9% | +13.0% | 288 | 234 |
| 64 clients | 0 | +9.8% | +11.4% | 216 | 234 |
| 64 clients | 4 | +10.3% | +11.8% | 216 | 234 |
| 130/s | 0 | +5.4% | +6.3% | 225 | 207 |
| 130/s | 4 | +2.3% | +2.3% | 248 | 210 |
| 150/s | 0 | +8.0% | +8.6% | 224 | 217 |
| 150/s | 4 | +5.8% | +6.5% | 234 | 211 |
