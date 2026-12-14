# Starting a batch on the engine worker

A single H100 ran Qwen3-0.6B BF16 with the Hopper backend. Both arms use the same `when_all` and token callbacks. The control starts on the caller under `Engine::Group`. The second arm uses `starts_on(engine.get_scheduler(), work)`. One extra scheduling operation hands the group to the worker for admission. There is no scheduler transfer per token.

Each cell is the median of within-pair differences, scheduled minus control. Positive values mean more time. Brackets show a 95% percentile bootstrap interval resampling the 2-pair order blocks. We exclude warmup.

| Workload | Pairs per run | Extra time to last token, run A | Run B |
| --- | ---: | ---: | ---: |
| One short reply, 2 tokens | 2,040 | +0.46 µs [0.17, 0.79] | +0.51 µs [0.23, 0.78] |
| Eight replies, 128 tokens each | 96 | +42.42 µs [5.70, 82.29] | +35.21 µs [−30.20, 70.98] |

The control took about 2.28 ms and 158.5 ms respectively. The short request had a small repeatable cost. The magnitude of the long-batch difference is less certain. The first token clock is for request zero. Slot release includes the lookahead frame for the short reply. The paired inputs, output hashes, GPU frame counts and numbers of sampled tokens matched in both arms.

Use a Hopper build with `FLASH_EXEC_BUILD_BENCHMARKS=ON`. From the root of the repository, run the following commands.

```sh
build/bench-stream --admission build/qwen.fxq results/async-20261214/data/prompts.txt 96 2040 > trial.csv
python3 results/async-20261214/admission/summary.py trial.csv
```

Omit the CSV argument to check [run A](h100-a.csv) and [run B](h100-b.csv).
