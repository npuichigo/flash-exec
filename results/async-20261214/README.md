# What does stdexec change?

Flash Exec uses senders for requests, token reads and GPU completion.
The scheduling policy controls which work overlaps. These H100 tests
change one part of that design at a time where possible.

## Following a request

| Boundary | Experiment | Result on this workload |
| --- | --- | --- |
| Arrival | [One operation per arrival](online/README.md) | Composing the timer and generation saved one C++ allocation per request against separate operations. |
| Admission | [Start on the engine worker](admission/README.md) | One scheduler transfer added about 0.5 µs to a two-token request. |
| Decode | [Sender window vs direct FIFO](pipeline/README.md) | The paired intervals included zero. Two frames saved about 1.7 ms on eight 128-token replies. |
| Continuous batching | [Swap the frame queue](window/README.md) | The sender window and direct FIFO differed by 0.024% in time per token over 32 pairs of full GSM8K passes. |
| Readback | [Deliver tokens to C++](streaming/README.md) | Resuming on the caller added about 14 µs to the short reply relative to a callback. |
| Lookahead | [One or two frames while the worker waits](lookahead/README.md) | At 64 clients and a 500 µs wait, two frames delivered 127.64 correct/s against 106.15 with one. |
| Execution order | [Replay the GPU and host timelines](timeline/README.md) | With two frames, the median gap between GPU steps stayed near 11 µs across all three wait policies. |
| Idle time | [Wait between missed device polls](progress/README.md) | A 50 µs wait reduced process CPU usage by 71–88% with 0.3–1.7% lower correct answers/s. |
| Slot reuse | [Publish and join MTP completions](verification/README.md) | Waiting for possible EOS avoided one target launch in the short batch. A manual join gave similar times. |

The [serving comparison](../overhead-20261214/README.md) includes the
cost of the client and the effects of variable output lengths. It also
shows how deeper lookahead can improve throughput while delaying the
first token.

## GPU work

* [Overlapping attention](attention/graphs/README.md) saved 5.63 µs per mixed layer on Qwen3-0.6B.

* [Paged KV and attention](attention/README.md) covers FlashInfer,
  FlashAttention 3 and XQA. The application keeps the same sender graph
  across provider choices.
* [Native nvexec](native/README.md) switches how CUDA operations reach a
  stream. Both arms keep the same host request and completion machinery.
* [The sender graph](graph/README.md) combines eight Qwen3 requests and
  one DiT image. Its traces expose the wait for each token milestone.
* [The diffusion study](diffusion/README.md) compares the live join with
  fixed CUDA Graphs and SM partitions, then measures the image loop alone.
* [The diagnostic](diagnostics/README.md) isolates an open BF16
  `initcheck` warning in a standalone cuBLAS test. Its output values
  were correct. The default engine path still produces the warning.
* [The paged attention test](diagnostics/attention.md) reproduced
  incorrect values under `racecheck` in both eager and graph execution.

[Browse all studies](../README.md) · [Implementation](../../docs/design.md)
