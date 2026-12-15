# Running a language model and an image model on one H100

A sender can wait for an observable result, such as the first token from
every text request. A CUDA graph can encode branches whose shapes and
dependencies are known in advance. CUDA green contexts change where
those branches run. These choices can be combined.

[All medians](summary.csv) · [Per-trial reports](reports/) · [Explore the live sender graph](../graph/README.md)

## What can the live engine overlap?

Eight Qwen3-0.6B requests each have 64 input and 128 output tokens.
One DiT-XL/2 image takes 25 DDIM steps and a VAE decode. The
[paired runner](../../../src/workloads/paired.cpp) uses the engine scheduler and
eight generation senders in every text case. The manual control drives
image steps directly and waits for the text result. The composed case
joins a step loop and the text group with `when_all`. The gated case
adds a sender that completes after each request has a token.

These are medians of 18 measured rotations per placement. First token
means the **last of the eight first tokens** observed by the host. Total
time ends after both branches finish. The two columns use separate
processes on the same H100. The split stays in effect on the serial path
too, so its serial baseline leaves SMs unused.

| Schedule | Shared first (ms) | Shared total (ms) | 76/56 split first (ms) | Split total (ms) |
| --- | ---: | ---: | ---: | ---: |
| Text then image | 2.01 | 259.32 | 3.02 | 350.25 |
| Manual overlap | 3.15 | 228.47 | 3.62 | 226.51 |
| `when_all` | 2.98 | 227.84 | 3.60 | 226.62 |
| Image after first tokens | 1.91 | 227.12 | 3.02 | 228.76 |

On shared streams, the gate reduced time to first token by about a
millisecond at almost unchanged total time. A live join and explicit
overlap performed similarly. Partitioning alone gave little benefit for
this live workload. Each case uses the same GPU kernels and one image
step per submission.

## What if the entire schedule is known?

The [placement study](../../../tools/branches.py) interleaves 24
configurations on another H100. It uses a separate CUDA graph for
each static schedule. Both prompt lengths keep 128 outputs per request
and 25 image steps. Live cases allow full-device prefill. The table
gives median milliseconds until **both outputs finish**, 24 observations
per cell.

| Prompt | Schedule | Shared streams | Full green | 84/48 SMs | 76/56 SMs |
| --- | --- | ---: | ---: | ---: | ---: |
| 64 | Live join | 238.52 | 238.81 | 237.40 | 229.00 |
|  | Live, gated | 238.01 | 238.28 | 238.00 | 229.78 |
|  | Two graphs | 238.69 | 238.68 | 237.94 | 230.10 |
|  | Windows | 229.21 | 229.44 | 223.06 | 217.38 |
|  | One graph | 230.11 | 230.11 | 222.08 | 213.51 |
|  | Device loops | — | 228.58 | 222.09 | 213.92 |
| 1,024 | Live join | 302.06 | 302.05 | 281.02 | 280.66 |
|  | Live, gated | 301.81 | 301.89 | 280.03 | 279.88 |
|  | Two graphs | 302.75 | 302.53 | 281.27 | 281.13 |
|  | Windows | 289.12 | 289.32 | 279.80 | 279.67 |
|  | One graph | 290.23 | 290.22 | 279.42 | 279.45 |
|  | Device loops | — | 288.76 | 278.05 | 278.07 |

* **Shared streams** use ordinary CUDA streams. **Full green** gives
  each stream its own green context with access to all 132 SMs. The
  other columns divide SMs between text and image. The runner probed
  [SM coverage](../../../include/flash/models/qwen3/green.hpp) on replay before timing.
* **Live** cases still admit requests through the engine. **Two graphs**
  starts the image stream after the prefill event. **Windows** groups
  five image steps and matching text chunks into each joint replay.
* **One graph** uses two parallel child graphs after prefill and a
  progress counter for host delivery. **Device loops** use two CUDA
  WHILE nodes in one graph. See [the recording paths](../../../src/workloads/branches.cpp).
  The loop test uses distinct green contexts because a prior attempt
  with ordinary streams faulted during instantiation on driver 615.71.09.

For **64 input tokens**, the single graph and a 76/56 SM split
finished in 213.51 ms. The same graph on ordinary streams took 230.11 ms.
Running the live gate on the split took 229.78 ms. At **1,024 input
tokens**, the gap between the single graph and the live gate on the same
split narrowed to 0.43 ms (279.45 vs 279.88). The two loop placements
were effectively tied at about 278 ms.

The fastest joint completion can delay one output. At 1,024 tokens,
the single graph finished the image branch in 172.46 ms on ordinary
streams and 231.76 ms on the 76/56 split. The same two configurations
delivered the first text tokens in 17.06 and 17.19 ms. Choose a placement
with the latency of each output in mind. Image completion is a GPU event
on the recorded paths and a host observation on the live paths.

The fixed graphs use a known batch, ignore EOS and have no mid-run
refill. The timing excludes model loading and graph recording. A
changing set of requests can use the [live engine](../../../src/engine/engine.cpp)
without recording a graph of the whole response. The two studies have
different prefill settings and process layouts. Compare within a study.

## What happens inside the diffusion job?

| Eager reference | Factored graph |
| :---: | :---: |
| ![A macaw from the reference DDIM run](reference.png) | ![The macaw after graph replay](factored.png) |

A latent changes at every denoising step. The class label and the
timestep schedule are known up front. [The factored path](../../../tools/dit.py)
batches the class and time projections across all steps, keeping
the learned weights of each transformer block. With all steps queued,
that change reduced the median from 105.84 to **92.87 ms**.

Another test adds a controlled one-millisecond busy wait after each
completed step. This simulates a CPU consumer. The two-frame path can
run the next GPU step during that work. The table uses medians of 16
rotations on the same H100. Each column is a separate process.

| Factored step loop | No extra CPU work (ms) | 1 ms per completion (ms) |
| --- | ---: | ---: |
| Direct, depth 1 | 93.04 | 117.96 |
| Sender, depth 1 | 93.02 | 117.90 |
| Direct, depth 2 | 92.90 | 93.74 |
| Sender, depth 2 | 92.91 | 93.76 |

Overlapping host work explains the second column's improvement. Without
that work, depth made little difference. All routes use the same
[driver and CUDA graphs](../../../include/flash/graph_loop.hpp).

## Checks and setup

From the checkout root, Python 3.10+ can recompute the medians, check
placement membership and verify report and timing consistency.

```sh
r=results/async-20261214/diffusion
python3 "$r/summary.py" | diff -u "$r/summary.csv" -
```

The image model was [DiT-XL/2-256](https://huggingface.co/facebook/DiT-XL-2-256/tree/eab87f77abd5aef071a632f08807fbaab0b704d0),
BF16, class 88, seed 33, guidance 4.0. The standalone run compared the
first measured image per case to Diffusers' DDIM reference. The factored
graph scored 0.9990 cosine similarity with a 0.0358 tensor RMSE. Joint
trials checked each image and the number of completed steps. These
checks cover one image seed and class. They cannot establish perceptual
quality across prompts.

In the placement sweep, all 576 trials at each input length produced
the same text hash for that length. Seven of eight completions started
with the requested capital city. Every image reached at least 0.9963
cosine similarity. The Qwen3 prompts are padded to length and act as a
smoke test. For natural-stop scoring see the
[serving comparison](../../serving-20261214/README.md).

Build the [Hopper backend](../../../cmake/README.md#cuda-and-real-model-checks)
with `-DFLASH_EXEC_BUILD_GRAPH_LOOP=ON` in `build/gpu`. Use the
[Qwen3-0.6B checkpoint and environment](../../serving-20261214/reproduce.md#models-and-environment)
with Diffusers 0.37.0 and Pillow. Set `MODEL` and `DIT` to the local model
snapshots and `WEIGHTS` to the exported Qwen3 model. The image loader
uses the checkpoint's original PyTorch files. Use a trusted snapshot.
Run these Bash commands with one available H100, default tuning and
one process at a time.

```bash
out=build/dit
mkdir -p "$out"
for delay in 0 1000; do
  python tools/dit.py --model "$DIT" --lib build/gpu/graph-loop.so \
    --out "$out/dit-$delay" --label 88 --steps 25 --warmup 3 --repeat 16 --observer-us "$delay"
done
common=(--model "$MODEL" --dit "$DIT" --weights "$WEIGHTS" --lib build/gpu/paired.so)
for sms in 0 56; do
  python tools/paired.py "${common[@]}" --gates --compact --warmup 3 \
    --repeat 18 --image-sms "$sms" --out "$out/pair-$sms.json"
done
for n in 64 1024; do
  python tools/branches.py "${common[@]}" --compare-placement --warmup 2 \
    --repeat 24 --input "$n" --output 128 --steps 25 --out "$out"
done
```

The placement schedule uses one balanced rotation of all 24 policies.
Each occupies each position once and precedes every other policy once
within rounds. This is one measured cycle on one device per workload.
The host also ran work on other GPUs. GPU process samples at 500 ms
intervals showed a single compute process on each tested card.
