# Reproduce the streaming comparison

A run uses one H100 80 GB HBM3, one resident engine and 12 physical CPU
cores on the GPU's socket. Each question starts as pretokenized input.
All engines generate text during the timed pass. The client timestamps
new output IDs as they arrive. A printed character can span several
token IDs. These are local API measurements, without HTTP.

## Checkpoints and software

| Component | Version used |
| --- | --- |
| Qwen3 | [0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca), [1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e), [4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) |
| Qwen3.5 | [0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) with text inputs |
| Flash Exec | [400b0d6](https://github.com/npuichigo/flash-exec/tree/400b0d6), Release, Clang 23.1.4, NVCC 12.8, SM 90, FlashInfer 0.7.7 headers and [pinned stdexec](../../cmake/Stdexec.cmake) |
| Flash Exec client and SGLang | tokenizers 0.23.2, Transformers 5.19.0, PyTorch 2.14.1+cu130, SGLang 1.0.0 and FlashInfer 0.7.4 in the Python environment |
| vLLM | 0.34.0, tokenizers 0.23.3, Transformers 5.22.2, PyTorch 2.14.0+cu130 and FlashInfer 0.7.3 |
| Both hosts | Intel Xeon Platinum 8480+, driver 615.71.09, 700 W GPU limit, Python 3.12.11 and NumPy 2.3.5 |

Use the [Hopper build and Qwen3 export](../../docs/guide.md#generate-tokens-on-an-h100)
or [Qwen3.5 export](../../docs/guide.md#qwen35-with-multi-token-prediction).
The measured `stream.so` was built from [5e2902c](https://github.com/npuichigo/flash-exec/tree/5e2902c).
The later benchmark changes leave the native code unchanged. The JSON
records the library's SHA-256 for identification. A rebuild can change
the hash. For JIT compilation the peer environments had CUDA 13 tools
on `PATH`. We used separate Python environments and disabled telemetry.

## One process

Choose an idle GPU and its local cores. Start in a shell without engine
tuning variables. Use the selected engine's Python environment. Set
`MODEL` to the same local model directory across engines. Set `WEIGHTS`
to its FXQ export for Flash Exec. Run from the project root with Bash.

```bash
mkdir -p build/defaults
data=build/defaults/test.jsonl
curl -fLsS https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl -o "$data"

gpu=0
cores=0-11
engine=flash
family=qwen3-0.6b
clients=64
order=a
draft=0
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export TOKENIZERS_PARALLELISM=false
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS

suite=build/defaults/reports/$family/scale-$clients
mkdir -p "$suite"
name=$engine
args=(--engine-defaults --model "$MODEL" --data "$data" --clients "$clients"
      --seed 1493 --repeat 3 --warmup 2 --max-tokens 512 --host-cpu)
if [[ $family == qwen3.5-0.8b ]]; then
    name=$engine-$draft
    args+=(--qwen35 --draft-tokens "$draft")
fi
if [[ $engine == flash ]]; then
    args+=(--lib build/gpu/stream.so --weights "$WEIGHTS")
fi
taskset -c "$cores" python tools/math_sweep.py "$engine" "${args[@]}" \
  --out "$suite/$name.$order.json"
```

Use `flash`, `vllm` and `sglang`. Set `family` to `qwen3-0.6b`,
`qwen3-1.7b`, `qwen3-4b` or `qwen3.5-0.8b`. Run 8, 16, 32 and 64
closed-loop clients. Other cards on both hosts ran concurrent jobs.
Every process started on a GPU checked for existing compute processes.
The two orders are separate measurements on different cards.

| Order | Qwen3 | Qwen3.5 |
| --- | --- | --- |
| A | Flash Exec → vLLM → SGLang | Same order with `draft=0`, then the same order with `draft=1` |
| B | SGLang → vLLM → Flash Exec | Same order with `draft=1`, then the same order with `draft=0` |

For Qwen3 each model used its own pair of GPUs, one per order.
Qwen3.5 used one pair for 8 and 32 clients and another for 16 and 64.
At each load, all engines and both Qwen3.5 decoding modes in an order
ran on the same card. We excluded initial Qwen3 trials where Flash Exec
delivered only IDs. We reran the complete affected orders with streamed
text. No run is selected by speed or score.

## What each engine chose

The [constructor arguments](../../tools/stream_sweep.py) for vLLM and
SGLang are just the model path, plus the integrated MTP settings when
`draft=1`. The script records those extra arguments as `engine_options`.
Flash Exec loads the Qwen3.5 text decoder. The other engines can also
initialize multimodal components even though every prompt is text.
Qwen3.5 MTP uses a single full-vocabulary draft in Flash Exec,
`method="mtp"` with one speculative token in vLLM, and the built-in
MTP head through SGLang's EAGLE interface with one step, top-k one and
two positions including the target.

| Setting | Flash Exec | vLLM | SGLang |
| --- | ---: | ---: | ---: |
| Context for Qwen3 | 2,048 | 40,960 | 40,960 |
| Context for Qwen3.5 | 2,048 | 262,144 | 262,144 |
| Request limit | 128 | 128 | Automatic, 48 with MTP |
| Row or prefill setting | 8,192 rows | 2,048 batched tokens | 8,192 prefill tokens |
| Reuse prompt prefixes | No | Yes | Yes |
| Overlap | Two frames | Async scheduling | Overlap enabled |

Row counts and token budgets have different meanings across engines.
An automatic SGLang request limit appears as `null`. Clients can queue
when the engine admits fewer requests. All engines selected or used
BF16 and a stream interval of one. Flash Exec used its standard
benchmark capacities and no `FLASH_*` settings. Its client builds
cumulative text and token IDs with an incremental decoder for each
request. Both peers retain their own tokenizer, detokenizer and
default streaming output. A yield can contain more than one new ID.

## Verify scores and clocks

Each pass uses all 1,319 GSM8K test questions in dataset order.
The [client](../../tools/math_sweep.py) pins the dataset digest and
records a hash of every input ID list, including the no-thinking prompt.
Decoding is greedy. Output ends at an inclusive stop ID or 512 tokens.
The strict grader looks for a single integer-valued answer after the
final `####`. It allows a trailing period, commas and one pair of angle
brackets. Unparsed answers count as incorrect. Changes in arithmetic,
response length or formatting can all affect the score.

Run these commands after the corresponding inference command. The NPZ
file next to each JSON contains IDs, predictions, labels and timestamps.
The raw arrays stay outside Git.

```bash
python tools/math_sweep.py "$engine" "${args[@]}" --rescore --out "$suite/$name.$order.json"
python tools/compare_serving.py "$suite"/*.json
```

To check the committed data without a GPU, use Python 3.10 or newer.

```bash
d=results/defaults-20261216
python3 "$d/summary.py" | diff -u "$d/summary.csv" -
```

The checker requires both orders and all three passes. It verifies the
client settings, engine options, workload hashes, score counts, timing
identities and host CPU samples. `outcomes.tsv` stores one symbol per
question for each pass. A plus marks a correct reply, a minus a parsed
wrong answer and a dot an unparsed answer. `distinct_times` counts
distinct delivery timestamps within each request, summed over requests.
Passes sharing a loaded engine also share its caches.
