# Offline token generation

Use [bench.py](../tools/bench.py) to measure warm batch time for Qwen3.
Each process keeps one engine resident on one GPU. The timer starts
before submitting a list of token IDs and stops when all answers are back
as host token IDs. It includes each engine's Python or subprocess bridge,
including the Flash Exec CLI's text protocol. It excludes model loading,
warmup, prompt construction, text decoding and checking answers. This
measures batch completion. See [serving.md](serving.md) for time to first
token, natural stops and answer quality.

## Reproduce the three cases

Use Python 3.10 or newer with `tokenizers` and a local Qwen3 snapshot in
`MODEL`. For Flash Exec, [build the Hopper backend](../cmake/README.md)
in `build/gpu` and set `WEIGHTS` to the export of that snapshot. For
each other engine, run the same Bash commands with `ENGINE` set to
`vllm`, `sglang`, `nano` or `mini` in its own environment. The binary
and weights options are only used by Flash Exec. Use a new output
directory for each model.

```bash
ENGINE=flash
OUT=build/offline/0.6B
mkdir -p "$OUT"
export FLASH_BACKEND=custom FLASH_OPS=sender FLASH_FAST=1 FLASH_GRAPHS=1
export FLASH_ATTENTION=flashinfer FLASH_KV_TOKENS=327680 FLASH_MMA=0
common=(--model "$MODEL" --weights "$WEIGHTS" --binary build/gpu/flash-exec --context 2048)
python tools/bench.py "$ENGINE" "${common[@]}" --input 64 --output 24 --batch 1 \
  --warmup 2 --repeat 2 --out "$OUT/$ENGINE-single.json"
python tools/bench.py "$ENGINE" "${common[@]}" --batch 8 --rows 16384 \
  --shapes 64x1,512x1,1024x1,64x32,64x128,1024x128,64x512,1024x512 \
  --warmup 5 --repeat 10 --out "$OUT/$ENGINE-fixed.json"
python tools/bench.py "$ENGINE" "${common[@]}" --mixed --rows 16384 \
  --warmup 2 --repeat 3 --out "$OUT/$ENGINE-mixed.json"
python tests/test_sweep.py
```

The single case retains every generated ID for inspection. The fixed
sweep uses padded capital questions. The first number in each shape is
the input length and the second is the exact output length. The report
counts replies starting with the requested city in the first 12 tokens.
A single-token budget may cut through a name. This is a smoke test.

The mixed case uses the seed-0 draw order of the two small engines'
benchmark scripts, 256 requests with lengths between 100 and 1,024.
The batch contains 142,827 input and 133,966 output tokens. Its random
IDs test capacity and throughput only. Both sweeps keep the per-pass
seconds and hashes of the workload and completions. The rate divides the
number of generated tokens by the median time of a batch. All five paths
use BF16, greedy decoding, fixed lengths even after EOS, and no prefix
reuse across repetitions. The Flash Exec row budget counts prompt and
decode rows in a step. The other engines retain their own batching
policies.

On Hopper, the built-in paged decoder uses FP32 attention weights by
default. Set `FLASH_MMA=2` to use Tensor Cores with two or four queries
per KV head. This rounds the unnormalized softmax weights to BF16 and
keeps the sums and accumulators in FP32. Generated tokens can change.
The shared-memory variant (`FLASH_MMA=1`) applies to grouped reductions
of four queries in mixed or multi-page batches. The
[single-page path](../docs/design.md) combines the cache update and
attention when a single block can own all readers of a KV head.
External XQA and FlashAttention decode paths use their own kernels.

## Baseline adapters

Use the public offline APIs in vLLM 0.34.0 and SGLang 1.0.0. The two
smaller engines need [local adapters](../tools/mini_backends.py) to run
the same token-ID workload. These measurements apply to the adapted
versions. Neither adapter changes files in the installed package.

* [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8)
  rejects temperature zero. The adapter selects greedy argmax and clears
  the prefix index before each batch. The first pages in a batch are
  distinct. We used PyTorch 2.8.0+cu128, FlashAttention 2.8.3.post2 and
  Transformers 4.57.3.
* [Mini-SGLang](https://github.com/sgl-project/mini-sglang/tree/9a91cfafe754aa85daee49998176275667eb58f2)
  uses its naive cache and a sentinel EOS ID so the output adapter keeps
  the final token even when it is EOS. We used PyTorch 2.9.1+cu128,
  sgl-kernel 0.3.21, FlashInfer 0.5.3, CUTLASS DSL 4.4.1, quack-kernels
  0.2.10 and Transformers 4.57.3.

Both adapters bypass unconditional detokenization during the timed call.
A separate tokenizer checks the answers after each pass. Run each engine
in a fresh process.
