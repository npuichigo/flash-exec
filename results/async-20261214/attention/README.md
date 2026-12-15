# Paged attention on H100

[Compare serial and parallel attention in one CUDA Graph.](graphs/README.md)

The same Qwen3 sender graph can use different BF16 attention kernels.
The engine still owns admission, page leases and token delivery.
FlashInfer prefill and FlashExec decode are the Hopper defaults.
The [FA3 wrapper](../../../src/cuda/attention/flash_attn.cu) reuses scheduler metadata across
layers. The [XQA wrapper](../../../src/cuda/attention/xqa.cu) addresses a 256-token page
as two 128-token spans without copying KV.

## Build the optional providers

These historical results used FlashInfer 0.7.4, which contains a
[known prefill error](../diagnostics/attention.md). For a new run, use a
CUDA 12.8 toolkit, an H100 and the data directory from the
[FlashInfer](https://github.com/flashinfer-ai/flashinfer) 0.7.7 wheel.
The FA3 tree and the wheel each use their own CUTLASS headers.
Both are build inputs. Inference runs in C++.

```sh
python -m pip install flashinfer-python==0.7.7
FI=$(python -c 'import importlib.util as u, pathlib as p; print(p.Path(u.find_spec("flashinfer").origin).parent / "data")')
git clone https://github.com/Dao-AILab/flash-attention.git .deps/flash-attention
git -C .deps/flash-attention checkout 0ec99dcc0c12e4f3124f9d7d19931b55a5c8f2b0
git -C .deps/flash-attention submodule update --init csrc/cutlass
cmake -S . -B build/providers -DCMAKE_BUILD_TYPE=Release \
  -DFLASH_EXEC_BACKEND=hopper -DFLASH_EXEC_FLASHINFER_ROOT="$FI" \
  -DFLASH_EXEC_FLASH_ATTENTION_ROOT="$PWD/.deps/flash-attention" \
  -DFLASH_EXEC_XQA_GROUP=2 -DFLASH_EXEC_TEST_WEIGHTS="$PWD/build/qwen.fxq"
cmake --build build/providers -j4
ctest --test-dir build/providers -R 'qwen-(fa3|xqa|stream)' --output-on-failure
```

Use 2 query heads per KV head for Qwen3-0.6B and 1.7B, 4 for 4B.
To omit a provider, drop its CMake argument in a fresh build directory.

| File suffix | Prefill | Decode | Runtime environment |
| --- | --- | --- | --- |
| fi | FlashInfer | FlashExec | defaults |
| fa3 | FA3 | FA3 | `FLASH_ATTENTION=fa3 FLASH_FA3_DECODE=1` |
| xqa | FlashInfer | XQA | `FLASH_XQA=1` |
| combo | FA3 | XQA | `FLASH_ATTENTION=fa3 FLASH_XQA=1` |

A positive decode threshold is the minimum padded batch for that provider.
Choose one decode provider. Below its threshold the built-in kernel runs.

## Checks

[tests/paged.py](../../../tests/paged.py) generates 99 requests from eight
repeated short-answer questions padded to 65–2,020 input tokens. Each run
emits 1,218 IDs, with 5–20 per response. We used 25 slots, 2,048 context,
4,096 prompt rows and three plans. The first two capture graphs with KV
budgets of 32,768 and 4,608 tokens. The third uses eager launches with the
smaller budget. The JSON files include graph and page counters.

| Model | Path | Expected answer prefix / 99 on each plan | Greedy matches / 1,218 in plan order | Largest gap |
| --- | --- | ---: | --- | ---: |
| 0.6B | fi | 87 | 1,215 / 1,216 / 1,216 | 0.125 |
| 0.6B | fa3 | 87 | 1,216 / 1,217 / 1,217 | 0.125 |
| 0.6B | xqa | 87 | 1,215 / 1,214 / 1,214 | 0.125 |
| 0.6B | combo | 87 | 1,217 / 1,216 / 1,216 | 0.125 |
| 1.7B | xqa | 99 | 1,216 / 1,216 / 1,216 | 0.125 |
| 4B | xqa | 89 | 1,217 / 1,215 / 1,215 | 0.25 |

At every generated prefix we compare the chosen ID's logit with the
highest logit from a Hugging Face BF16 forward pass on that exact prefix.
Ties count as matches. Answer hits check the start of the decoded reply.
The repeated questions exercise paging and slot reuse. They provide
little evidence about general model quality or relative speed.

```sh
FLASH_ATTENTION=fa3 FLASH_XQA=1 python tests/paged.py build/providers/flash-exec \
  --model "$MODEL" --weights build/qwen.fxq --out build/combo.json
```
