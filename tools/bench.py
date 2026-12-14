"""Compare warm, fixed-length, greedy token-ID batches on a single device."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import time
from contextlib import contextmanager
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

FACTS = [("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"),
         ("Germany", "Berlin"), ("Canada", "Ottawa"), ("Spain", "Madrid"),
         ("China", "Beijing"), ("Australia", "Canberra")]


def workload(tokenizer, batch, length):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prompts, answers = [], []
    for i in range(batch):
        name, answer = FACTS[i % len(FACTS)]
        prefix = encode(f"Question {i}.")
        suffix = encode(f"\nThe capital of {name} is")
        filler = encode(" Facts about world geography." * length)
        gap = length - len(prefix) - len(suffix)
        if gap < 0 or gap > len(filler):
            raise ValueError("prompt length too short or tokenizer incompatible")
        prompts.append(prefix + filler[:gap] + suffix)
        answers.append(answer)
    return prompts, answers


@contextmanager
def backend(args):
    if args.engine == "flash":
        if not args.weights:
            raise ValueError("--weights must be the export of --model")
        with subprocess.Popen([args.binary, args.weights, str(args.batch),
                               str(args.context), str(args.rows)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
            def generate(prompts, lengths=None):
                lengths = lengths if lengths is not None else [args.output] * len(prompts)
                data = "".join(f"{n} " + " ".join(map(str, ids)) + "\n"
                               for n, ids in zip(lengths, prompts, strict=True))
                p.stdin.write(data + "\n")
                p.stdin.flush()
                outputs = []
                for _ in prompts:
                    line = p.stdout.readline()
                    if not line:
                        raise RuntimeError(f"flash-exec exited early (status {p.wait()})")
                    outputs.append(json.loads(line)["ids"])
                return outputs
            yield generate
            p.stdin.close()
            if p.wait() != 0:
                raise RuntimeError("flash-exec failed")
    elif args.engine == "vllm":
        from vllm import LLM, SamplingParams
        engine = LLM(model=str(args.model), dtype="bfloat16", tensor_parallel_size=1,
                     max_model_len=args.context, max_num_seqs=args.batch,
                     enable_prefix_caching=False, skip_tokenizer_init=True)
        @lru_cache(maxsize=32)
        def sampling(lengths):
            def params(n):
                return SamplingParams(temperature=0, max_tokens=n, ignore_eos=True, detokenize=False)
            if len(set(lengths)) == 1:
                return params(lengths[0])
            return [params(n) for n in lengths]

        def generate(prompts, lengths=None):
            params = sampling(tuple(lengths) if lengths is not None else (args.output,))
            rows = engine.generate([{"prompt_token_ids": p} for p in prompts],
                                   params, use_tqdm=False)
            return [list(row.outputs[0].token_ids) for row in rows]
        yield generate
    else:
        import sglang as sgl
        engine = sgl.Engine(model_path=str(args.model), dtype="bfloat16", tp_size=1,
                            context_length=args.context, max_running_requests=args.batch,
                            disable_radix_cache=True, skip_tokenizer_init=True)
        def generate(prompts, lengths=None):
            lengths = lengths if lengths is not None else [args.output]
            def params_for(n):
                return dict(temperature=0, max_new_tokens=n, ignore_eos=True)
            params = (params_for(lengths[0]) if len(set(lengths)) == 1
                      else [params_for(n) for n in lengths])
            rows = engine.generate(input_ids=prompts, sampling_params=params)
            if isinstance(rows, dict):
                rows = [rows]
            return [row["output_ids"] for row in rows]
        try:
            yield generate
        finally:
            engine.shutdown()


def main():
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=("flash", "sglang", "vllm"))
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--binary", type=Path, default=Path("build/stdexec/flash-cuda"))
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--input", type=int, default=64)
    ap.add_argument("--output", type=int, default=128)
    ap.add_argument("--context", type=int, default=2048)
    ap.add_argument("--rows", type=int, default=512, help="flash-exec input token budget")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if min(args.batch, args.input, args.output, args.warmup, args.repeat) < 1:
        ap.error("lengths, batch size, warmup and repeat must be positive")
    if args.input + args.output > args.context:
        ap.error("context too small")
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    prompts, answers = workload(tokenizer, args.batch, args.input)
    durations = []
    runs = []
    with backend(args) as generate:
        for i in range(args.warmup + args.repeat):
            start = time.perf_counter()
            ids = generate(prompts)
            elapsed = time.perf_counter() - start
            if len(ids) != args.batch or any(len(x) != args.output for x in ids):
                raise ValueError("incomplete generation")
            if i >= args.warmup:
                durations.append(elapsed)
                runs.append(ids)
    texts = [tokenizer.decode(x) for x in runs[0]]
    hits = [text.strip().lower().startswith(answer.lower())
            for text, answer in zip(texts, answers)]
    median = statistics.median(durations)
    info = {
        "engine": args.engine,
        "version": (version(args.engine) if args.engine != "flash" else
                    hashlib.sha256(args.binary.read_bytes()).hexdigest()),
        "visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "binary": str(args.binary.resolve()) if args.engine == "flash" else None,
        "rows": args.rows if args.engine == "flash" else None,
        "operator_path": os.getenv("FLASH_OPS", "sender") if args.engine == "flash" else None,
        "backend": os.getenv("FLASH_BACKEND", "custom") if args.engine == "flash" else None,
        "fast_kernels_requested": os.getenv("FLASH_FAST", "1") != "0" if args.engine == "flash" else None,
        "frame_depth": int(os.getenv("FLASH_DEPTH", "2")) if args.engine == "flash" else None,
        "cuda_graphs_requested": os.getenv("FLASH_GRAPHS", "1") != "0" if args.engine == "flash" else None,
        "model": str(args.model.resolve()), "dtype": "bfloat16", "tp": 1,
        "context": args.context, "batch": args.batch, "input": args.input,
        "output": args.output, "warmup": args.warmup, "repeat": args.repeat,
        "prompt_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        "median_batch_ms": median * 1000,
        "output_tokens_s": args.batch * args.output / median,
        "fact_hits": sum(hits), "batch_seconds": durations,
    }
    print(json.dumps(info, indent=2))
    args.out.write_text(json.dumps({**info, "prompts": prompts, "completions": runs,
                                    "answers": answers, "texts": texts}, indent=2))


if __name__ == "__main__":
    main()
