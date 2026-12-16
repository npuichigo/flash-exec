"""Measure warm, greedy token-ID batches with fixed or mixed request lengths."""
import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess
import time
from contextlib import contextmanager
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from flash_stream import DEFAULT_POLL_US


def flash_settings():
    names = ("ATTENTION", "BACKEND", "BUCKETS", "COPY_STREAM", "FA3_DECODE", "FAST",
             "FULL_PREFILL", "GQA", "GRAPHS", "KV_TOKENS", "LOOKAHEAD_LAYERS", "MMA", "OPS",
             "PACK", "PHASE_FIXED", "PHASE_SMS", "PREPARE_MIXED", "PRIORITY", "SEPARATE",
             "SIGNAL", "SUFFIX", "TRACE", "TUNE_GEMM", "XQA")
    return {k: os.environ[k] for k in ("FLASH_" + s for s in names) if k in os.environ}


FACTS = [("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"),
         ("Germany", "Berlin"), ("Canada", "Ottawa"), ("Spain", "Madrid"),
         ("China", "Beijing"), ("Australia", "Canberra")]


def workload(tokenizer, batch, length):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prompts, answers = [], []
    filler = encode(" Facts about world geography." * length)
    for i in range(batch):
        name, answer = FACTS[i % len(FACTS)]
        prefix = encode(f"Question {i}.")
        suffix = encode(f"\nThe capital of {name} is")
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
            def generate(prompts, lengths):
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
    elif args.engine in ("nano", "mini"):
        from mini_backends import mini_backend
        with mini_backend(args) as generate:
            yield generate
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

        def generate(prompts, lengths):
            params = sampling(tuple(lengths))
            rows = engine.generate([{"prompt_token_ids": p} for p in prompts],
                                   params, use_tqdm=False)
            return [list(row.outputs[0].token_ids) for row in rows]
        yield generate
    else:
        import sglang as sgl
        engine = sgl.Engine(model_path=str(args.model), dtype="bfloat16", tp_size=1,
                            context_length=args.context, max_running_requests=args.batch,
                            disable_radix_cache=True, skip_tokenizer_init=True)
        def generate(prompts, lengths):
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


def mixed_workload():
    # Match the random draw order of Nano-vLLM and Mini-SGLang's offline scripts.
    rng = random.Random(0)
    prompts = [[rng.randint(0, 10000) for _ in range(rng.randint(100, 1024))]
               for _ in range(256)]
    return prompts, [rng.randint(100, 1024) for _ in prompts]


def cases(args, tokenizer):
    if args.mixed:
        prompts, lengths = mixed_workload()
        if any(len(p) + n > args.context for p, n in zip(prompts, lengths, strict=True)):
            raise ValueError("context too short")
        yield "mixed", prompts, lengths, []
    else:
        seen = set()
        for shape in args.shapes.split(","):
            n, m = map(int, shape.split("x"))
            if min(n, m) < 1:
                raise ValueError("lengths must be positive")
            if n + m > args.context:
                raise ValueError("context too short")
            if (n, m) in seen:
                raise ValueError("duplicate shape")
            seen.add((n, m))
            prompts, answers = workload(tokenizer, args.batch, n)
            yield f"{n}x{m}", prompts, [m] * len(prompts), answers


def measure(args, tokenizer, generate, prompts, lengths, answers, saved=None):
    times, hashes, hits = [], set(), []
    first = None
    for i in range(args.warmup + args.repeat):
        start = time.perf_counter()
        ids = generate(prompts, lengths)
        elapsed = time.perf_counter() - start
        if list(map(len, ids)) != lengths:
            raise ValueError("incomplete or reordered output lengths")
        if i < args.warmup:
            continue
        if saved is not None:
            saved.append(ids)
        times.append(elapsed)
        hashes.add(hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        if answers:
            if first is None:
                first = [tokenizer.decode(row[:12]) for row in ids]
            hits.append(sum(tokenizer.decode(row[:12]).strip().lower().startswith(answer.lower())
                            for row, answer in zip(ids, answers)))
    return dict(input_tokens=sum(map(len, prompts)), output_tokens=sum(lengths),
                workload_sha256=hashlib.sha256(json.dumps([prompts, lengths]).encode()).hexdigest(),
                completion_sha256=sorted(hashes), fact_hits=hits or None, first_words=first,
                median_batch_ms=1000 * statistics.median(times), output_tokens_s=sum(lengths) / statistics.median(times),
                seconds=times)


def main():
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine", choices=("flash", "sglang", "vllm", "nano", "mini"))
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--binary", type=Path, default=Path("build/flash-exec"))
    ap.add_argument("--batch", type=int)
    size = ap.add_mutually_exclusive_group()
    size.add_argument("--input", type=int, help="single shape prompt length (default 64)")
    size.add_argument("--shapes", help="comma-separated lengths, e.g. 64x128,1024x512")
    size.add_argument("--mixed", action="store_true", help="256 variable-length requests with seed 0")
    ap.add_argument("--output", type=int, help="single shape output length (default 128)")
    ap.add_argument("--context", type=int, default=2048)
    ap.add_argument("--rows", type=int, help="Flash Exec input token budget per step")
    ap.add_argument("--warmup", type=int)
    ap.add_argument("--repeat", type=int)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    single = not args.mixed and args.shapes is None
    if single:
        args.input = args.input if args.input is not None else 64
        args.output = args.output if args.output is not None else 128
        args.shapes = f"{args.input}x{args.output}"
    elif args.output is not None:
        ap.error("--output applies to a single shape")
    if args.batch is None:
        args.batch = 256 if args.mixed else 1 if single else 8
    if args.rows is None:
        args.rows = 4096 if args.mixed else 512
    if args.warmup is None:
        args.warmup = 1 if args.mixed else 3
    if args.repeat is None:
        args.repeat = 3 if args.mixed else 10
    if args.mixed and args.batch != 256:
        ap.error("--mixed uses exactly 256 requests")
    if min(args.batch, args.context, args.warmup, args.repeat) < 1:
        ap.error("batch size, context, warmup and repeat must be positive")
    if args.engine == "flash":
        if not args.weights or not args.batch <= args.rows <= 16384:
            ap.error("Flash Exec needs --weights and batch <= rows <= 16384")
        if args.batch > 1024 or args.context > 40960:
            ap.error("Flash Exec supports up to 1024 slots and 40960 context tokens")
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    try:
        plan = list(cases(args, tokenizer))
    except ValueError as error:
        ap.error(f"invalid input or output length ({error})")
    info = dict(engine=args.engine, model=args.model.name, dtype="bfloat16", tp=1, temperature=0,
                prefix_cache=False, batch=args.batch, context=args.context, warmup=args.warmup,
                repeat=args.repeat)
    if args.engine == "flash":
        info.update(binary=args.binary.name, version=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                    rows=args.rows, settings=flash_settings(), backend=os.getenv("FLASH_BACKEND", "custom"),
                    operator_path=os.getenv("FLASH_OPS", "sender"), frame_depth=int(os.getenv("FLASH_DEPTH", 2)),
                    poll_us=int(os.getenv("FLASH_POLL_US", DEFAULT_POLL_US)),
                    prefill_delay_steps=int(os.getenv("FLASH_PREFILL_DELAY_STEPS", "0")),
                    prefill_delay_min_decode=int(os.getenv("FLASH_PREFILL_DELAY_MIN_DECODE", "0")),
                    fast_kernels_requested=os.getenv("FLASH_FAST", "1") != "0",
                    cuda_graphs_requested=os.getenv("FLASH_GRAPHS", "1") != "0")
    else:
        package = {"nano": "nano-vllm", "mini": "minisgl"}.get(args.engine, args.engine)
        info["version"] = version(package)
        if args.engine == "nano":
            info["adapted"] = "token IDs, reset prefix index, greedy argmax"
        if args.engine == "mini":
            info["adapted"] = "token IDs, naive cache, keep terminal EOS"
    with backend(args) as generate:
        for label, prompts, lengths, answers in plan:
            runs = [] if single else None
            row = measure(args, tokenizer, generate, prompts, lengths, answers, runs)
            if single:
                info.update(input=args.input, output=args.output, fact_hits=row["fact_hits"][0],
                            prompt_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
                            median_batch_ms=row["median_batch_ms"], output_tokens_s=row["output_tokens_s"],
                            batch_seconds=row["seconds"])
                print(json.dumps(info, indent=2))
                info.update(prompts=prompts, completions=runs, answers=answers,
                            texts=[tokenizer.decode(x) for x in runs[0]])
            else:
                info.setdefault("results", {})[label] = row
                print(args.engine, label, round(row["median_batch_ms"], 2),
                      round(row["output_tokens_s"], 1), flush=True)
            args.out.write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
