"""Closed-loop async token-ID serving. Time each yield at the same Python boundary."""
import argparse
import asyncio
import hashlib
import itertools
import json
from contextlib import aclosing, contextmanager
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from bench import flash_settings, workload
from flash_stream import DEFAULT_POLL_US, FlashStream, Qwen35


def graph_options(args):
    """Explicit backend overrides. Leave engine defaults alone unless requested."""
    if args.full_graphs and args.engine == "flash":
        raise ValueError("--full-graphs applies to vLLM and SGLang")
    if args.vllm_capture_sizes is not None and not (args.engine == "vllm" and args.full_graphs):
        raise ValueError("--vllm-capture-sizes requires vLLM and --full-graphs")
    slots = args.sglang_prefill_slots
    if slots is not None and not (args.engine == "sglang" and args.full_graphs and 1 <= slots <= args.slots):
        raise ValueError("--sglang-prefill-slots needs SGLang, --full-graphs and 1 to --slots")
    if args.sglang_mixed_chunk and args.engine != "sglang":
        raise ValueError("--sglang-mixed-chunk requires SGLang")
    if args.engine == "vllm" and args.full_graphs:
        config = dict(cudagraph_mode="FULL")
        if args.vllm_capture_sizes is not None:
            try:
                sizes = [int(s) for s in args.vllm_capture_sizes.split(",")]
            except ValueError:
                raise ValueError("provide comma-separated capture sizes") from None
            if sorted(set(sizes)) != sizes or sizes[0] < 1 or sizes[-1] > args.rows:
                raise ValueError("capture sizes must increase strictly from 1 or more up to --rows")
            config["prefill_cudagraph_capture_token_sizes"] = sizes
        return dict(compilation_config=config)
    flags = {}
    if args.sglang_mixed_chunk:
        flags["enable_mixed_chunk"] = True
    if args.engine == "sglang" and args.full_graphs:
        if slots is None:
            flags["cuda_graph_backend_prefill"] = "full"
        else:
            flags["cuda_graph_config"] = dict(prefill=dict(backend="full", full_prefill_max_req=slots))
    return flags


def mtp_options(engine, draft):
    if not draft:
        return {}
    if engine == "vllm":
        return dict(speculative_config=dict(method="mtp", num_speculative_tokens=draft))
    return dict(speculative_algorithm="EAGLE", speculative_num_steps=draft,
                speculative_eagle_topk=1, speculative_num_draft_tokens=draft + 1)


def model_options(args):
    """Model and overlap settings for a single device."""
    if not getattr(args, "qwen35", False):
        flags = {}
        if width := getattr(args, "vllm_suffix", None):
            flags["speculative_config"] = dict(
                method="suffix", num_speculative_tokens=width,
                suffix_decoding_max_tree_depth=10, suffix_decoding_corpus_tokens=0)
        if getattr(args, "disable_overlap", False):
            if args.engine == "vllm":
                flags["async_scheduling"] = False
            if args.engine == "sglang":
                flags["disable_overlap_schedule"] = True
        return flags
    draft = args.draft_tokens
    if args.engine == "flash":
        policy = getattr(args, "verification", None)
        return dict(qwen35=Qwen35(mtp=draft > 0, draft_vocab=args.draft_vocab,
                                  early_readback=policy != "late", check_before_launch=policy != "ahead"))
    if args.engine == "vllm":
        flags = dict(language_model_only=True, async_scheduling=not args.disable_overlap,
                     gpu_memory_utilization=0.5, seed=args.seed)
    else:
        flags = dict(enable_multimodal=False, max_total_tokens=max(16384, args.slots * args.context),
                     disable_overlap_schedule=args.disable_overlap, mem_fraction_static=0.5,
                     cuda_graph_max_bs_decode=args.slots, attention_backend="fa3",
                     random_seed=args.seed, log_level="warning")
    return flags | mtp_options(args.engine, draft)


def engine_options(args):
    """Keyword arguments beyond the model path. Keep defaults separate from fixed budgets."""
    if args.engine_defaults and args.engine != "flash":
        return mtp_options(args.engine, getattr(args, "draft_tokens", 0))
    extra = model_options(args) | deepcopy(args.graph_options)
    if args.engine == "flash":
        return extra
    common = dict(dtype="bfloat16", skip_tokenizer_init=True,
                  stream_interval=getattr(args, "stream_interval", 1))
    if args.engine == "vllm":
        return dict(**common, tensor_parallel_size=1, max_model_len=args.context,
                    max_num_seqs=args.slots, max_num_batched_tokens=args.rows,
                    enable_prefix_caching=False, disable_log_stats=True, **extra)
    return dict(**common, tp_size=1, context_length=args.context, max_running_requests=args.slots,
                chunked_prefill_size=args.rows, disable_radix_cache=True,
                incremental_streaming_output=True, **extra)


def resolved_settings(engine, name):
    """Read the engine's settings after startup, without serializing paths or secrets."""
    if name == "vllm":
        config = engine.vllm_config
        scheduler = config.scheduler_config
        return dict(dtype=str(config.model_config.dtype).removeprefix("torch."),
                    slots=scheduler.max_num_seqs, rows=scheduler.max_num_batched_tokens,
                    context=config.model_config.max_model_len, stream_interval=scheduler.stream_interval,
                    prefix_cache=config.cache_config.enable_prefix_caching)
    args = engine.server_args
    cfg = args.resolved_dict() if hasattr(args, "resolved_dict") else vars(args)
    model = engine.tokenizer_manager.model_config
    return dict(dtype=str(model.dtype).removeprefix("torch."), slots=cfg["max_running_requests"],
                rows=cfg["chunked_prefill_size"], context=model.context_len,
                stream_interval=cfg["stream_interval"], prefix_cache=not cfg["disable_radix_cache"],
                incremental_streaming_output=cfg["incremental_streaming_output"])


def new_tokens(ids, offset):
    """Default streams can contain the whole completion, including duplicate final frames."""
    if len(ids) < offset:
        raise RuntimeError("cumulative stream shrank")
    return ids[offset:]


async def text_frames(stream, tokenizer):
    """Match the default cumulative text and token IDs returned by the Python engines."""
    from tokenizers.decoders import DecodeStream
    decoder = DecodeStream(skip_special_tokens=True)
    tokens, text = [], ""
    async with aclosing(stream):
        async for part in stream:
            tokens.extend(part)
            for token in part:
                text += decoder.step(tokenizer, token) or ""
            yield tokens.copy(), text


def overlap_settings(engine, name):
    """Record the resolved scheduler setting, including any automatic defaults."""
    if name == "vllm":
        return dict(async_scheduling=engine.vllm_config.scheduler_config.async_scheduling)
    args = engine.server_args
    disabled = (args.resolved_dict()["disable_overlap_schedule"]
                if hasattr(args, "resolved_dict") else args.disable_overlap_schedule)
    return dict(disable_overlap_schedule=disabled)


@contextmanager
def backend(args, *, report=None):
    interval = getattr(args, "stream_interval", 1)
    sampling = getattr(args, "sampling", {})
    extra = engine_options(args)
    if report is not None and args.engine_defaults:
        report["engine_defaults"] = True
    if args.engine == "flash":
        engine = FlashStream(args.lib, args.weights, args.slots, args.context, args.rows, args.depth,
                             stream_interval=interval, seed=getattr(args, "seed", 0),
                             poll_us=args.poll_us, prefill_delay_steps=args.prefill_delay_steps,
                             prefill_delay_min_decode=args.prefill_delay_min_decode,
                             **extra, **sampling)
        try:
            if not args.engine_defaults:
                yield engine.generate
                return
            tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
            if report is not None:
                report["text_decoder"] = "tokenizers " + version("tokenizers")

            async def generate(prompt, outputs, *, stop_ids=()):
                stream = engine.generate(prompt, outputs, stop_ids=stop_ids)
                offset = 0
                async with aclosing(text_frames(stream, tok)) as frames:
                    async for ids, _ in frames:
                        yield new_tokens(ids, offset)
                        offset = len(ids)
            yield generate
        finally:
            engine.close()
        return
    if args.engine == "vllm":
        from vllm import SamplingParams
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.sampling_params import RequestOutputKind
        from vllm.v1.engine.async_llm import AsyncLLM
        opts = AsyncEngineArgs(model=str(args.model), **extra)
        engine = AsyncLLM.from_engine_args(opts)
        seq = itertools.count()

        async def generate(prompt, outputs, *, stop_ids=()):
            i = next(seq)
            options = dict(sampling, seed=args.seed + i) if sampling else dict(temperature=0)
            if not args.engine_defaults:
                options.update(detokenize=False, output_kind=RequestOutputKind.DELTA)
            params = SamplingParams(**options, ignore_eos=not stop_ids, max_tokens=outputs,
                                    stop_token_ids=list(stop_ids) or None)
            offset = 0
            async for response in engine.generate({"prompt_token_ids": prompt}, params, str(i)):
                if response.outputs:
                    ids = response.outputs[0].token_ids
                    if params.output_kind == RequestOutputKind.CUMULATIVE:
                        ids, offset = new_tokens(ids, offset), len(ids)
                    if ids:
                        yield ids
    else:
        if sampling:
            raise ValueError("this SGLang adapter supports greedy decoding")
        import sglang as sgl
        engine = sgl.Engine(model_path=str(args.model), **extra)

        async def generate(prompt, outputs, *, stop_ids=()):
            params = dict(temperature=0., ignore_eos=not stop_ids, max_new_tokens=outputs)
            if stop_ids:
                params.update(stop_token_ids=list(stop_ids), no_stop_trim=True)
            iterator = await engine.async_generate(input_ids=prompt, sampling_params=params, stream=True)
            offset = 0
            async for response in iterator:
                ids = response["output_ids"]
                if not incremental:
                    ids, offset = new_tokens(ids, offset), len(ids)
                if ids:
                    yield ids
    try:
        settings = resolved_settings(engine, args.engine) if args.engine_defaults else {}
        incremental = settings.get("incremental_streaming_output", True)
        if report is not None:
            if args.engine_defaults:
                report.pop("depth", None)
                report.update(settings, engine_options=extra)
            report["scheduler"] = overlap_settings(engine, args.engine)
            if getattr(args, "vllm_suffix", None):
                report["speculative_config"] = model_options(args)["speculative_config"]
        yield generate
    finally:
        engine.shutdown()


async def measure(generate, prompts, clients, outputs, spacing):
    """At most 'clients' concurrent requests. Each client immediately refills its slot."""
    n = len(prompts)
    stamps = np.zeros((n, outputs + 2), dtype=np.float64)
    results = [None] * n
    chunks = [0] * n
    origin = perf_counter()

    async def client(i):
        if spacing:
            await asyncio.sleep(max(0, i * spacing / 1000 - (perf_counter() - origin)))
        for j in range(i, n, clients):
            ids = []
            starts = stamps[j]
            starts[0] = perf_counter()
            async for part in generate(prompts[j], outputs):
                now = perf_counter()
                k = 1 + len(ids)
                ids.extend(part)
                if not len(part) or len(ids) > outputs:
                    raise RuntimeError("unexpected streaming chunk length")
                starts[k:k + len(part)] = now
                chunks[j] += 1
            starts[-1] = perf_counter()
            if len(ids) != outputs:
                raise RuntimeError(f"request {j} returned {len(ids)} of {outputs} tokens")
            results[j] = ids

    async with asyncio.TaskGroup() as group:
        for i in range(clients):
            group.create_task(client(i))
    elapsed = perf_counter() - origin
    return elapsed, (stamps - origin) * 1000, results, sum(chunks)


def summarize(elapsed, ms, results, chunks, tok, answers):
    if not np.isfinite(ms).all() or (np.diff(ms, axis=1) < 0).any():
        raise ValueError("invalid token timestamps")
    requests, outputs = len(results), len(results[0])
    latency = ms[:, -1] - ms[:, 0]
    first = ms[:, 1] - ms[:, 0]
    gaps = np.diff(ms[:, 1:-1], axis=1)
    tpot = gaps.mean(axis=1)
    hits = sum(tok.decode(row[:12]).strip().lower().startswith(a.lower())
               for row, a in zip(results, answers, strict=True))
    row = dict(seconds=elapsed, output_tokens_s=requests * outputs / elapsed, chunks=chunks,
               requests=requests, fact_hits=hits,
               tokens_sha256=hashlib.sha256(json.dumps(results).encode()).hexdigest())
    for name, x in (("ttft", first), ("itl", gaps), ("tpot", tpot), ("latency", latency)):
        for q in (50, 95, 99):
            row[f"{name}_p{q}_ms"] = float(np.percentile(x, q))
    return row


async def run(args):
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    info = dict(engine=args.engine, model=args.model.name, dtype="bfloat16", slots=args.slots,
                rows=args.rows, context=args.context, prefix_cache=False, temperature=0,
                rounds=args.rounds, repeat=args.repeat, warmup=args.warmup, spacing_ms=args.spacing_ms,
                results={})
    if args.graph_options:
        info["graph_options"] = args.graph_options
    if args.engine == "flash":
        info.update(version=hashlib.sha256(args.lib.read_bytes()).hexdigest(), depth=args.depth,
                    poll_us=args.poll_us, prefill_delay_steps=args.prefill_delay_steps,
                    prefill_delay_min_decode=args.prefill_delay_min_decode,
                    settings=flash_settings())
    else:
        info.update(version=version(args.engine))
    raw = {}
    with backend(args, report=info if args.engine_defaults or args.vllm_suffix else None) as generate:
        for shape in args.shapes.split(","):
            inputs, outputs = map(int, shape.split("x"))
            if inputs + outputs > args.context or outputs < 2:
                raise ValueError("invalid input or output length")
            for clients in map(int, args.clients.split(",")):
                if clients < 1 or clients > args.slots:
                    raise ValueError("invalid concurrency")
                prompts, answers = workload(tok, clients * args.rounds, inputs)
                label = f"{shape}@{clients}"
                runs = []
                for rep in range(-args.warmup, args.repeat):
                    trial = await measure(generate, prompts, clients, outputs, args.spacing_ms)
                    if rep >= 0:
                        runs.append(summarize(*trial, tok, answers))
                        raw[f"{label}-{rep}"] = trial[1]
                workload_id = hashlib.sha256(json.dumps([prompts, outputs]).encode()).hexdigest()
                info["results"][label] = dict(workload_sha256=workload_id, clients=clients,
                                               inputs=inputs, outputs=outputs, runs=runs)
                args.out.write_text(json.dumps(info, indent=2) + "\n")
                print(args.engine, label, {k: round(median(r[k] for r in runs), 3) for k in
                                           ("output_tokens_s", "ttft_p95_ms", "itl_p95_ms",
                                            "tpot_p50_ms", "fact_hits", "chunks")}, flush=True)
    np.savez_compressed(args.out.with_suffix(".npz"), **raw)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=("flash", "vllm", "sglang"))
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--lib", type=Path, default=Path("build/stream.so"))
    profile = ap.add_mutually_exclusive_group()
    profile.add_argument("--engine-defaults", action="store_true", default=True,
                         help="use engine defaults with optional MTP and streamed text (default)")
    profile.add_argument("--fixed-budgets", dest="engine_defaults", action="store_false",
                         help="reproduce earlier token-ID experiments with fixed engine limits")
    ap.add_argument("--slots", type=int, default=128)
    ap.add_argument("--rows", type=int, default=8192)
    ap.add_argument("--context", type=int, default=2048)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--depth", type=int, choices=(1, 2), default=2)
    ap.add_argument("--poll-us", type=int, help="Flash Exec wait after a device miss (fixed budgets only)")
    ap.add_argument("--prefill-delay-steps", type=int, default=0,
                    help="Flash Exec decode steps to allow while grouping fresh prompts")
    ap.add_argument("--prefill-delay-min-decode", type=int, default=0,
                    help="minimum Flash Exec decode batch size for the prefill delay")
    ap.add_argument("--full-graphs", action="store_true", help="vLLM FULL or SGLang full prefill graphs")
    ap.add_argument("--vllm-capture-sizes", help="increasing comma-separated prefill sizes for --full-graphs")
    ap.add_argument("--vllm-suffix", type=int, metavar="TOKENS",
                    help="vLLM Qwen3 suffix drafts, 10-token matching within each request only")
    ap.add_argument("--sglang-prefill-slots", type=int, help="request capacity per full prefill graph")
    ap.add_argument("--sglang-mixed-chunk", action="store_true", help="enable SGLang mixed chunked prefill")
    ap.add_argument("--out", type=Path, required=True)
    return ap


def parse_options(ap):
    args = ap.parse_args()
    if args.engine_defaults:
        for name in ("slots", "rows", "context", "depth", "poll_us", "prefill_delay_steps",
                     "prefill_delay_min_decode", "full_graphs", "vllm_capture_sizes", "vllm_suffix",
                     "sglang_prefill_slots", "sglang_mixed_chunk", "stream_interval", "disable_overlap",
                     "verification", "draft_vocab"):
            if getattr(args, name, None) != ap.get_default(name):
                ap.error(f"--{name.replace('_', '-')} requires --fixed-budgets")
        if args.engine == "flash" and flash_settings():
            ap.error("--engine-defaults requires an environment without Flash Exec overrides")
    # Preserve the active-poll control in fixed-budget studies. The other
    # engines own their wakeup policies and never receive this argument.
    if args.poll_us is None:
        args.poll_us = DEFAULT_POLL_US if args.engine_defaults and args.engine == "flash" else 0
    if args.vllm_suffix is not None:
        if args.engine != "vllm" or getattr(args, "qwen35", False):
            ap.error("--vllm-suffix requires the vLLM Qwen3 benchmark")
        if not 1 <= args.vllm_suffix < args.context:
            ap.error("--vllm-suffix needs a positive draft length shorter than the context")
    if not 0 <= args.poll_us < 2**31 or (args.poll_us and args.engine != "flash"):
        ap.error("--poll-us needs Flash Exec and a nonnegative 32-bit interval")
    for option in ("prefill_delay_steps", "prefill_delay_min_decode"):
        value = getattr(args, option)
        if not 0 <= value < 2**31 or (value and args.engine != "flash"):
            ap.error(f"--{option.replace('_', '-')} needs Flash Exec and a nonnegative 32-bit count")
    try:
        args.graph_options = graph_options(args)
    except ValueError as error:
        ap.error(str(error))
    return args


if __name__ == "__main__":
    ap = parser()
    ap.add_argument("--clients", default="1,8,32,64,128")
    ap.add_argument("--shapes", default="64x128,1024x128")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--spacing-ms", type=float, default=0, help="spacing of initial arrivals")
    args = parse_options(ap)
    if (args.engine == "flash" and not args.weights) or min(args.rounds, args.repeat, args.warmup) < 1:
        ap.error("provide Flash weights and positive trial counts")
    asyncio.run(run(args))
