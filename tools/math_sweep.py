"""Qwen3 and Qwen3.5 on GSM8K, with matched token prompts and natural stops."""
import asyncio
from contextlib import ExitStack, contextmanager, nullcontext
from decimal import Decimal
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import re
from time import perf_counter_ns

import numpy as np

from host_cpu import host_cpu

DATA_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
INSTRUCTION = ("Solve this math word problem. Show your reasoning briefly. "
               "End with a line of the form #### <number>, with only your numeric answer after ####.")
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)")
INVALID = -(2**63)


@contextmanager
def gpu_activity(report, enabled):
    """Sample whole-device graphics/compute activity around each timed pass."""
    if not enabled:
        yield nullcontext
        return
    import pynvml as nv

    with ExitStack() as cleanup:
        nv.nvmlInit()
        cleanup.callback(nv.nvmlShutdown)
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is None and nv.nvmlDeviceGetCount() == 1:
            device = nv.nvmlDeviceGetHandleByIndex(0)
        elif visible and visible.startswith("GPU-") and "," not in visible:
            device = nv.nvmlDeviceGetHandleByUUID(visible)
        else:
            raise ValueError("--gpu-activity needs CUDA_VISIBLE_DEVICES set to one GPU UUID")
        if not nv.nvmlGpmQueryDeviceSupport(device).isSupportedDevice:
            raise RuntimeError("NVML GPU performance monitoring is unavailable on this device")
        query = nv.c_nvmlGpmMetricsGet_t()
        query.version = nv.NVML_GPM_METRICS_GET_VERSION
        query.numMetrics = 1
        query.metrics[0].metricId = nv.NVML_GPM_METRIC_GRAPHICS_UTIL
        query.sample1 = nv.nvmlGpmSampleAlloc()
        cleanup.callback(nv.nvmlGpmSampleFree, query.sample1)
        query.sample2 = nv.nvmlGpmSampleAlloc()
        cleanup.callback(nv.nvmlGpmSampleFree, query.sample2)
        report["gpu_active_pct"] = []

        @contextmanager
        def sample():
            nv.nvmlGpmSampleGet(device, query.sample1)
            yield
            nv.nvmlGpmSampleGet(device, query.sample2)
            metric = nv.nvmlGpmMetricsGet(query).metrics[0]
            if metric.nvmlReturn != nv.NVML_SUCCESS or not 0 <= metric.value <= 100:
                raise RuntimeError(f"invalid NVML activity reading ({metric.nvmlReturn}, {metric.value})")
            report["gpu_active_pct"].append(metric.value)

        yield sample


def number(text, strict):
    """Only integer-valued numbers can match a GSM8K test label."""
    text = text.replace(",", "").strip()
    if strict:
        if "####" not in text:
            return INVALID
        tail = text.rsplit("####", 1)[1].strip().removesuffix(".")
        # The instruction shows "#### <number>". Qwen3-0.6B often emits
        # those angle brackets literally. Accept exactly one matching pair.
        if tail.startswith("<") and tail.endswith(">"):
            tail = tail[1:-1].strip()
        match = NUMBER.fullmatch(tail)
        if not match:
            return INVALID
        raw = match.group()
    else:
        matches = NUMBER.findall(text)
        if not matches:
            return INVALID
        raw = matches[-1]
    x = Decimal(raw)
    return int(x) if x == x.to_integral_value() and INVALID < x < 2**63 else INVALID


def prepare(args):
    if sha256(args.data.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("expected the pinned official GSM8K test split")
    items = [json.loads(line) for line in args.data.read_text().splitlines()][:args.limit]
    prompts = []
    thinking = getattr(args, "thinking", False)
    if getattr(args, "qwen35", False):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        stops = [248046, 248044]
        if [tok.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")] != stops:
            raise ValueError("expected the Qwen3.5 tokenizer")
        for item in items:
            message = ("<|im_start|>user\n" + INSTRUCTION + "\n\n" + item["question"]
                       + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            prompts.append(tok.encode(message, add_special_tokens=False).ids)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        stops = json.loads((args.model / "generation_config.json").read_text())["eos_token_id"]
        for item in items:
            chat = [{"role": "user", "content": INSTRUCTION + "\n\n" + item["question"]}]
            message = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=thinking)
            if message.endswith("<think>\n\n</think>\n\n") == thinking:
                raise ValueError("unexpected Qwen3 chat template for the selected thinking mode")
            prompts.append(tok.encode(message, add_special_tokens=False))
    gold = np.array([number(row["answer"], True) for row in items], dtype=np.int64)
    if max(map(len, prompts)) + args.max_tokens > args.context or INVALID in gold:
        raise ValueError("unusable data or context length")
    return tok, prompts, stops, gold


def arrival_times(count, rate, seed):
    """Exponential gaps rescaled to the requested mean rate, in microseconds."""
    if count < 2 or rate < 1:
        raise ValueError("need at least two arrivals and a positive rate")
    rng = random.Random(seed)
    times = np.cumsum([0.] + [rng.expovariate(1) for _ in range(count - 1)])
    return np.rint(times * ((count - 1) * 1e6 / (rate * times[-1]))).astype(np.int64)


def trace_bytes(arrivals):
    return "".join(f"{t}\n" for t in arrivals).encode("ascii")


def read_trace(path, count):
    """Read one absolute offset per prompt. Equal offsets represent simultaneous arrivals."""
    lines = path.read_bytes().splitlines()
    if len(lines) != count or not count or any(not line.isdigit() for line in lines):
        raise ValueError("expected one unsigned microsecond offset per prompt")
    offsets = [int(line) for line in lines]
    if offsets[0] or any(a > b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("arrival offsets must start at zero and never decrease")
    # pack() stores absolute dispatch and completion clocks in signed int32.
    if offsets[-1] >= 2**31:
        raise ValueError("arrival trace exceeds the saved clock range")
    return np.asarray(offsets, dtype=np.int64)


def mean_rate(arrivals):
    span = int(arrivals[-1])
    return (len(arrivals) - 1) * 1_000_000 / span if span else None


def saved_arrivals(report, count, path):
    if "arrival_rate" not in report:
        return None
    if report.get("arrival_source") == "trace":
        arrivals = read_trace(path, count)
        if mean_rate(arrivals) != report["arrival_rate"]:
            raise ValueError("arrival rate changed")
    else:
        arrivals = arrival_times(count, report["arrival_rate"], report["seed"])
    if sha256(trace_bytes(arrivals)).hexdigest() != report["arrival_sha256"]:
        raise ValueError("arrival trace changed")
    return arrivals


async def measure(generate, prompts, clients, cap, stops, *, waves=False, arrivals=None):
    n = len(prompts)
    ids = np.full((n, cap), -1, dtype=np.int32)
    us = np.full((n, cap + 2), -1, dtype=np.int64)
    origin = perf_counter_ns()
    async def client(counter):
        for i in counter:
            used = 0
            us[i, 0] = (perf_counter_ns() - origin) // 1000
            async for part in generate(prompts[i], cap, stop_ids=stops):
                now = (perf_counter_ns() - origin) // 1000
                if not part or used + len(part) > cap:
                    raise RuntimeError("empty or oversized chunk")
                ids[i, used:used + len(part)] = part
                us[i, used+1:used+1 + len(part)] = now
                used += len(part)
            us[i, -1] = (perf_counter_ns() - origin) // 1000
            if used < 1 or (used < cap and ids[i, used-1] not in stops):
                raise RuntimeError(f"unexpected end of answer {i} at token {used}, last={ids[i, used-1]}")

    if arrivals is not None:
        # A finite request trace can outpace the client pool. Never move an
        # arrival to account for a late dispatch or a slow prior completion.
        available = asyncio.Semaphore(clients)

        async def one(index):
            try:
                await client((index,))
            finally:
                available.release()

        async with asyncio.TaskGroup() as group:
            for i, offset in enumerate(arrivals):
                due = origin + int(offset) * 1000
                while (wait := due - perf_counter_ns()) > 0:
                    await asyncio.sleep(wait / 1e9)
                await available.acquire()
                group.create_task(one(i))
    else:
        chunk = clients if waves else n
        for base in range(0, n, chunk):
            count = min(chunk, n - base)
            counter = iter(range(base, base + count))
            async with asyncio.TaskGroup() as group:
                for _ in range(min(count, clients)):
                    group.create_task(client(counter))
    return (perf_counter_ns() - origin) / 1e9, ids, us


def final_text(tok, row, thinking):
    text = tok.decode(row[row >= 0].tolist(), skip_special_tokens=True)
    if thinking:
        # Ignore any candidate numbers in a reasoning block. A truncated
        # block has no final answer even if it contains a matching number.
        if "<think>" in text and "</think>" not in text:
            return ""
        text = text.rsplit("</think>", 1)[-1]
    return text


def grade(tok, ids, thinking=False):
    predictions = []
    for row in ids:
        text = final_text(tok, row, thinking)
        predictions.append([number(text, strict) for strict in (True, False)])
    return np.asarray(predictions, dtype=np.int64)


def first_token_ms(first, refill_from):
    """Keep the initial fan-out in the main distribution, even for short runs."""
    def percentiles(times, prefix):
        levels = (50, 90, 95, 99)
        values = np.percentile(times, levels) / 1000
        return {f"{prefix}ttft_p{p}_ms": float(v) for p, v in zip(levels, values)}

    result = percentiles(first, "")
    if refill_from is not None:
        if type(refill_from) is not int or refill_from < 1:
            raise ValueError("invalid initial client count")
        if refill_from < len(first):
            result.update(percentiles(first[refill_from:], "refill_"))
    return result


def metrics(elapsed, ids, us, predictions, gold, stops, arrivals=None, *, refill_from=None):
    n, cap = ids.shape
    if us.shape != (n, cap + 2) or predictions.shape != (n, 2) or gold.shape != (n,):
        raise ValueError("bad response shape")
    lengths = (ids >= 0).sum(axis=1)
    actual = np.arange(cap)[None, :] < lengths[:, None]
    terminal = np.isin(ids, stops)
    last = np.arange(cap)[None, :] == lengths[:, None] - 1
    if (lengths.min() < 1 or not np.array_equal(ids >= 0, actual) or
            not np.array_equal(us[:, 1:-1] >= 0, actual) or (terminal & ~last).any() or
            not np.all(terminal.any(axis=1) | (lengths == cap))):
        raise ValueError("incorrect token count, mask or stop condition")
    first = us[:, 1] - us[:, 0]
    ends = us[np.arange(n), lengths]
    gaps = np.diff(us[:, 1:-1], axis=1)[actual[:, 1:]]
    if (us[:, 0].min() < 0 or first.min() < 0 or (gaps < 0).any() or
            (us[:, -1] < ends).any() or us[:, -1].max() > elapsed * 1e6 + 1):
        raise ValueError("unordered delivery")
    strict, loose = (predictions == gold[:, None]).sum(axis=0)
    start = us[:, 0]
    extra = {}
    if arrivals is not None:
        if refill_from is not None:
            raise ValueError("refill clocks apply only to continuous clients")
        if (arrivals.shape != (n,) or arrivals[0] != 0 or (np.diff(arrivals) < 0).any()
                or (start < arrivals).any()):
            raise ValueError("invalid arrival trace or early submission")
        extra["dispatch_p95_ms"] = float(np.percentile(start - arrivals, 95) / 1000)
        # Compute this on each request. Subtracting two percentiles can
        # mix the queue delay of one request with the response of another.
        extra["post_dispatch_ttft_p95_ms"] = float(np.percentile(first, 95) / 1000)
        start = arrivals
        first = us[:, 1] - start
    extra.update(first_token_ms(first, refill_from))
    return dict(seconds=elapsed, requests=n, strict_hits=int(strict), last_number_hits=int(loose),
                strict_answers=int((predictions[:, 0] != INVALID).sum()),
                stopped=int(terminal.sum()), output_tokens=int(lengths.sum()),
                output_tokens_s=float(lengths.sum()/elapsed), questions_s=n/elapsed,
                correct_s=float(strict / elapsed),
                itl_p95_ms=float(np.percentile(gaps, 95)/1000) if gaps.size else None,
                latency_p95_ms=float(np.percentile(us[:, -1]-start, 95)/1000),
                completion_sha256=sha256(ids.tobytes()).hexdigest(), **extra)


def check_saved(args, tok, prompts, stops, gold):
    """Replay the grader against archived output IDs without running inference."""
    with np.load(args.out.with_suffix(".npz"), allow_pickle=False) as raw:
        report = json.loads(args.out.read_text())
        if (not np.array_equal(raw["gold"], gold) or
                report["workload_sha256"] != sha256(json.dumps(prompts).encode()).hexdigest()):
            raise ValueError("labels or input prompts changed")
        arrivals = saved_arrivals(report, len(prompts), args.out.with_suffix(".us"))
        policies = report.get("policies", ["continuous"] * len(report["runs"]))
        new = dict(gold=gold)
        for i in range(len(report["runs"])):
            ids = raw[f"ids{i}"]
            pred = grade(tok, ids, report.get("thinking", False))
            original = report["runs"][i]
            clients = report.get("clients") if policies[i] == "continuous" and arrivals is None else None
            updated = metrics(original["seconds"], ids, unpack(raw[f"us{i}"]), pred, gold, stops,
                              arrivals, refill_from=clients)
            # Replay earlier formats unchanged. Regrading adds every clock
            # we can recover from the recorded request times.
            if not args.regrade and "ttft_p50_ms" not in report["runs"][0]:
                updated = {k: v for k, v in updated.items()
                           if not k.startswith(("ttft_", "refill_ttft_")) or k == "ttft_p95_ms"}
            if arrivals is not None and not args.regrade and "post_dispatch_ttft_p95_ms" not in original:
                del updated["post_dispatch_ttft_p95_ms"]
            if updated["completion_sha256"] != original["completion_sha256"]:
                raise ValueError("different generated tokens")
            if args.regrade:
                new[f"pred{i}"], new[f"ids{i}"], new[f"us{i}"] = pred, ids, raw[f"us{i}"]
                report["runs"][i] = updated
            elif not np.array_equal(pred, raw[f"pred{i}"]) or updated != original:
                raise ValueError("scoring mismatch")
        if args.regrade:
            if arrivals is not None:
                args.regrade.with_suffix(".us").write_bytes(trace_bytes(arrivals))
            np.savez_compressed(args.regrade.with_suffix(".npz"), **new)
            args.regrade.write_text(json.dumps(report, indent=2) + "\n")
            print("Regraded saved IDs", args.out, [r["strict_hits"] for r in report["runs"]])
            return
    print("Reproduced scores from the saved output tokens", args.out)


async def run(args):
    from stream_sweep import backend, flash_settings
    tok, prompts, stops, gold = prepare(args)
    if args.export_prompts:
        with args.out.open("w") as f:
            for prompt in prompts:
                print(*prompt, file=f)
        return
    if args.rescore or args.regrade:
        check_saved(args, tok, prompts, stops, gold)
        return
    report = dict(engine=args.engine, model=args.model.name, dtype="bfloat16", slots=args.slots,
                  thinking=args.thinking, sampling=args.sampling, seed=args.seed,
                  stream_interval=args.stream_interval,
                  clients=args.clients, context=args.context, rows=args.rows, temperature=args.sampling.get("temperature", 0),
                  prefix_cache=False, max_tokens=args.max_tokens, stop_ids=stops, depth=args.depth,
                  warmup=args.warmup, warmup_questions=min(args.slots, len(prompts)),
                  repeat=args.repeat, data_sha256=DATA_SHA256, instruction=INSTRUCTION,
                  workload_sha256=sha256(json.dumps(prompts).encode()).hexdigest(),
                  input_tokens=sum(map(len, prompts)), runs=[])
    if args.graph_options:
        report["graph_options"] = args.graph_options
    if args.disable_overlap:
        report["disable_overlap"] = True
    if args.qwen35:
        report.update(qwen35=True, draft_tokens=args.draft_tokens, draft_vocab=args.draft_vocab,
                      disable_overlap=args.disable_overlap)
        if args.engine == "flash" and args.draft_tokens:
            report["verification"] = args.verification or "mtp"
    if args.engine == "flash":
        report.update(version=sha256(args.lib.read_bytes()).hexdigest(), poll_us=args.poll_us,
                      prefill_delay_steps=args.prefill_delay_steps,
                      prefill_delay_min_decode=args.prefill_delay_min_decode, settings=flash_settings())
    else:
        report.update(version=version(args.engine))
    raw = dict(gold=gold)
    policies = ["continuous"] * args.repeat
    arrivals = None
    if args.arrival_trace is not None:
        arrivals = read_trace(args.arrival_trace, len(prompts))
        report.update(arrival_source="trace", arrival_rate=mean_rate(arrivals))
    elif args.arrival_rate is not None:
        arrivals = arrival_times(len(prompts), args.arrival_rate, args.seed)
        report.update(arrival_rate=args.arrival_rate)
    if arrivals is not None:
        policies = ["arrivals"] * args.repeat
        trace = trace_bytes(arrivals)
        sidecar = args.out.with_suffix(".us")
        if not args.arrival_trace or args.arrival_trace.resolve() != sidecar.resolve():
            sidecar.write_bytes(trace)
        report.update(policies=policies, warmup_questions=len(prompts),
                      arrival_sha256=sha256(trace).hexdigest())
    warm_cap = args.max_tokens
    if arrivals is None and (args.qwen35 or args.compare_refill):
        warm_cap = min(args.max_tokens, 64)
    report["warmup_cap"] = warm_cap
    if args.compare_refill:
        policies = [p for r in range(args.repeat)
                    for p in (("waves", "continuous") if r % 2 else ("continuous", "waves"))]
        report.update(policies=policies, warmup_per_policy=min(32, len(prompts)))
    record_engine = args.engine_defaults or args.host_cpu or args.vllm_suffix
    with backend(args, report=report if record_engine else None) as generate, \
            gpu_activity(report, args.gpu_activity) as sample:
        for _ in range(args.warmup):
            await measure(generate, prompts[:report["warmup_questions"]], args.clients,
                          warm_cap, stops, arrivals=arrivals)
        if args.compare_refill:
            for waves in (True, False):
                await measure(generate, prompts[:32], args.clients, args.max_tokens, stops, waves=waves)
        for rep, policy in enumerate(policies):
            with sample(), host_cpu(report, args.host_cpu):
                elapsed, ids, us = await measure(generate, prompts, args.clients, args.max_tokens, stops,
                                                 waves=policy == "waves", arrivals=arrivals)
            predictions = grade(tok, ids, args.thinking)
            stats = metrics(elapsed, ids, us, predictions, gold, stops, arrivals,
                            refill_from=args.clients if policy == "continuous" else None)
            report["runs"].append(stats)
            raw[f"ids{rep}"], raw[f"pred{rep}"] = ids, predictions
            # Store valid clocks as offsets from the preceding token, leaving
            # the start and completion timestamps absolute in each row.
            raw[f"us{rep}"] = pack(us)
            print(args.engine, policy, rep, {k: round(v, 3) if v is not None else None for k, v in stats.items()
                                    if k not in ("completion_sha256",)}, flush=True)
    np.savez_compressed(args.out.with_suffix(".npz"), **raw)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


def pack(us):
    encoded = us.copy()
    encoded[:, 1:-1] = np.where(us[:, 1:-1] < 0, -1, np.diff(us[:, :-1], axis=1))
    if encoded.max() > np.iinfo(np.int32).max or encoded.min() < -1:
        raise ValueError("clock out of range")
    return encoded.astype(np.int32)


def unpack(encoded):
    valid = encoded[:, :-1] >= 0
    us = encoded.astype(np.int64)
    us[:, :-1] = np.where(valid, np.cumsum(np.where(valid, us[:, :-1], 0), axis=1), -1)
    return us


if __name__ == "__main__":
    from stream_sweep import parse_options, parser
    ap = parser()
    ap.add_argument("--qwen35", action="store_true", help="use the Qwen3.5-0.8B text-only setup")
    ap.add_argument("--draft-tokens", type=int, default=0,
                    help="Qwen3.5 draft length, zero for AR, at most one for Flash Exec")
    ap.add_argument("--draft-vocab", type=int, choices=(248320, 32768), default=248320)
    ap.add_argument("--verification", choices=("mtp", "late", "ahead"),
                    help="Flash MTP policy from bench-verify, early readback and stop check by default")
    ap.add_argument("--disable-overlap", action="store_true", help="vLLM or SGLang overlap control")
    ap.add_argument("--gpu-activity", action="store_true", help="record NVML GPM activity per measured pass")
    ap.add_argument("--host-cpu", action="store_true",
                    help="count CPU time in the client and its worker processes on Linux")
    load = ap.add_mutually_exclusive_group()
    load.add_argument("--compare-refill", action="store_true", help="alternate continuous and wave policies")
    load.add_argument("--arrival-rate", type=int, help="offer requests/s on a fixed clock, queue beyond --clients")
    load.add_argument("--arrival-trace", type=Path, help="replay absolute arrival offsets in microseconds")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=1319)
    ap.add_argument("--clients", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--thinking", action="store_true", help="enable Qwen3 thinking and grade only the final response")
    ap.add_argument("--sample", action="store_true", help="use Qwen3's top-20 sampling settings")
    ap.add_argument("--seed", type=int, default=73)
    ap.add_argument("--stream-interval", type=int, default=1,
                    help="send the first token, then groups of this size, then any remainder")
    check = ap.add_mutually_exclusive_group()
    check.add_argument("--export-prompts", action="store_true", help="write bench-replay input to --out and exit")
    check.add_argument("--rescore", action="store_true", help="verify scores from saved output IDs")
    check.add_argument("--regrade", type=Path, help="write recalculated scores to a new JSON and NPZ pair")
    opts = parse_options(ap)
    if opts.draft_tokens < 0 or opts.draft_tokens >= opts.context:
        ap.error("draft length must be nonnegative and shorter than the context")
    if opts.qwen35 and (opts.thinking or opts.sample):
        ap.error("the Qwen3.5 comparison uses greedy answers with thinking disabled")
    if not opts.qwen35 and opts.draft_tokens:
        ap.error("drafting requires --qwen35")
    if opts.engine == "flash" and (opts.draft_tokens > 1 or opts.disable_overlap):
        ap.error("Flash Exec supports AR and one-token MTP. Use --depth 1 to disable lookahead.")
    if opts.verification and (opts.engine != "flash" or opts.draft_tokens != 1):
        ap.error("--verification requires Flash Exec with one draft token")
    if opts.draft_vocab != 248320 and not (opts.engine == "flash" and opts.draft_tokens == 1):
        ap.error("the draft vocabulary control requires one-token MTP on Flash Exec")
    if opts.engine == "flash" and not (opts.weights or opts.rescore or opts.regrade or opts.export_prompts):
        ap.error("provide --weights for Flash Exec inference")
    if opts.compare_refill and opts.sample:
        ap.error("the refill comparison uses greedy answers")
    if opts.arrival_rate is not None and (opts.arrival_rate < 1 or opts.limit < 2):
        ap.error("arrival replay requires a positive rate and at least two prompts")
    if opts.arrival_trace is not None:
        if opts.export_prompts or opts.rescore or opts.regrade:
            ap.error("--arrival-trace is only for inference. Regrading uses the saved .us file")
        if opts.arrival_trace.resolve() in (opts.out.resolve(), opts.out.with_suffix(".npz").resolve()):
            ap.error("provide an arrival file distinct from the JSON and NPZ outputs")
    if opts.sample and opts.engine not in ("flash", "vllm"):
        ap.error("the sampled benchmark uses flash or vllm")
    opts.sampling = (dict(temperature=.6 if opts.thinking else .7,
                          top_p=.95 if opts.thinking else .8, top_k=20, min_p=0.)
                     if opts.sample else {})
    if (not 1 <= opts.limit <= 1319 or not 1 <= opts.clients <= opts.slots
            or min(opts.repeat, opts.warmup, opts.max_tokens, opts.stream_interval) < 1):
        ap.error("invalid trial configuration")
    asyncio.run(run(opts))
