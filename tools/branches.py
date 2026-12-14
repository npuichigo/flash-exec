"""Compare fixed Qwen and DiT graphs with independent streams and a shared DAG."""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from tokenizers import Tokenizer

from bench import workload
from dit import DiT, check
from paired import configure, lanes


def configure_fork(path):
    lib = configure(path)
    ptr, i, s = ct.c_void_p, ct.c_int, ct.c_char_p
    lib.flash_fork_init.argtypes = [ptr, ptr, s, ptr, i, i, ptr, i, s, ct.c_size_t]
    lib.flash_fork_init.restype = ptr
    lib.flash_fork_run.argtypes = [ptr, i, ptr, ptr, ptr, s, ct.c_size_t]
    lib.flash_fork_run.restype = i
    lib.flash_fork_close.argtypes = [ptr]
    lib.flash_fork_close.restype = None
    return lib


@contextmanager
def prepared(args, lib, text_stream, observed, dit, reference):
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    prompts, answers = workload(tok, 8, args.input)
    ids = np.asarray(prompts, dtype=np.int32)
    tokens = np.zeros((args.output, 8), dtype=np.int32)
    times, observed_times = np.zeros((2, args.output), dtype=np.float64)
    stats = np.zeros(4, dtype=np.float64)
    graphs = dit.capture(True, keep_graph=True)
    torch.cuda.synchronize()
    borrowed = (ct.c_void_p * 3)(*(g.raw_cuda_graph() for g in graphs))
    error = ct.create_string_buffer(512)
    names = ("text", "image", "serial", "streams", "fork", "streams_after", "fork_after")
    routes = list(range(len(names)))
    if args.windows:
        names += ("window_1", "window_5", "window_1_d1")
        routes.extend((7, 8, 9))
    if args.callback:
        names += ("fork_callback", "fork_callback_reversed")
        routes.extend((10, 12))
    if args.signal:
        names += ("fork_signal",)
        routes.append(11)
    if args.sender:
        names += ("fork_sender", "fork_consumer")
        routes.extend((13, 14))
    if args.conditional:
        names += ("loop", "loop_inline")
        routes.extend((15, 16))
    static_count = len(names)
    live = None
    if args.live:
        names += ("live_text", "live_image", "live_serial", "live_manual", "live_join", "live_gate")
    selected = args.only.split(",") if args.only else names
    if len(set(selected)) != len(selected) or any(name not in names for name in selected):
        raise ValueError(f"invalid selection {selected}, available {names}")
    data = {name: [] for name in selected}
    stream = torch.cuda.current_stream()
    t0 = perf_counter()
    context = lib.flash_fork_init(text_stream, torch.cuda.current_stream().cuda_stream,
                                  bytes(args.weights), ids.ctypes.data, args.input,
                                  args.output, borrowed, args.steps, error, len(error))
    if not context:
        raise RuntimeError(error.value.decode())
    setup = perf_counter() - t0
    print("capture, weights, warmup and graph setup (s)", round(setup, 3), flush=True)
    try:
        if args.live:
            for g in graphs:
                g.instantiate()
            live = lib.flash_pair_init(bytes(args.weights), text_stream, error, len(error))
            if not live:
                raise RuntimeError(error.value.decode())
            handles = [live, torch.cuda.current_stream().cuda_stream,
                       *(g.raw_cuda_graph_exec() for g in graphs)]
            live_tokens = np.zeros((8, args.output), dtype=np.int32)
            live_times = np.zeros_like(live_tokens, dtype=np.float64)

        def replay(name, rep):
            mode = names.index(name)
            scope = torch.cuda.nvtx.range("pair/" + name) if args.profile and rep == 0 else nullcontext()
            if args.verbose and rep == -args.warmup:
                print("first replay", name, flush=True)
            if mode >= static_count:
                route = mode - static_count
                live_times.fill(0)
                with scope:
                    if lib.flash_pair_run(*handles, args.steps, route, 1, ids.ctypes.data, args.input,
                                          args.output, live_tokens.ctypes.data, live_times.ctypes.data,
                                          stats.ctypes.data, error, len(error)):
                        raise RuntimeError(name + " " + error.value.decode())
                if rep < 0:
                    return
                row = dict(total_ms=stats[0])
                if route != 1:
                    gaps = np.diff(live_times, axis=1)
                    if live_times.min() <= 0 or gaps.min() < 0 or live_times.max() > stats[0]:
                        raise RuntimeError("incomplete or unordered delivery")
                    first = [tok.decode(x[:12].tolist()).strip().lower() for x in live_tokens]
                    hits = sum(x.startswith(y.lower()) for x, y in zip(first, answers))
                    row.update(text_ms=live_times.max(), host_ttft_ms=live_times[:, 0].max(),
                               host_itl_p95_ms=np.quantile(gaps, .95), host_itl_max_ms=gaps.max(),
                               hits=hits, tokens_sha256=hashlib.sha256(live_tokens.tobytes()).hexdigest())
                if route != 0:
                    if dit.idx.item() != args.steps or not 0 < stats[1] <= stats[0]:
                        raise RuntimeError("incomplete live image")
                    row.update(image_ms=stats[1], **check(dit.image, reference))
                data[name].append(row)
                return
            with scope:
                if lib.flash_fork_run(context, routes[mode], tokens.ctypes.data, times.ctypes.data,
                                      stats.ctypes.data, error, len(error)):
                    raise RuntimeError(name + " " + error.value.decode())
            if rep < 0:
                return
            row = dict(total_ms=stats[0], submit_us=stats[1])
            if mode != 1:
                # A conditional graph records the first and final GPU
                # events only. Keep all per-token CPU delivery times.
                loop = name in ("loop", "loop_inline")
                gpu = times[[0, -1]] if loop else times
                gaps = np.diff(gpu)
                if gpu.min() <= 0 or gaps.min() <= 0 or gpu.max() > stats[0] + 0.5:
                    raise RuntimeError(f"invalid event timestamps {name} {times[:5]} {stats}")
                first = [tok.decode(x[:12].tolist()).strip().lower() for x in tokens.T]
                hits = sum(x.startswith(y.lower()) for x, y in zip(first, answers))
                row.update(text_ms=times[-1], ttft_ms=times[0], host_ttft_ms=stats[3],
                           hits=hits,
                           tokens_sha256=hashlib.sha256(tokens.T.tobytes()).hexdigest())
                if not loop:
                    row.update(itl_p50_ms=np.median(gaps), itl_p95_ms=np.quantile(gaps, .95),
                               itl_max_ms=gaps.max(), host_lag_max_ms=(observed_times - times).max())
                if observed_times.min() <= 0:
                    raise RuntimeError(f"missing host notification {name}")
                host_gaps = np.diff(observed_times)
                if (host_gaps.min() < 0 or observed_times[-1] > stats[0]
                        or observed_times[0] < gpu[0] - 0.5
                        or (not loop and (observed_times - times).min() < -0.5)):
                    raise RuntimeError(f"invalid host delivery timestamps {name}")
                row.update(host_itl_p95_ms=np.quantile(host_gaps, .95),
                           host_itl_max_ms=host_gaps.max())
            if mode != 0:
                if dit.idx.item() != args.steps or not 0 < stats[2] <= stats[0] + 0.5:
                    raise RuntimeError(f"incomplete or mistimed image {name} {stats}")
                if mode == 2 and stats[2] < times[-1]:
                    raise RuntimeError("serial dependency missing")
                row.update(image_ms=stats[2], **check(dit.image, reference))
            data[name].append(row)

        report = dict(input=args.input, output=args.output, batch=8, steps=args.steps, label=88,
                      seed=33, warmup=args.warmup, repeat=args.repeat, gpu=torch.cuda.get_device_name(),
                      image_sms=args.image_sms, observed_sm_ids=observed,
                      image_sdp=os.getenv("FLASH_SDP", "no_cudnn"),
                      full_prefill=os.getenv("FLASH_FULL_PREFILL") == "1",
                      compact=os.getenv("FLASH_LOOP_ONLY") == "1",
                      shared_full_green=args.conditional and not args.image_sms,
                      setup_seconds=setup, runs=data)
        yield report, stream, replay
    finally:
        if live:
            lib.flash_pair_close(live)
        lib.flash_fork_close(context)


def save(path, report):
    path.write_text(json.dumps(report, indent=2) + "\n")
    for name, rows in report["runs"].items():
        print(path.stem, name, {field: round(float(median(row[field] for row in rows)), 4)
                                for field in rows[0] if field != "tokens_sha256"})


def set_flags(args):
    compact = (args.conditional and args.only and
               all(n in ("loop", "loop_inline") or n.startswith("live_") for n in args.only.split(",")))
    for key, value in (("FLASH_WINDOWS", args.windows), ("FLASH_CALLBACK", args.callback),
                       ("FLASH_LOOPS", args.conditional), ("FLASH_LOOP_ONLY", compact),
                       ("FLASH_SIGNAL", args.signal or args.sender or args.conditional)):
        if value:
            os.environ[key] = "1"
        else:
            os.environ.pop(key, None)


def variants(args):
    if not args.compare_placement:
        yield "one", args
        return
    # Each of the four placements owns its streams and graph executables.
    # The torch weights, input noise, prompts and buffer contents are shared.
    for key, sms in (("plain", 0), ("0", 0), ("h48", 48), ("h56", 56)):
        v = copy(args)
        v.windows = v.live = v.signal = v.sender = True
        v.conditional = key != "plain"
        v.only = ("live_gate,live_join,streams_after,window_5,fork_consumer,"
                  + ("loop_inline" if v.conditional else "live_serial"))
        v.image_sms = sms
        v.out = args.out / f"{args.input}-{key}.json"
        yield key, v


def balanced_order(size, i):
    # For an even number of arms, each occupies each position once, and each
    # ordered pair is adjacent once per complete cycle (Williams design).
    return [(i + (j + 1)//2 if j % 2 else i - j//2) % size for j in range(size)]


@torch.inference_mode()
def run(args):
    lib = configure_fork(args.lib)
    if args.compare_placement:
        args.out.mkdir(exist_ok=True, parents=True)
        os.environ["FLASH_FULL_PREFILL"] = "1"
    dit = DiT(args.dit, args.steps, 88, 33)
    # Keep the numerical reference on the primary context across placements.
    reference = dit.reference()
    torch.cuda.synchronize()
    plans, order = {}, []
    with ExitStack() as stack:
        for key, v in variants(args):
            set_flags(v)
            text_stream, observed = stack.enter_context(lanes(lib, v.image_sms))
            report, stream, replay = stack.enter_context(
                prepared(v, lib, text_stream, observed, dit, reference))
            plans[key] = (v.out, report, stream, replay)
            order.extend((key, name) for name in report["runs"])
        if args.compare_placement:
            for key, (_, report, _, _) in plans.items():
                report.update(placement=key, order=order, design="williams")
        for rep in range(-args.warmup, args.repeat):
            profile = args.profile and rep == 0
            if profile:
                torch.cuda.profiler.start()
            try:
                if args.compare_placement:
                    schedule = [order[j] for j in balanced_order(len(order), rep)]
                else:
                    schedule = order
                for key, name in schedule:
                    _, _, stream, replay = plans[key]
                    with torch.cuda.stream(stream):
                        replay(name, rep)
                if not args.compare_placement:
                    order.append(order.pop(0))
            finally:
                if profile:
                    torch.cuda.profiler.stop()
        for path, report, _, _ in plans.values():
            save(path, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lib", type=Path, default=Path("build/stdexec/paired.so"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--input", type=int, default=64)
    parser.add_argument("--output", type=int, default=128)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--image-sms", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=14)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--profile", action="store_true",
                        help="mark the first timed rotation for Nsight Systems and label its GPU work")
    parser.add_argument("--windows", action="store_true", help="also test bounded joint graphs")
    parser.add_argument("--live", action="store_true", help="rotate in live request sender controls")
    parser.add_argument("--callback", action="store_true",
                        help="deliver tokens from CUDA host nodes on a second graph branch")
    parser.add_argument("--signal", action="store_true",
                        help="observe replay from a CPU thread through a mapped GPU progress counter")
    parser.add_argument("--sender", action="store_true",
                        help="compose graph launch and delivery on a stdexec scheduler")
    parser.add_argument("--conditional", action="store_true",
                        help="include device WHILE loops, with --only loop to skip unrolled capture")
    parser.add_argument("--only", help="comma-separated policy subset, in initial trial order")
    parser.add_argument("--compare-placement", action="store_true",
                        help="interleave 24 policies across ordinary streams and three green placements. "
                             "Use --repeat 24 for a complete cycle and set --out to a directory")
    opts = parser.parse_args()
    if (not 2 <= opts.output <= 512 or not 1 <= opts.input <= 1024 or opts.image_sms < 0
            or min(opts.warmup, opts.repeat) < 1 or not 1 <= opts.steps <= 1000):
        parser.error("invalid trial configuration")
    if opts.compare_placement and (opts.only or opts.profile):
        parser.error("compare-placement defines its own policies. Use --profile on a single placement")
    run(opts)
