"""Compare an explicit join with stdexec::when_all for Qwen and DiT on one GPU."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from contextlib import contextmanager, nullcontext
from pathlib import Path
from statistics import median

import numpy as np
import torch
from tokenizers import Tokenizer

from bench import workload
from dit import DiT, check


class Chunk(ct.Structure):
    _fields_ = [("required", ct.c_int), ("observed", ct.c_int), ("waiting", ct.c_double),
                ("submitted", ct.c_double), ("completed", ct.c_double)]


class Profile(ct.Structure):
    _fields_ = [("capacity", ct.c_size_t), ("chunks", ct.POINTER(Chunk)),
                ("sender_bytes", ct.c_size_t), ("operation_bytes", ct.c_size_t),
                ("saved", ct.c_double * 8), ("text_done", ct.c_double)]


def configure(path):
    lib = ct.CDLL(str(path.resolve()))
    ptr, integer = ct.c_void_p, ct.c_int
    lib.flash_lanes.argtypes = [integer, ptr, ptr, ct.c_char_p, ct.c_size_t]
    lib.flash_lanes.restype = ptr
    lib.flash_lanes_close.argtypes = [ptr]
    lib.flash_lanes_close.restype = None
    lib.flash_pair_init.argtypes = [ct.c_char_p, ptr, ct.c_char_p, ct.c_size_t]
    lib.flash_pair_init.restype = ptr
    lib.flash_pair_close.argtypes = [ptr]
    lib.flash_pair_close.restype = None
    lib.flash_pair_run.argtypes = ([ptr]*5 + [integer]*3 + [ptr, integer, integer]
                                   + [ptr]*3 + [ct.c_char_p, ct.c_size_t])
    lib.flash_pair_run.restype = integer
    return lib


@contextmanager
def lanes(lib, image_sms):
    if image_sms is None:
        yield None, None
        return
    if os.getenv("FLASH_PRIORITY", "default") != "default":
        raise ValueError("explicit lanes require the default stream priority")
    streams = (ct.c_void_p * 2)()
    observed = np.zeros((2, 1024), dtype=np.int32)
    error = ct.create_string_buffer(512)
    torch.cuda.synchronize()
    ctx = lib.flash_lanes(image_sms, streams, observed.ctypes.data, error, len(error))
    if not ctx:
        raise RuntimeError(error.value.decode())
    try:
        sm_ids = [np.flatnonzero(row).tolist() for row in observed]
        print("SMs observed on replay", list(map(len, sm_ids)), flush=True)
        # Some cuDNN SDPA paths push green contexts via the legacy driver
        # API during warmup. Keep those paths out of explicit-lane runs.
        sdp = os.getenv("FLASH_SDP", "no_cudnn")
        if sdp not in ("auto", "no_cudnn"):
            raise ValueError("FLASH_SDP must be auto or no_cudnn")
        attention = torch.nn.attention
        # DiT can use flash SDPA. The wider VAE attention needs a fallback.
        b = attention.SDPBackend
        backend = (attention.sdpa_kernel([b.FLASH_ATTENTION, b.EFFICIENT_ATTENTION, b.MATH])
                   if sdp == "no_cudnn" else nullcontext())
        with torch.cuda.stream(torch.cuda.ExternalStream(streams[1])), backend:
            yield streams[0], sm_ids
    finally:
        try:
            torch.cuda.synchronize()
        finally:
            lib.flash_lanes_close(ctx)


@torch.inference_mode()
def run(args):
    lib = configure(args.lib)
    with lanes(lib, args.image_sms) as (stream, sm_ids):
        trial(args, lib, stream, sm_ids)


def trial(args, lib, stream, sm_ids):
    if args.trace:
        lib.flash_pair_inspect.argtypes = [*lib.flash_pair_run.argtypes, ct.POINTER(Profile)]
        lib.flash_pair_inspect.restype = ct.c_int
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    questions, answers = workload(tok, 8, args.input)
    ids = np.asarray(questions, dtype=np.int32)
    tokens = np.zeros((8, args.output), dtype=np.int32)
    times = np.zeros_like(tokens, dtype=np.float64)
    stats = np.zeros(4, dtype=np.float64)
    dit = DiT(args.dit, args.steps, 88, 33)
    reference = dit.reference()
    graphs = dit.capture(True)
    torch.cuda.synchronize()
    if args.elastic:
        # Both captures use dit's live buffers. Keep both graph sets and
        # their streams alive through all trials.
        full = torch.cuda.Stream()
        with torch.cuda.stream(full):
            shared_graphs = dit.capture(True)
        full.synchronize()
        lib.flash_pair_fallback.argtypes = [ct.c_void_p] * 4
        lib.flash_pair_fallback.restype = None
    error = ct.create_string_buffer(512)
    ctx = lib.flash_pair_init(bytes(args.weights), stream, error, len(error))
    if not ctx:
        raise RuntimeError(error.value.decode())
    handles = [ctx, torch.cuda.current_stream().cuda_stream, *(g.raw_cuda_graph_exec() for g in graphs)]
    if args.elastic:
        shared = [ctx, full.cuda_stream, *(g.raw_cuda_graph_exec() for g in shared_graphs)]
        lib.flash_pair_fallback(ctx, full.cuda_stream, shared[3], shared[4])
    arms = {"text": (0, 1), "image": (1, 1), "serial": (2, 1)}
    for chunk in sorted({1, min(5, args.steps), args.steps}):
        arms[f"manual_{chunk}"] = (3, chunk)
        arms[f"when_all_{chunk}"] = (4, chunk)
    if args.gates:
        arms["after_first"] = (5, 1)
        arms["paced"] = (6, 1)
        arms["after_first_all"] = (5, args.steps)
    if args.compact:
        names = ("text", "image", "serial", "manual_1", "when_all_1", "after_first")
        arms = {name: arms[name] for name in names if name in arms}
    if args.elastic:
        arms = {"shared_text": (9, 1), "shared_image": (1, 1), "shared_serial": (10, 1),
                "shared_gate": (8, 1), "partition": (5, 1), "handoff": (7, 1)}
    if args.trace:
        arms = {"paced": (6, 1), "after_first": (5, 1), "parallel": (4, 1),
                "blocks": (6, min(5, args.steps)), "whole": (5, args.steps)}
    data = {k: [] for k in arms}
    order = list(arms)
    try:
        for rep in range(-args.warmup, args.repeat):
            for name in order:
                mode, chunk = arms[name]
                times.fill(0)
                chosen = shared if args.elastic and mode in (1, 8, 9, 10) else handles
                params = (*chosen, args.steps, mode, chunk, ids.ctypes.data, args.input, args.output,
                          tokens.ctypes.data, times.ctypes.data, stats.ctypes.data, error, len(error))
                if args.trace and rep >= 0:
                    records = (Chunk * ((args.steps + chunk - 1) // chunk))()
                    profile = Profile(len(records), records)
                    status = lib.flash_pair_inspect(*params, ct.byref(profile))
                else:
                    status = lib.flash_pair_run(*params)
                if status:
                    raise RuntimeError(error.value.decode())
                if rep < 0:
                    continue
                row = dict(total_ms=stats[0])
                if mode == 7:
                    row.update(full_decode_batches=int(stats[2]), full_image_steps=int(stats[3]))
                if mode in (8, 9, 10) and stats[2] != args.output - 1:
                    raise RuntimeError("full-device control did not use the requested stream")
                if mode != 1:
                    gaps = np.diff(times, axis=1)
                    if times.min() <= 0 or gaps.min() < 0:
                        raise RuntimeError("missing token or invalid callback order")
                    hits = sum(tok.decode(t[:12].tolist()).strip().lower().startswith(a.lower())
                               for t, a in zip(tokens, answers))
                    row.update(text_ms=times.max(), ttft_ms=times[:, 0].max(),
                               itl_p50_ms=float(np.median(gaps)), itl_p95_ms=float(np.quantile(gaps, .95)),
                               itl_max_ms=gaps.max(), hits=hits,
                               tokens_sha256=hashlib.sha256(tokens.tobytes()).hexdigest())
                if mode not in (0, 9):
                    if dit.idx.item() != args.steps:
                        raise RuntimeError("incomplete graph loop")
                    row.update(image_ms=stats[1], **check(dit.image, reference))
                if args.trace:
                    row.update(sender_bytes=profile.sender_bytes, operation_bytes=profile.operation_bytes,
                               saved_ms=list(profile.saved), text_done_ms=profile.text_done or None,
                               tokens_ms=times.tolist(), chunk=chunk,
                               chunks=[{k: getattr(r, k) for k, _ in Chunk._fields_} for r in records])
                data[name].append(row)
            order.append(order.pop(0))
    finally:
        lib.flash_pair_close(ctx)
    report = dict(input=args.input, output=args.output, batch=8, steps=args.steps, label=88,
                  image_sms=args.image_sms, observed_sm_ids=sm_ids,
                  image_sdp=os.getenv("FLASH_SDP", "no_cudnn") if args.image_sms is not None else "auto",
                  full_prefill=os.getenv("FLASH_FULL_PREFILL") == "1",
                  text_priority=os.getenv("FLASH_PRIORITY", "default"),
                  seed=33, warmup=args.warmup, repeat=args.repeat, gpu=torch.cuda.get_device_name(),
                  runs=data)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    if args.trace:
        for k, (row,) in data.items():
            print(k, row["sender_bytes"], "sender bytes,", row["operation_bytes"],
                  "operation bytes,", len(row["chunks"]), "chunk(s)")
        return
    for k, rows in data.items():
        print(k, {field: round(median(row[field] for row in rows), 4)
                  for field in rows[0] if field != "tokens_sha256"})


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
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=18)
    parser.add_argument("--gates", action="store_true", help="include token-gated image scheduling")
    parser.add_argument("--image-sms", type=int, help="SMs for DiT, 0 for unpartitioned streams")
    parser.add_argument("--compact", action="store_true", help="only test one-step schedules")
    parser.add_argument("--trace", action="store_true",
                        help="record five sender schedules for sender_graph.py instead of timing trials")
    parser.add_argument("--elastic", action="store_true",
                        help="reclaim the full GPU after either model completes")
    opts = parser.parse_args()
    if opts.trace:
        if opts.compact or opts.gates or opts.elastic:
            parser.error("--trace selects its own schedules")
        opts.repeat = 1
    if opts.output < 2 or min(opts.warmup, opts.repeat) < 1 or not 1 <= opts.steps <= 1000:
        parser.error("invalid trial configuration")
    if opts.elastic and (not opts.image_sms or os.getenv("FLASH_FULL_PREFILL") != "1"):
        parser.error("--elastic requires --image-sms > 0 and FLASH_FULL_PREFILL=1")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(opts)
