"""A balanced crossover of the Qwen3 operator path and the worker's frame queue."""
import argparse
import asyncio
from contextlib import ExitStack
from hashlib import sha256
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from bench import flash_settings
from flash_stream import FlashStream
import math_sweep as gsm

CELLS = (("sender", "sender"), ("direct", "sender"), ("sender", "raw"), ("direct", "raw"))
# Each cell appears once in each position and follows each other cell once per block.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


async def run(args):
    cells = CELLS[::-1] if args.reverse else CELLS
    tok, prompts, stops, gold = gsm.prepare(args)
    common = dict(engine="flash", model=args.model.name, dtype="bfloat16", slots=128,
                  context=args.context, rows=8192, clients=64, prefix_cache=False, thinking=False,
                  max_tokens=args.max_tokens, stop_ids=stops, sampling={}, temperature=0, seed=73,
                  warmup=2, warmup_questions=128, warmup_cap=args.max_tokens, repeat=args.repeat,
                  poll_us=0, depth=2, stream_interval=1, data_sha256=gsm.DATA_SHA256,
                  instruction=gsm.INSTRUCTION, input_tokens=sum(map(len, prompts)),
                  workload_sha256=sha256(json.dumps(prompts).encode()).hexdigest())
    args.out.mkdir(parents=True, exist_ok=True)
    reports, engines, meters, outputs = [], [], [], []
    with ExitStack() as stack:
        for window, path in cells:
            lib = getattr(args, window)
            os.environ["FLASH_OPS"] = path
            engine = stack.enter_context(FlashStream(lib, args.weights, 128, args.context, 8192, 2, seed=73))
            engines.append(engine.generate)
            report = dict(common, window=window, version=sha256(lib.read_bytes()).hexdigest(),
                          settings=flash_settings(), runs=[])
            reports.append(report)
            outputs.append(dict(gold=gold))
            meters.append(stack.enter_context(gsm.gpu_activity(report, args.gpu_activity)))
            for _ in range(2):
                await gsm.measure(engine.generate, prompts[:128], 64, args.max_tokens, stops)
            print("ready", window, path, flush=True)
        for rep in range(args.repeat):
            for i in ORDERS[rep % len(ORDERS)]:
                with meters[i]():
                    elapsed, ids, us = await gsm.measure(engines[i], prompts, 64, args.max_tokens, stops)
                predictions = gsm.grade(tok, ids)
                record = gsm.metrics(elapsed, ids, us, predictions, gold, stops)
                reports[i]["runs"].append(record)
                raw = outputs[i]
                raw[f"ids{rep}"], raw[f"pred{rep}"], raw[f"us{rep}"] = ids, predictions, gsm.pack(us)
                print(rep, *cells[i], round(elapsed, 4), record["strict_hits"], round(record["correct_s"], 2),
                      record["output_tokens"], flush=True)
    for cell, report, raw in zip(cells, reports, outputs, strict=True):
        base = args.out / "-".join(cell)
        np.savez_compressed(base.with_suffix(".npz"), **raw)
        base.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for option in ("model", "weights", "data", "sender", "direct", "out"):
        ap.add_argument("--" + option, type=Path, required=True)
    ap.add_argument("--repeat", type=int, default=16)
    ap.add_argument("--reverse", action="store_true", help="reverse assignment of implementations to rotation positions")
    ap.add_argument("--gpu-activity", action="store_true")
    ap.set_defaults(limit=1319, context=2048, max_tokens=512)
    options = ap.parse_args()
    if options.repeat <= 0 or options.repeat % len(ORDERS):
        ap.error("--repeat must be a positive multiple of four")
    if options.sender.read_bytes() == options.direct.read_bytes():
        ap.error("supply distinct builds for the two windows")
    asyncio.run(run(options))
