"""Verify closed-loop bench-replay output, including optional slot lease traces."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from math_sweep import DATA_SHA256, grade, metrics, pack, prepare

CONFIG = ("slots", "clients", "dynamic_clients", "context", "rows", "draft_vocab",
          "warmup", "warmup_questions", "warmup_cap", "repeat", "poll_us", "depth",
          "prefill_delay_steps", "prefill_delay_min_decode")


def leases(meta, rows):
    """Validate that a physical slot is never occupied by two requests."""
    last = [0] * meta["slots"]
    occupied = 0
    for row in rows:
        slot, admit, release = row["slot"], row["admit_us"], row["release_us"]
        if (not 0 <= slot < len(last) or last[slot] > admit
                or not row["start_us"] <= admit <= row["at_us"][0]
                or row["end_us"] > release):
            raise ValueError("inconsistent slot lease")
        occupied += release - admit
        last[slot] = release
    steps = meta["decode_steps"]
    count = meta["decode_rows"]
    if not 0 <= steps <= count <= steps * len(last) or max(last) <= 0:
        raise ValueError("invalid decode counters")
    usage = dict(released_s=max(last) / 1e6, occupied_fraction=occupied / (max(last) * len(last)),
                 decode_rows=count, decode_steps=steps, mean_rows=count / steps if steps else None)
    if "prefill_steps" in meta or "prefill_rows" in meta:
        steps, count, capacity = meta.get("prefill_steps"), meta.get("prefill_rows"), meta.get("rows")
        if (any(type(x) is not int for x in (steps, count, capacity)) or
                not 1 <= steps <= count <= steps * capacity or count < len(rows)):
            raise ValueError("invalid prefill counters")
        usage.update(prefill_steps=steps, prefill_rows=count, mean_prefill_rows=count / steps)
    return usage


def records(stream, n, cap):
    settings = None
    for line in stream:
        meta = json.loads(line)
        if meta["requests"] != n or meta["mode"] not in ("continuous", "waves"):
            raise ValueError("expected a closed-loop replay of exactly the supplied workload")
        current = tuple(meta.get(k) for k in (*CONFIG, "max_tokens")) + ("cpu_seconds" in meta,)
        if "depth" in meta and (type(meta["depth"]) is not int or meta["depth"] not in (1, 2)):
            raise ValueError("invalid replay frame depth")
        if type(meta.get("poll_us", 0)) is not int or meta.get("poll_us", 0) < 0:
            raise ValueError("invalid poll interval")
        for key in ("prefill_delay_steps", "prefill_delay_min_decode"):
            value = meta.get(key, 0)
            if type(value) is not int or not 0 <= value < 2**31:
                raise ValueError(f"invalid {key}")
        if "cpu_seconds" in meta:
            cpu = meta["cpu_seconds"]
            if type(cpu) not in (float, int) or not 0 <= cpu < math.inf:
                raise ValueError("invalid process CPU time")
        if "clients" in meta and not 1 <= meta["clients"] <= meta["slots"]:
            raise ValueError("invalid number of clients")
        if meta.get("max_tokens", cap) != cap or (settings is not None and settings != current):
            raise ValueError("different token limit or mixed replay settings")
        settings = current
        rows = [json.loads(stream.readline()) for _ in range(n)]
        ids = np.full((n, cap), -1, dtype=np.int32)
        us = np.full((n, cap + 2), -1, dtype=np.int64)
        for i, row in enumerate(rows):
            length = len(row["ids"])
            if not 1 <= length <= cap or length != len(row["at_us"]) or min(row["ids"]) < 0:
                raise ValueError(f"invalid reply {i}")
            ids[i, :length] = row["ids"]
            us[i, 0], us[i, -1] = row["start_us"], row["end_us"]
            us[i, 1:1+length] = row["at_us"]
        if meta["output_tokens"] != int((ids >= 0).sum()):
            raise ValueError("incorrect output count")
        if ("prefill_steps" in meta or "prefill_rows" in meta) and "decode_steps" not in meta:
            raise ValueError("missing decode counters")
        yield meta, ids, us, leases(meta, rows) if "decode_steps" in meta else None


def run(args):
    with args.prompts.open() as f:
        supplied = [list(map(int, line.split())) for line in f]
    args.limit = len(supplied)
    tok, prompts, stops, gold = prepare(args)
    if supplied != prompts:
        raise ValueError("prompt file differs from the tokenized questions")
    report = dict(engine="native", model=args.model.name, qwen35=args.qwen35, data_sha256=DATA_SHA256,
                  workload_sha256=sha256(json.dumps(prompts).encode()).hexdigest(),
                  input_tokens=sum(map(len, prompts)), max_tokens=args.max_tokens,
                  stop_ids=stops, policies=[], runs=[], leases=[])
    raw = dict(gold=gold)
    with args.input.open() as f:
        for i, (meta, ids, us, usage) in enumerate(records(f, len(prompts), args.max_tokens)):
            if usage and usage.get("prefill_rows", report["input_tokens"]) != report["input_tokens"]:
                raise ValueError("prefill count differs from prompt token count")
            if i == 0:
                report.update({k: meta[k] for k in CONFIG if k in meta})
                if "draft_vocab" in meta:
                    report["draft_tokens"] = int(meta["draft_vocab"] > 0)
                    if report["draft_tokens"] and not args.qwen35:
                        raise ValueError("a speculative replay requires --qwen35")
            pred = grade(tok, ids)
            scores = metrics(meta["seconds"], ids, us, pred, gold, stops,
                             refill_from=meta.get("clients") if meta["mode"] == "continuous" else None)
            if "cpu_seconds" in meta:
                report.setdefault("cpu_seconds", []).append(meta["cpu_seconds"])
            report["runs"].append(scores)
            report["policies"].append(meta["mode"])
            report["leases"].append(usage)
            if args.keep_tokens:
                raw[f"ids{i}"], raw[f"pred{i}"], raw[f"us{i}"] = ids, pred, pack(us)
            print(i, meta["mode"], round(scores["seconds"], 3), scores["strict_hits"],
                  round(scores["correct_s"], 3))
    if not report["runs"]:
        raise ValueError("no replay results")
    if "repeat" in report and len(report["runs"]) != report["repeat"]:
        raise ValueError("wrong number of repetitions")
    if args.keep_tokens:
        np.savez_compressed(args.out.with_suffix(".npz"), **raw)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--qwen35", action="store_true")
    ap.add_argument("--keep-tokens", action="store_true", help="save IDs and timestamps for --rescore")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--context", type=int, default=1020)
    run(ap.parse_args())
