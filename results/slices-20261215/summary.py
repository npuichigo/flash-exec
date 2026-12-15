"""Recompute the fixed-length and natural-stop checks for split-page attention."""

import argparse
import csv
import io
import json
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stream_times import check_points, check_times, fixed_totals
from trials import Trials, require, span, write_or_check

ROOT = Path(__file__).resolve().parent
MODELS = {"0.6B": "qwen3_0_6b", "1.7B": "Qwen3-1.7B"}
LIBS = {
    "baseline": "2baf22aa931605b31578d68450401b068f07d0b7bebc099b4c84c4098428cd6b",
    "split": "88709c4329a83ac35f16095ff3c4d48db95b33165cf65c32f7671de8950047da",
}
VERSIONS = {**LIBS, "vllm": "0.34.0", "sglang": "1.0.0"}
SHAPES = ((128, 128), (384, 128), (256, 512), (768, 128), (1536, 128))
CLIENTS = (1, 4, 8, 16, 32, 64)
GRID = {f"{a}x{b}@{c}": (a, b, c) for a, b in SHAPES for c in CLIENTS}


def settings(name, doc, *, size, fixed):
    expected = dict(
        model=MODELS[size],
        engine="flash" if name in LIBS else name,
        version=VERSIONS[name],
        slots=128,
        rows=8192,
        context=2048,
        dtype="bfloat16",
        prefix_cache=False,
        temperature=0,
        warmup=2,
        repeat=3,
    )
    if fixed:
        expected.update(rounds=2, spacing_ms=0)
    else:
        expected.update(warmup_questions=128, warmup_cap=512)
    if name in LIBS:
        flags = dict(
            FLASH_ATTENTION="flashinfer",
            FLASH_BACKEND="custom",
            FLASH_FAST="1",
            FLASH_GRAPHS="1",
            FLASH_KV_TOKENS="131072",
            FLASH_LOOKAHEAD_LAYERS="0",
            FLASH_MMA="0",
            FLASH_OPS="sender",
        )
        expected.update(
            settings=flags, depth=2, poll_us=0 if fixed else 50, prefill_delay_steps=0
        )
    if name == "vllm":
        grid = [1, 2, 4, *range(8, 257, 8), *range(288, 513, 32), *range(576, 1025, 64)]
        expected["graph_options"] = dict(
            compilation_config=dict(
                cudagraph_mode="FULL", prefill_cudagraph_capture_token_sizes=grid
            )
        )
    if name == "sglang":
        prefill = dict(backend="full", full_prefill_max_req=64)
        expected["graph_options"] = dict(
            enable_mixed_chunk=True, cuda_graph_config=dict(prefill=prefill)
        )
    for key, value in expected.items():
        require(doc[key] == value, (name, size, key))


def fixed_rows(timings):
    files = set((ROOT / "fixed").rglob("*.json"))
    workloads = {}
    for size in MODELS:
        family = f"qwen3-{size.lower()}"
        reports = {}
        for name in VERSIONS:
            orders = []
            for order in "ab":
                key = f"{name}.{order}"
                path = ROOT / "fixed" / family / f"{key}.json"
                files.remove(path)
                doc = json.loads(path.read_text())
                settings(name, doc, size=size, fixed=True)
                points = doc["results"]
                require(list(points) == list(GRID), path)
                check_points(path, points, GRID, workloads)
                if timings:
                    check_times(timings / family / "fixed" / f"{key}.npz", points)
                orders.append(points)
            reports[name] = orders
        for label, (inputs, outputs, clients) in GRID.items():
            for name, orders in reports.items():
                runs = [r for points in orders for r in points[label]["runs"]]
                yield dict(
                    model=f"Qwen3-{size}",
                    inputs=inputs,
                    outputs=outputs,
                    clients=clients,
                    engine=name,
                    passes=len(runs),
                    requests_per_pass=2 * clients,
                    hits=sum(r["fact_hits"] for r in runs),
                    **fixed_totals(runs, 2 * outputs * clients),
                )
    require(not files, "unexpected fixed reports")


def tables(grid):
    yield "# Qwen3 on a single H100"
    yield ""
    yield "[Design and interpretation](README.md) · [Commands](reproduce.md) · [Fixed-shape CSV](summary.csv)"
    yield ""
    yield "## Natural stops"
    yield ""
    yield "Six full GSM8K passes per row. Rates pool all passes. The last two columns give the median of the per-pass p95 times in milliseconds."
    yield ""
    yield "| Size | Clients | Decoder | Correct / 1,319 | Correct/s | Tokens/s | First | Gap |"
    yield "|---|---:|---|---:|---:|---:|---:|---:|"
    trials = Trials(ROOT)
    for size in MODELS:
        family = f"qwen3-{size.lower()}"
        for clients in (8, 64):
            check = partial(settings, size=size, fixed=False)
            for name, row in trials.series(family, clients, LIBS, check).items():
                yield (
                    f"| [{size}](reports/{family}/scale-{clients}) | {clients} | {name} | {row['score']} | "
                    f"{row['correct']:.2f} | {row['tokens']:,.0f} | {row['first']:.2f} | {row['gap']:.2f} |"
                )
    trials.finish()
    yield ""
    yield "## Fixed lengths"
    yield ""
    yield "Output tokens/s pooled across six passes. The change compares Flash Exec with and without splitting. Both builds use the same scheduler. Each client submits two requests per pass. The CSV includes both process orders, answer-prefix counts and p95 latencies."
    for size in MODELS:
        yield ""
        yield f"### [Qwen3-{size}](fixed/qwen3-{size.lower()})"
        yield ""
        yield "| In | Out | Clients | Baseline | Split policy | Change | vLLM | SGLang |"
        yield "|---:|---:|---:|---:|---:|---:|---:|---:|"
        for a, b, c in GRID.values():
            rows = [
                x
                for x in grid
                if (x["model"], x["inputs"], x["outputs"], x["clients"])
                == (f"Qwen3-{size}", a, b, c)
            ]
            rates = {x["engine"]: x["output_tokens_s"] for x in rows}
            before, after = rates["baseline"], rates["split"]
            change = after / before - 1
            delta = f"{change:+.1%}" if abs(change) >= 0.0005 else "0.0%"
            yield (
                f"| {a} | {b} | {c} | {before:,.0f} | {after:,.0f} | {delta} | "
                f"{rates['vllm']:,.0f} | {rates['sglang']:,.0f} |"
            )
    yield ""
    yield "## Greedy choices against the BF16 reference"
    yield ""
    yield "Each of three cache and graph settings checks 137 prompts, scoring each token on its generated prefix."
    yield ""
    yield "| Size | City prefixes / 137 | Greedy matches / 1,679 | Largest logit gap |"
    yield "|---|---:|---:|---:|"
    for size in MODELS:
        path = f"reference/qwen3-{size.lower()}.json"
        records = json.loads((ROOT / path).read_text())
        require(
            [(r["budget"], r["graphs"]) for r in records] == [(32768, 1), (4608, 1), (4608, 0)],
            path,
        )
        require(
            all(
                r["finite"]
                and r["requests"] == 137
                and r["choices"] == 1679
                and 0 <= r["fact_hits"] <= 137
                and 0 <= r["greedy_matches"] <= 1679
                and 0 <= r["mean_gap"] <= r["max_gap"] <= 1
                for r in records
            ),
            path,
        )
        yield (
            f"| [{size}]({path}) | {span([r['fact_hits'] for r in records])} | "
            f"{span([r['greedy_matches'] for r in records])} | {max(r['max_gap'] for r in records)} |"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    ap.add_argument(
        "--timings", type=Path, help="Original reports root with the fixed-shape NPZ files"
    )
    args = ap.parse_args()
    rows = list(fixed_rows(args.timings))
    out = io.StringIO()
    writer = csv.DictWriter(out, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if args.write or args.check:
        write_or_check(ROOT / "tables.md", tables(rows), args.check)
        write_or_check(ROOT / "summary.csv", out.getvalue().splitlines(), args.check)
    else:
        sys.stdout.write(out.getvalue())


if __name__ == "__main__":
    main()
