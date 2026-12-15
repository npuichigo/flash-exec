"""Check the Qwen3 page-boundary tests, streaming timings and GSM8K outcomes."""

import argparse
import json
import sys
from math import isclose, isfinite
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from stream_times import CLOCKS, check_times
from trials import Trials, require, span, write_or_check

MODELS = {"0.6B": "qwen3_0_6b", "1.7B": "Qwen3-1.7B", "4B": "Qwen3-4B"}
LABELS = {"previous": "Previous", "fused": "Fused", "mma": "Fused + MMA"}
VERSIONS = {
    "previous": "336044a5dc0bdbcb88a2da780518a5e1757ea9173497e2a4d5e0ca057266b7bf",
    "fused": "58c96550b2b8c025daed1d6debee0eecf5027e977daa5f6fbb7e53ff80c682e6",
}
SHAPES = [(length, c) for length in (64, 128, 384) for c in (8, 32, 64)]


def settings(size, variant, doc):
    expected = {
        "FLASH_ATTENTION": "flashinfer",
        "FLASH_BACKEND": "custom",
        "FLASH_FAST": "1",
        "FLASH_GRAPHS": "1",
        "FLASH_KV_TOKENS": "131072",
        "FLASH_MMA": "2" if variant == "mma" or size == "4B" else "0",
        "FLASH_OPS": "sender",
    }
    require(
        doc["settings"] == expected
        and doc["model"] == MODELS[size]
        and doc["version"] == VERSIONS["previous" if variant == "previous" else "fused"]
        and doc["engine"] == "flash"
        and doc["slots"] == 128
        and doc["rows"] == 8192
        and doc["context"] == 2048
        and doc["depth"] == 2
        and doc["poll_us"] == 0
        and doc["warmup"] == 2
        and doc["dtype"] == "bfloat16"
        and not doc["prefix_cache"]
        and doc["temperature"] == 0,
        (size, variant),
    )


def variants(size):
    return ("previous", "fused") if size == "4B" else tuple(LABELS)


def streaming(size, variant, workloads, timings):
    points = {(length, c): [] for length, c in SHAPES}
    for order in ("a", "b"):
        path = Path(f"qwen3-{size.lower()}/{variant}.{order}.json")
        doc = json.loads((ROOT / "fixed" / path).read_text())
        settings(size, variant, doc)
        require(doc["rounds"] == 2 and doc["repeat"] == 4 and doc["spacing_ms"] == 0, path)
        results = doc["results"]
        require(list(results) == [f"{length}x128@{c}" for length, c in SHAPES], path)
        for length, c in SHAPES:
            label = f"{length}x128@{c}"
            point = results[label]
            key = path, label
            fingerprint = point["workload_sha256"]
            require(
                fingerprint == workloads.setdefault(label, fingerprint)
                and len(fingerprint) == 64
                and len(point["runs"]) == 4
                and (point["clients"], point["inputs"], point["outputs"]) == (c, length, 128),
                key,
            )
            for run in point["runs"]:
                require(
                    run["requests"] == 2 * c
                    and 0 <= run["fact_hits"] <= 2 * c
                    and 2 * c <= run["chunks"] <= 256 * c
                    and run["seconds"] > 0
                    and isclose(run["output_tokens_s"] * run["seconds"], 256 * c)
                    and len(run["tokens_sha256"]) == 64,
                    key,
                )
                for metric in CLOCKS:
                    x, y, z = [run[f"{metric}_p{q}_ms"] for q in (50, 95, 99)]
                    require(0 <= x <= y <= z and isfinite(z), key)
            points[length, c].extend(point["runs"])
        if timings:
            check_times(timings / path.with_suffix(".npz"), results)
    return points


def fixed(timings):
    workloads = {}
    yield "## Fixed output lengths"
    yield ""
    yield (
        "Median of eight passes. The change uses the previous version at the same load. "
        "First and gap are medians of per-pass p95 times in ms. Hits count city prefixes."
    )
    yield ""
    for size in MODELS:
        data = {key: streaming(size, key, workloads, timings) for key in variants(size)}
        yield f"### Qwen3-{size}"
        yield ""
        yield f"[Raw reports](fixed/qwen3-{size.lower()}/)"
        yield ""
        yield "| Input | Clients | Decoder | Tokens/s | Change | First | Gap | Hits |"
        yield "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |"
        for length, c in SHAPES:
            before = median(r["output_tokens_s"] for r in data["previous"][length, c])
            for key, points in data.items():
                rows = points[length, c]
                rate = median(r["output_tokens_s"] for r in rows)
                first = median(r["ttft_p95_ms"] for r in rows)
                gap = median(r["itl_p95_ms"] for r in rows)
                change = "–" if key == "previous" else f"{rate / before - 1:+.1%}"
                hits = span([r["fact_hits"] for r in rows])
                yield (
                    f"| {length} | {c} | {LABELS[key]} | {rate:,.0f} | {change} | "
                    f"{first:.2f} | {gap:.3f} | {hits}/{2 * c} |"
                )
        yield ""


def report(timings):
    yield "# Qwen3 grouped attention measurements"
    yield ""
    yield "[Study design and limitations](README.md) · [Individual grades](outcomes.tsv)"
    yield ""
    yield "## GSM8K at 64 clients"
    yield ""
    yield (
        "Six passes of 1,319 questions per row. Rates pool all six passes. "
        "First and gap are medians of the six per-pass p95 times in ms."
    )
    yield ""
    yield "| Model | Decoder | Score | Correct/s | Pass range | Tokens/s | First | Gap |"
    yield "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    study = Trials(ROOT)
    for size in MODELS:
        family = "qwen3-" + size.lower()

        def check(variant, doc, size=size):
            settings(size, variant, doc)
            require(doc["warmup_questions"] == 128 and doc["warmup_cap"] == 512, size)

        for key, row in study.series(family, 64, variants(size), check).items():
            yield (
                f"| [{size}](reports/{family}/scale-64/) | {LABELS[key]} | {row['score']} | "
                f"{row['correct']:.2f} | {row['min_rate']:.2f}–{row['max_rate']:.2f} | "
                f"{row['tokens']:,.0f} | {row['first']:.2f} | {row['gap']:.2f} |"
            )
    study.finish()
    yield ""
    yield from fixed(timings)
    yield "## BF16 reference on each generated prefix"
    yield ""
    yield "Each file covers three cache and graph settings with 137 requests each."
    yield ""
    yield "| Model | MMA | City prefixes / 137 | Greedy matches / 1,679 | Largest logit gap |"
    yield "| --- | ---: | ---: | ---: | ---: |"
    for size in MODELS:
        for mode in [2] if size == "4B" else [0, 2]:
            name = f"reference/qwen3-{size.lower()}-mma{mode}.json"
            rows = json.loads((ROOT / name).read_text())
            require(
                [(r["budget"], r["graphs"]) for r in rows]
                == [(32768, 1), (4608, 1), (4608, 0)],
                name,
            )
            for r in rows:
                require(
                    r["finite"]
                    and r["requests"] == 137
                    and r["choices"] == 1679
                    and 0 <= r["mean_gap"] <= r["max_gap"] <= 1.0,
                    name,
                )
            yield (
                f"| [{size}]({name}) | {mode} | {span([r['fact_hits'] for r in rows])} | "
                f"{span([r['greedy_matches'] for r in rows])} | {max(r['max_gap'] for r in rows)} |"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--timings", type=Path, help="optional fixed directory with raw NPZ files"
    )
    args = parser.parse_args()
    write_or_check(ROOT / "tables.md", report(args.timings), args.check)
