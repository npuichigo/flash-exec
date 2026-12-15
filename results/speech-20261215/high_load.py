"""Verify streamed Qwen3-TTS arrivals and summarize repeated HTTP load tests."""

import argparse
from collections import Counter
from statistics import median

from load_records import HERE, TEXTS, check_batches, levels, read_rows
from load_report import statistics, successful
from report import edits, words

DATA = HERE / "batches"
CLIENTS = (8, 16, 32, 48, 64)
PASSES = (1, 2, 3)
STACKS = {
    "flash": "Flash Exec CUDA",
    "vllm": "vLLM-Omni with first-audio priority",
    "sglang": "SGLang-Omni with CuTeDSL",
}
TIMING = (
    "requests_s",
    "audio_s_per_s",
    "median_first_ms",
    "p95_first_ms",
    "median_continuous_ms",
    "p95_continuous_ms",
    "audible",
    "median_wall_ms",
)


def runs(name):
    control = name == "flash-32"
    paths = [name] if control else [f"{name}-{p}" for p in PASSES]
    plan = {} if control else {"clients": CLIENTS, "attempts": 192}
    for stem in paths:
        path = DATA / f"{stem}.csv"
        groups = dict(levels(read_rows(path), False, **plan))
        error = Counter(r["error"] for group in groups.values() for r in group if "error" in r)
        if error.keys() - {"IncompleteRead"}:
            raise ValueError(f"unexpected errors in {path}")
        batch = {}
        if name.startswith("flash"):
            counters = path.with_name(f"{path.stem}-batches.csv")
            batch = dict(check_batches(counters, groups, False, 32 if control else 64))
        yield path, groups, batch


def aggregate(passes):
    """Weight each pass equally for rates and quantiles. Sum the counts."""
    for c in passes[0][1]:
        samples = [statistics(groups[c]) for _, groups, _ in passes]
        row = {k: median(s[k] for s in samples) for k in TIMING}
        row.update(
            completed=sum(s["completed"] for s in samples),
            attempts=sum(len(groups[c]) for _, groups, _ in passes),
            stalls=sum(s["gaps"] for s in samples),
            rates=[s["audio_s_per_s"] for s in samples],
            delays=[s["p95_continuous_ms"] for s in samples],
        )
        yield c, row


def quality(passes):
    replies = successful(
        [r for _, groups, _ in passes for rows in groups.values() for r in rows]
    )
    refs = [words(TEXTS[int(r["prompt"])]) for r in replies]
    errors = [edits(a, words(r["transcript"])) for a, r in zip(refs, replies, strict=True)]
    at_limit = sum(r["seconds"] >= 20.48 for r in replies)
    return (
        f"Whisper matched {errors.count(0):,} of {len(replies):,} normalized prompts exactly. "
        f"It recorded {sum(errors):,} word edits across {sum(map(len, refs)):,} reference words. "
        f"{at_limit} completed responses reached 20.48 seconds."
    )


def batches(passes):
    links = [
        f"[{i}]({path.stem}-batches.csv)" for i, (path, _, _) in enumerate(passes, start=1)
    ]
    yield "Server counters for each pass " + " · ".join(links)
    yield ""
    yield "| Clients | Peak Talker batch | Shared Talker steps | Peak codec batch | Shared codec steps |"
    yield "| ---: | ---: | ---: | ---: | ---: |"
    for c in passes[0][1]:
        rows = [r for _, _, batch in passes for r in batch[c]]
        out = [str(c)]
        for key in ("talker", "codec"):
            peak = max(r[key + "_peak"] for r in rows)
            total = sum(r[key + "_steps"] for r in rows)
            shared = sum(r[key + "_shared"] for r in rows)
            out.extend([str(peak), f"{shared / total:.2%}"])
        yield "| " + " | ".join(out) + " |"
    yield ""


def report():
    yield "# Qwen3-TTS at up to 64 concurrent clients"
    yield ""
    yield (
        "[Study design](../batches.md) · Values are medians of three pass statistics. "
        "All counts are totals. The last series has one pass for comparison with an earlier run."
    )
    yield ""
    yield (
        "Times are in milliseconds. First measures the first PCM bytes. Gap-free "
        "uses every arrival, and audible adds the leading silence before computing "
        "the median. Stalls counts replies that would underrun if started at the first bytes. "
        "Shared steps count completed requests' contributions to batches with other requests."
    )
    yield ""
    for name, label in {
        **STACKS,
        "flash-32": "Flash Exec CUDA with the earlier load settings",
    }.items():
        series = list(runs(name))
        data = dict(aggregate(series))
        yield f"## {label}"
        yield ""
        links = [f"[{i}]({p.name})" for i, (p, _, _) in enumerate(series, start=1)]
        yield "Client records for each pass " + " · ".join(links)
        yield ""
        yield (
            "| Clients | OK | Req/s | Audio s/s | First | p95 first | Gap-free | "
            "p95 gap-free | Audible | Total | Stalls |"
        )
        yield "|" + " ---: |" * 11
        for c, s in data.items():
            values = " | ".join(f"{s[key]:.2f}" for key in TIMING)
            yield f"| {c} | {s['completed']}/{s['attempts']} | {values} | {s['stalls']} |"
        yield ""
        yield quality(series)
        yield ""
        if len(series) > 1:
            yield "| Clients | Audio s/s by pass | p95 gap-free by pass |"
            yield "| ---: | ---: | ---: |"
            for c, s in data.items():
                fields = [", ".join(f"{v:.2f}" for v in s[k]) for k in ("rates", "delays")]
                yield f"| {c} | {fields[0]} | {fields[1]} |"
            yield ""
        if name.startswith("flash"):
            yield from batches(series)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = "\n".join(report()).strip() + "\n"
    if args.check:
        if text != (DATA / "README.md").read_text():
            raise SystemExit("Qwen3-TTS tables are stale")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
