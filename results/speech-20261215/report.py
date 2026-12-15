"""Validate recorded speech runs and rebuild the tables with the standard library."""

import argparse
import json
import math
import re
import sys
from itertools import groupby
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "benchmarks" / "speech"))

import metrics

from workloads import TEXTS

TTS = {
    "cuda": "Flash Exec CUDA",
    "torch": "Flash Exec PyTorch",
    "vllm": "vLLM-Omni fused",
    "vllm-first": "vLLM-Omni priority",
    "sglang": "SGLang-Omni",
    "sglang-cute": "SGLang-Omni CuTeDSL",
}
OMNI = {"omni": "Flash Exec", "omni-vllm": "vLLM-Omni"}
PROMPTS = ["Paris", "Meeting", "Saturday"]


def words(text):
    numbers = {"9": "nine", "2": "two"}
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+", text.lower())
    return [numbers.get(token, token) for token in tokens]


def edits(left, right):
    previous = list(range(len(right) + 1))
    for i, x in enumerate(left, 1):
        row = [i]
        for j, y in enumerate(right):
            row.append(min(previous[j] + (x != y), previous[j + 1] + 1, row[-1] + 1))
        previous = row
    return previous[-1]


def check(row, *, transcripts=True):
    arrivals = row["arrivals"]
    duration = sum(size for _, size in arrivals) / (2 * metrics.RATE)
    lead = round(row["lead_ms"] * metrics.RATE / 1000)
    start, active = metrics.playback(arrivals, lead)
    expected = {
        "first_ms": arrivals[0][0],
        "continuous_ms": start,
        "active_ms": active,
        "seconds": duration,
        "rtf": row["wall_ms"] / (1000 * duration),
    }
    if arrivals[-1][0] > row["wall_ms"] or any(
        not math.isclose(row[key], value) for key, value in expected.items()
    ):
        raise ValueError(f"inconsistent timing for {row['id']}")
    if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) or (
        transcripts and not row["transcript"]
    ):
        raise ValueError(f"missing audio check for {row['id']}")
    if "request" in row:
        request = row["request"]
        if (
            request["input"] != TEXTS[row["prompt"]]
            or request["seed"] != row["round"] + 41
            or request["voice"] != "Ryan"
            or request["language"] != "English"
            or request["max_new_tokens"] != 256
            or not request["stream"]
        ):
            raise ValueError(f"unexpected TTS input for {row['id']}")
    elif any(row["prompt"] not in words(row[key]) for key in ("text", "transcript")):
        raise ValueError(f"missing answer for {row['id']}")


def read(root, name):
    path = root / f"{name}.jsonl"
    if not path.exists():
        path = root / name / "checked.jsonl"
    return records(path, name)


def records(path, name, *, transcripts=True):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"missing or duplicate records in {path}")
    for r in rows:
        check(r, transcripts=transcripts)
    cases = ["paris", "red", "blue"] if name in OMNI else [0, 1, 2]
    for i, (turn, batch) in enumerate(groupby(rows, key=lambda r: r["round"]), 1):
        schedules = ["overlap", "serial"] if name == "pairs" else [None]
        if i % 2 == 0:
            schedules.reverse()
        expected = [(p, s) for p in cases for s in schedules]
        if turn != i or [(r["prompt"], r.get("schedule")) for r in batch] != expected:
            raise ValueError(f"unexpected request order in {path}")
    return rows


def stats(rows):
    gaps = [r["continuous_ms"] - r["first_ms"] for r in rows]
    transcripts = [words(r["transcript"]) for r in rows]
    refs = [words(r["request"]["input"]) for r in rows]
    errors = [edits(a, b) for a, b in zip(refs, transcripts, strict=True)]
    return {
        "first": median(r["first_ms"] for r in rows),
        "active": median(r["active_ms"] for r in rows),
        "continuous": median(r["continuous_ms"] for r in rows),
        "lead": median(r["lead_ms"] for r in rows),
        "onset": median(r["continuous_ms"] + r["lead_ms"] for r in rows),
        "wall": median(r["wall_ms"] for r in rows),
        "cost": median(1000 * r["rtf"] for r in rows),
        "duration": median(r["seconds"] for r in rows),
        "gaps": sum(x > 5 for x in gaps),
        "exact": errors.count(0),
        "errors": sum(errors),
        "words": sum(map(len, refs)),
    }


def paired(pairs):
    for i in range(0, len(pairs), 2):
        a, b = pairs[i : i + 2]
        if a["request"] != b["request"] or a["round"] != b["round"]:
            raise ValueError("unpaired request")
        yield (a, b) if a["schedule"] == "serial" else (b, a)


def report(root, *, decoder=False):
    pairs = list(paired(read(root, "pairs")))
    groups = list(zip(*pairs, strict=True))
    matched = sum(a["sha256"] == b["sha256"] for a, b in pairs)
    yield "# Speech benchmark tables"
    yield ""
    yield "Medians in milliseconds unless marked. All clocks are client-side."
    yield ""
    yield "## Paired CUDA requests"
    yield ""
    yield f"{matched} of {len(groups[0])} pairs have identical PCM hashes."
    yield ""
    yield "| Prompt | Serial first | Overlap first | Serial active | Overlap active | Serial wall | Overlap wall |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    for p, label in [*enumerate(PROMPTS), (None, "All")]:
        a, b = [stats([r for r in rows if p is None or r["prompt"] == p]) for rows in groups]
        yield (
            f"| {label} | {a['first']:.1f} | {b['first']:.1f} | {a['active']:.1f} | "
            f"{b['active']:.1f} | {a['wall']:.1f} | {b['wall']:.1f} |"
        )

    engines = {"cuda": TTS["cuda"]} if decoder else TTS
    data = {label: read(root, key) for key, label in engines.items()}
    if len({len(rows) for rows in data.values()}) != 1:
        raise ValueError("TTS runs differ in length")
    yield ""
    yield "## Standalone TTS runs"
    yield ""
    yield "| Stack | First | Active | Continuous | Lead | Onset | Gaps >5 ms | Wall ms/audio s |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for name, rows in data.items():
        s = stats(rows)
        yield (
            f"| {name} | {s['first']:.1f} | {s['active']:.1f} | {s['continuous']:.1f} | "
            f"{s['lead']:.0f} | {s['onset']:.1f} | {s['gaps']}/{len(rows)} | {s['cost']:.1f} |"
        )
    yield ""
    yield "| Stack | Matching transcripts | Word edits / reference words | Longest wait for first PCM |"
    yield "| --- | ---: | ---: | ---: |"
    for name, rows in data.items():
        s = stats(rows)
        longest = max(r["first_ms"] for r in rows)
        yield (
            f"| {name} | {s['exact']}/{len(rows)} | {s['errors']}/{s['words']} | {longest:.1f} |"
        )
    yield ""
    yield "| Prompt | Stack | First | Active | Wall | Audio s | Wall ms/audio s |"
    yield "| --- | --- | ---: | ---: | ---: | ---: | ---: |"
    for p, label in enumerate(PROMPTS):
        for name, rows in data.items():
            s = stats([r for r in rows if r["prompt"] == p])
            yield (
                f"| {label} | {name} | {s['first']:.1f} | {s['active']:.1f} | "
                f"{s['wall']:.1f} | {s['duration']:.2f} | {s['cost']:.1f} |"
            )

    if decoder:
        return

    omni = {label: read(root, key) for key, label in OMNI.items()}
    if len({len(rows) for rows in omni.values()}) != 1:
        raise ValueError("Omni runs differ in length")
    if (
        len(
            {
                r["question_sha256"]
                for rows in omni.values()
                for r in rows
                if r["prompt"] != "paris"
            }
        )
        != 1
    ):
        raise ValueError("different spoken questions")
    yield ""
    yield "## Qwen2.5-Omni"
    yield ""
    yield "| Prompt | Stack | First text | First audio | Continuous | Wall | Audio s | Chunks |"
    yield "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    for prompt in ("paris", "red", "blue"):
        for name, rows in omni.items():
            batch = [r for r in rows if r["prompt"] == prompt]
            text = median(r["text_ms"][0] for r in batch)
            first = median(r["first_ms"] for r in batch)
            continuous = median(r["continuous_ms"] for r in batch)
            wall = median(r["wall_ms"] for r in batch)
            seconds = median(r["seconds"] for r in batch)
            chunks = median(len(r["arrivals"]) for r in batch)
            yield (
                f"| {prompt.title()} | {name} | {text:.1f} | {first:,.1f} | "
                f"{continuous:,.1f} | {wall:,.1f} | {seconds:.2f} | {chunks:g} |"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--decoder", action="store_true", help="native decoder follow-up only")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    directory = HERE / "data" / "decoder" if args.decoder else HERE / "data"
    table = "decoder.md" if args.decoder else "tables.md"
    output = "\n".join(report(args.root or directory, decoder=args.decoder)) + "\n"
    if args.check:
        if output != (HERE / table).read_text():
            raise SystemExit("stale speech tables")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
