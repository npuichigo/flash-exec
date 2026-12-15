"""Rebuild the concurrent speech tables using only the standard library."""

import argparse
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "speech"))

from continuous import summarize

from load_records import (
    DATA,
    SCHEDULE_LEVELS,
    TEXTS,
    check_batches,
    levels,
    read_rows,
    stages,
)
from report import edits, words

# A slot limit bounds resident requests. Each replay uses its own ready subset.
TTS = {
    "cuda": "Flash Exec CUDA · 32 slots",
    "torch": "Flash Exec PyTorch · 32 slots",
    "vllm": "vLLM-Omni fused",
    "vllm-first": "vLLM-Omni first audio priority",
    "sglang": "SGLang-Omni",
    "sglang-cute": "SGLang-Omni CuTeDSL",
    "cuda8": "Flash Exec CUDA · 8 slots",
    "cuda16": "Flash Exec CUDA · 16 slots",
}
OMNI = {"omni": "Flash Exec · 16 slots", "omni-vllm": "vLLM-Omni"}
SLOTS = {"cuda": 32, "cuda8": 8, "cuda16": 16, "torch": 32, "omni": 16}


def read(name):
    return dict(levels(read_rows(DATA / f"{name}.csv"), name in OMNI))


def successful(rows):
    return [r for r in rows if "error" not in r]


def statistics(rows):
    s = summarize(rows)
    ok = successful(rows)
    s["completed"] = len(ok)
    if ok:
        s["audible"] = median(r["continuous_ms"] + r["lead_ms"] for r in ok)
        s["gaps"] = sum(r["continuous_ms"] > r["first_ms"] for r in ok)
    return s


def table(names, omni):
    body = []
    for name, label in names.items():
        groups = read(name)
        body.extend(
            [
                f"### {label}",
                "",
                f"[Client records]({name}.csv)",
                "",
                "| Clients | OK | Req/s | Audio s/s | First | p95 first | Active | Gap-free | p95 gap-free | Audible | Total | Gaps |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for c, group in groups.items():
            s = statistics(group)
            timing = (
                " | ".join(
                    f"{s[k]:.1f}"
                    for k in (
                        "median_first_ms",
                        "p95_first_ms",
                        "median_active_ms",
                        "median_continuous_ms",
                        "p95_continuous_ms",
                        "audible",
                        "median_wall_ms",
                    )
                )
                if s["completed"]
                else "– | – | – | – | – | – | –"
            )
            body.append(
                f"| {c} | {s['completed']}/{len(group)} | {s['requests_s']:.2f} | "
                f"{s['audio_s_per_s']:.2f} | {timing} | {s.get('gaps', '–')} |"
            )
        body.append("")
        ok = successful([r for group in groups.values() for r in group])
        if omni:
            body.extend(
                [
                    "| Clients | First text | Last text | Text matches | Speech matches |",
                    "| ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for c, group in groups.items():
                replies = successful(group)
                if not replies:
                    body.append(f"| {c} | – | – | – | – |")
                    continue
                first = median(r["first_text_ms"] for r in replies)
                last = median(r["last_text_ms"] for r in replies)
                matches = [
                    sum(r["prompt"] in words(r[k]) for r in replies)
                    for k in ("text", "transcript")
                ]
                body.append(
                    f"| {c} | {first:.1f} | {last:.1f} | "
                    f"{matches[0]}/{len(replies)} | {matches[1]}/{len(replies)} |"
                )
            body.append("")
        else:
            pairs = [(words(TEXTS[int(r["prompt"])]), words(r["transcript"])) for r in ok]
            distances = [edits(a, b) for a, b in pairs]
            total = sum(len(a) for a, _ in pairs)
            cap = sum(r["seconds"] >= 20.48 for r in ok)
            body.extend(
                [
                    (
                        f"Whisper matched {distances.count(0)}/{len(ok)} normalized prompts exactly "
                        f"with {sum(distances):,} word edits across {total:,} reference words. "
                        f"{cap} completed replies reached 20.48 s."
                    ),
                    "",
                ]
            )
        if name in SLOTS:
            body += batch_table(name, groups, omni)
    return body


def batch_table(name, groups, omni):
    keys = stages(omni)
    path = DATA / f"{name}-batches.csv"
    rows = [
        (
            f"[Server records]({path.name}) give the largest batch and fraction of steps "
            "shared with at least one other request."
        ),
        "",
        "| Clients | " + " | ".join(k.title() for k in keys) + " |",
        "| ---: |" + " ---: |" * len(keys),
    ]
    for clients, group in check_batches(path, groups, omni, SLOTS[name]):
        values = []
        for key in keys:
            peak = max(r[key + "_peak"] for r in group)
            total = sum(r[key + "_steps"] for r in group)
            shared = sum(r[key + "_shared"] for r in group)
            values.append(f"{peak} · {shared / total:.1%}")
        rows.append(f"| {clients} | " + " | ".join(values) + " |")
    return [*rows, ""]


def controls():
    paths = [(trial, schedule) for trial in range(1, 5) for schedule in ("serial", "overlap")]
    runs = {
        (trial, schedule): dict(
            levels(read_rows(DATA / f"{schedule}-{trial}.csv"), False, control=True)
        )
        for trial, schedule in paths
    }
    body = [
        "## Scheduling control",
        "",
        (
            "Four passes per policy on the same 32-slot native service. Each cell below "
            "reports the median of four pass statistics. OK sums completions across passes. "
            "The seed for each request is 42 plus the integer quotient of its index by three."
        ),
        "",
        "| Clients | Policy | OK | Req/s | Audio s/s | First | p95 first | Gap-free | Total |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in SCHEDULE_LEVELS:
        for mode in ("serial", "overlap"):
            stats = [statistics(runs[i, mode][c]) for i in range(1, 5)]
            complete = sum(r["completed"] for r in stats)
            attempts = sum(r["requests"] for r in stats)
            numbers = []
            for key in (
                "requests_s",
                "audio_s_per_s",
                "median_first_ms",
                "p95_first_ms",
                "median_continuous_ms",
                "median_wall_ms",
            ):
                value = median(r[key] for r in stats)
                numbers.append(f"{value:.1f}" if key.endswith("_ms") else f"{value:.2f}")
            body.append(
                f"| {c} | {mode} | {complete}/{attempts} | " + " | ".join(numbers) + " |"
            )
    body.extend(
        [
            "",
            "| Pass | Clients | Policy | OK | Req/s | Audio s/s | First | Gap-free | Word edits / words |",
            "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for trial in range(1, 5):
        order = ("overlap", "serial") if trial % 2 else ("serial", "overlap")
        for mode in order:
            for c, group in runs[trial, mode].items():
                pairs = [
                    (words(TEXTS[int(r["prompt"])]), words(r["transcript"]))
                    for r in successful(group)
                ]
                distance = sum(edits(a, b) for a, b in pairs)
                reference = sum(len(a) for a, _ in pairs)
                s = statistics(group)
                body.append(
                    f"| {trial} | {c} | [{mode}]({mode}-{trial}.csv) | {len(pairs)}/{len(group)} | "
                    f"{s['requests_s']:.2f} | {s['audio_s_per_s']:.2f} | {s['median_first_ms']:.1f} | "
                    f"{s['median_continuous_ms']:.1f} | {distance}/{reference} |"
                )
    return [*body, ""]


def render():
    intro = """# Continuous batching over loopback HTTP

[Study and reproduction](../load.md) · [TTS](#qwen3-tts) · [Omni](#qwen25-omni) · [Scheduling](#scheduling-control)

Each row measures a complete sweep at a given number of clients on one
H100. Rates use all elapsed time including failed attempts. OK counts
successful responses over attempts. Audio s/s counts seconds of completed
PCM per wall second. Durations are **milliseconds** over successes,
reported as medians except for nearest-rank p95.

* **First** measures the first PCM bytes. **Active** measures arrival of
  the first complete nonquiet 10 ms block.
* **Gap-free** is the earliest playback start possible without starving
  later. **Gaps** counts responses that would have stalled if playback
  began on the first bytes.
* **Audible** estimates when the first nonquiet block would play if
  starting at the gap-free time and preserving leading silence.
* **Total** includes the full response. Text times use parsed SSE events.
  Omni matches look for the expected city or color as a word.
* **Shared steps** count per-request rows in multirow replays divided by
  all rows of that stage for successful requests. Padding is excluded.

In the client CSVs, the arrivals column stores pairs of elapsed
microseconds and PCM bytes separated by a colon. Other time columns use
the unit in the header. Request indices start at zero within a level.
TTS prompt indices refer to [TEXTS](../../../benchmarks/speech/workloads.py).
A failed attempt has timing and an exception class. Server CSVs list
successful replies in completion order, with counters for each stage.
Use the client count and audio duration distribution to compare groups.
Individual rows in the two files may appear in different orders.

## Qwen3-TTS
"""
    return "\n".join(
        [intro, *table(TTS, False), "## Qwen2.5-Omni", "", *table(OMNI, True), *controls()]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = DATA / "README.md"
    result = render()
    if args.check:
        if result != path.read_text():
            raise SystemExit(f"out of date: {path}")
    else:
        path.write_text(result)


if __name__ == "__main__":
    main()
