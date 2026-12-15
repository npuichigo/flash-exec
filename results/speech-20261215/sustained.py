"""Audit and report longer closed-loop Qwen3-TTS sweeps at 32 and 64 clients."""

import argparse
import gzip
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from high_load import aggregate, quality
from load_records import (
    HERE,
    check_batches,
    levels,
    pack,
    pack_batches,
    read_rows,
    warm_completions,
)
from load_report import statistics

DATA = HERE / "sustained"
PLAN = {"clients": (32, 64), "attempts": 768}
PROFILES = {
    "flash": "Flash Exec · separate prompts",
    "mixed": "Flash Exec · mixed prompts",
    "vllm": "vLLM-Omni · fused",
    "first": "vLLM-Omni · first audio",
    "mps": "vLLM-Omni · two stages with MPS",
    "sglang": "SGLang-Omni · CuTeDSL",
    "seeded": "Separate · fixed seeds",
    "seeded-mixed": "Mixed · fixed seeds",
}


def passes(name):
    return (1, 2) if name.startswith("seeded") else (1, 2, 3)


def settings(name):
    if name.startswith("seeded"):
        # These runs predate the loopback log's mix_prompts field.
        # The server launch command selected the policy in each pass.
        return {"schedule": "overlap", "replay_streams": 2}
    if name in ("flash", "mixed"):
        return {
            "schedule": "overlap",
            "replay_streams": 2,
            "mix_prompts": name == "mixed",
        }
    return None


def traces(root, name, run):
    stem = f"{name}-{run}"
    return root / f"{stem}.csv.gz", root / f"{stem}-batches.csv.gz"


def load(root, name, run):
    requests, batches = traces(root, name, run)
    groups = dict(levels(read_rows(requests), False, **PLAN))
    stats = None
    if config := settings(name):
        stats = dict(check_batches(batches, groups, False, 64, configuration=config))
    return requests, groups, stats


def export(source, root, name, run):
    if run not in passes(name):
        raise ValueError("unexpected pass number")
    root.mkdir(parents=True, exist_ok=True)
    requests, batches = traces(root, name, run)
    with TemporaryDirectory() as tmp:
        raw = Path(tmp) / "requests.csv"
        groups = pack(
            source / "checked.jsonl",
            raw,
            False,
            name in ("vllm", "first", "mps"),
            seeded=name.startswith("seeded"),
            **PLAN,
        )
        # Keep lossless, inspectable CSVs without storing the audio or
        # repeating common text and timing fields uncompressed.
        requests.write_bytes(gzip.compress(raw.read_bytes(), mtime=0))
        if config := settings(name):
            raw = Path(tmp) / "batches.csv"
            pack_batches(
                Path(f"{source}.server"),
                groups,
                warm_completions(source / "warmup.jsonl"),
                raw,
                False,
                configuration=config,
            )
            batches.write_bytes(gzip.compress(raw.read_bytes(), mtime=0))
    load(root, name, run)


def study(root=DATA):
    return {name: [load(root, name, run) for run in passes(name)] for name in PROFILES}


def before_cap(runs, clients):
    """Exclude responses at the frame limit while keeping all elapsed time."""
    count = 0
    rates = []
    replies = []
    for _, groups, _ in runs:
        rows = groups[clients]
        wall = statistics(rows)["wall_s"]
        ok = [r for r in rows if "error" not in r and r["seconds"] < 20.48]
        count += len(ok)
        rates.append(sum(r["seconds"] for r in ok) / wall)
        replies.append(len(ok) / wall)
    return count, median(rates), median(replies)


def capped_table(data):
    yield "## Same duration cutoff on all servers"
    yield ""
    yield "Count only HTTP successes shorter than 20.48 seconds. Elapsed time"
    yield "still includes all attempts. Compare these values with the tables"
    yield "above to see how different responses at the frame limit affect rates."
    yield ""
    yield "| Clients | Profile | Below cap | Replies/s | Audio s/s |"
    yield "| ---: | --- | ---: | ---: | ---: |"
    for c in PLAN["clients"]:
        for name, runs in data.items():
            count, audio, rate = before_cap(runs, c)
            yield (
                f"| {c} | {PROFILES[name]} | {count:,}/{PLAN['attempts'] * len(runs):,} | "
                f"{rate:.2f} | {audio:.2f} |"
            )
    yield ""


def report(data):
    lines = [
        "# Longer Qwen3-TTS runs",
        "",
        "[Study and reproduction](../sustained.md) · [Rebuild](../sustained.py)",
        "",
        "Each pass has 768 measured requests per load. Unseeded comparisons",
        "use three passes per profile. The separate fixed-seed comparison uses",
        "two passes per policy. Counts include all passes. Rates and latencies",
        "are medians of pass statistics. Latencies are in milliseconds.",
        "",
        "First is median time to the first PCM bytes. Start is median gap-free",
        "start. Audible adds leading silence to gap-free start per request. Full",
        "is the median time to receive a complete response. Gaps counts replies",
        "where playback at first PCM would have stalled.",
        "",
    ]
    for count in PLAN["clients"]:
        lines += [
            f"## {count} clients",
            "",
            "| Profile | Complete | Req/s | Audio s/s | First | Start | p95 start | Audible | Full | Gaps |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, runs in data.items():
            s = dict(aggregate(runs))[count]
            lines.append(
                f"| {PROFILES[name]} | {s['completed']:,}/{s['attempts']:,} | "
                f"{s['requests_s']:.2f} | {s['audio_s_per_s']:.2f} | "
                f"{s['median_first_ms']:.2f} | {s['median_continuous_ms']:.2f} | "
                f"{s['p95_continuous_ms']:.2f} | {s['audible']:.2f} | "
                f"{s['median_wall_ms']:.1f} | {s['stalls']:,} |"
            )
        lines.append("")
    lines.extend(
        [
            *capped_table(data),
            "## Per-pass records",
            "",
            "Follow a request or batch link to download a gzip-compressed CSV.",
            "The request logs include chunk arrival times and byte counts,",
            "audio digests, transcripts and failure classes. The batch logs show",
            "the policy, slot and counts for every Flash Exec completion.",
            "The maximum batch widths are per Talker and codec launch.",
            "",
        ]
    )
    for name, runs in data.items():
        errors = Counter(
            r["error"]
            for _, groups, _ in runs
            for rows in groups.values()
            for r in rows
            if "error" in r
        )
        lines.extend([f"### {PROFILES[name]}", "", quality(runs), ""])
        if errors:
            lines += [
                "Errors included "
                + ", ".join(f"{v} {k}" for k, v in sorted(errors.items()))
                + ".",
                "",
            ]
        lines.extend(
            [
                "| Logs | Clients | Complete | Req/s | Audio s/s | First | p95 first | Start | p95 start | Full | Max widths |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for i, (path, groups, stats) in enumerate(runs, start=1):
            link = f"[Requests {i}]({path.name})"
            if stats:
                link += f" · [Batches]({name}-{i}-batches.csv.gz)"
            for count, rows in groups.items():
                s = statistics(rows)
                peaks = "–"
                if stats:
                    peaks = " / ".join(
                        str(max(r[stage + "_peak"] for r in stats[count]))
                        for stage in ("talker", "codec")
                    )
                lines.append(
                    f"| {link} | {count} | {s['completed']} | {s['requests_s']:.2f} | "
                    f"{s['audio_s_per_s']:.2f} | {s['median_first_ms']:.2f} | "
                    f"{s['p95_first_ms']:.2f} | {s['median_continuous_ms']:.2f} | "
                    f"{s['p95_continuous_ms']:.2f} | {s['median_wall_ms']:.1f} | {peaks} |"
                )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--extract", type=Path, help="client directory with checked.jsonl")
    parser.add_argument("--directory", type=Path, default=DATA)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--pass-number", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.extract:
        if not args.profile or not args.pass_number:
            parser.error("supply --profile and --pass-number with --extract")
        export(args.extract, args.directory, args.profile, args.pass_number)
        return
    if args.profile or args.pass_number:
        parser.error("--profile and --pass-number need --extract")
    result = report(study(args.directory))
    path = args.directory / "README.md"
    if args.check:
        if path.read_text() != result:
            raise SystemExit(f"out of date {path}")
    else:
        path.write_text(result)


if __name__ == "__main__":
    main()
