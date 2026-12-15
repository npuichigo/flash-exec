"""Rebuild the concurrent Omni dependency and CUDA stream comparison."""

import argparse
from pathlib import Path

from load_records import HERE, pack, pack_batches, warm_completions
from waveform import LOADS, PASSES, aggregate, extract, measurements

DATA = HERE / "streams"
CUDA = HERE / "decode"
POLICIES = ("serial", "text-first", "overlap")
COUNTS = (1, 2, 3)
CASES = {f"{p}{n}": (p, n) for p in POLICIES for n in COUNTS}


def settings(case, *, cuda=False):
    policy, count = CASES[case]
    settings = {"schedule": policy, "replay_streams": count}
    if cuda:
        settings["decode_attention"] = "cuda"
    return settings


def export(source, target, case, run, *, cuda=False, configuration=None):
    """A single server log contains both the warmup and measured completions."""
    options = configuration or settings(case, cuda=cuda)
    warmup = source / "warmup.jsonl"
    warmed = warm_completions(warmup)
    if warmed != {n: n for n in LOADS}:
        raise ValueError("unexpected warmups")
    stem = f"{case}-{run}"
    target.mkdir(exist_ok=True, parents=True)
    records = target / f"{stem}.csv"
    groups = pack(
        source / "checked.jsonl", records, True, False, options["schedule"], clients=LOADS
    )
    pack_batches(
        Path(f"{source}.server"),
        groups,
        warmed,
        target / f"{stem}-batches.csv",
        True,
        configuration=options,
    )
    extract(Path(f"{source}.csv"), warmup, records)
    return dict(measurements(case, run, root=target, configuration=options))


def study(root=DATA, *, cuda=False):
    return {
        case: [
            dict(measurements(case, run, root=root, configuration=settings(case, cuda=cuda)))
            for run in PASSES
        ]
        for case in CASES
    }


def summary(data):
    for c in LOADS:
        yield f"## {c} clients"
        yield ""
        yield "| Schedule | Streams | Audio s/s | First text | Text done | First PCM | Gap-free | p95 | Full |"
        yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        for case, runs in data.items():
            p, n = CASES[case]
            a = aggregate(runs, c)
            yield (
                f"| {p} | {n} | {a['audio']:.2f} | {a['first_text']:.3f} | "
                f"{a['last_text']:.3f} | {a['first']:.2f} | {a['start']:.2f} | "
                f"{a['tail']:.2f} | {a['finish']:.2f} |"
            )
        yield ""


def report(data, *, cuda=False):
    note = "decode" if cuda else "streams"
    lines = [
        "# Concurrent schedules and CUDA streams" + (" with direct KV access" if cuda else ""),
        "",
        f"[Study and reproduction](../{note}.md) · [Rebuild](../streams.py)",
        "",
        "Each entry is the median of three passes with 24 responses each.",
        "All 1,944 measured responses passed both text and speech checks.",
        "Audio s/s includes the initial stagger and final drain. Latencies",
        "are request medians in seconds, except for p95 gap-free start.",
        "Text done measures the last text event at the client.",
        "",
        *summary(data),
        "## Individual passes",
        "",
        "Each server log reports the effective schedule and stream count",
        "for every completion. The batch CSVs retain those settings alongside",
        "the [stage counters](../load/README.md). The replay CSVs record code",
        "width, filled rows and captured lanes after removing warmups.",
        "",
        "Gap-free p95 is the 23rd ordered start in each group of 24 requests.",
        "Length is the mean duration of one reply. Wall is the elapsed time",
        "for the group. Events count delivered audio chunks. Positions count",
        "all code positions executed, including padding and repeated context.",
        "",
    ]
    for case, runs in data.items():
        p, n = CASES[case]
        lines.extend([f"### {p} · {n} {'stream' if n == 1 else 'streams'}", ""])
        for run, results in enumerate(runs, 1):
            name = f"{case}-{run}"
            lines += [
                f"Pass {run} · [Requests]({name}.csv) · [Batches]({name}-batches.csv) · [Replays]({name}-replays.csv)",
                "",
                "| Clients | Wall | Req/s | Audio s/s | First PCM | p95 | Full | Length | Events | Positions |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for c, a in results.items():
                lines.append(
                    f"| {c} | {a['wall']:.2f} | {a['rate']:.3f} | {a['audio']:.2f} | "
                    f"{a['first']:.2f} | {a['tail']:.2f} | {a['finish']:.2f} | {a['duration']:.2f} | "
                    f"{a['events']} | {a['positions']:,} |"
                )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument(
        "--extract", type=Path, help="client directory with .server and .csv siblings"
    )
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--pass-number", type=int, choices=PASSES)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--cuda", action="store_true", help="use the CUDA decode series")
    args = parser.parse_args()
    directory = args.directory or (CUDA if args.cuda else DATA)
    if args.extract:
        if args.case is None or args.pass_number is None:
            parser.error("supply --case and --pass-number with --extract")
        export(args.extract, directory, args.case, args.pass_number, cuda=args.cuda)
        return
    if args.case is not None or args.pass_number is not None:
        parser.error("--case and --pass-number require --extract")
    result = report(study(directory, cuda=args.cuda), cuda=args.cuda)
    target = directory / "README.md"
    if args.check:
        if result != target.read_text():
            raise SystemExit(f"out of date {target}")
    else:
        target.write_text(result)


if __name__ == "__main__":
    main()
