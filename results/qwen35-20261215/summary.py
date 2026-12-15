"""Verify the Qwen3.5 timing, engine settings and per-question grades."""

import argparse
import csv
import io
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from trials import Trials, require, write_or_check

FAMILY = "qwen3.5-0.8b"
VERSIONS = {
    "original": "336044a5dc0bdbcb88a2da780518a5e1757ea9173497e2a4d5e0ca057266b7bf",
    "parallel": "fe7f1dc3262272ddb7cff2e9145b5373354971ccb31d525072dc88c94f7308ca",
    "grouped": "5f60e7996934fb772c0bc79d00bfafa2be4294d0a3c8d14526823ff1e27eba8a",
    "fused": "8e5da179dead09b4ccee5224165a68eebdf2ad49fefbdacec8b01e063a949578",
    "sglang": "1.0.0",
    "vllm": "0.34.0",
}
LABELS = {
    "original": "Original",
    "parallel": "Parallel convolution",
    "recheck": "Parallel, fresh process",
    "grouped": "Grouped prompt graphs",
    "reference": "Grouped, fresh process",
    "fused": "Fused decode",
    "ar2": "Autoregressive · 2 frames",
    "late1": "Late readback · 1 frame",
    "mtp1": "Early readback · 1 frame",
    "late2": "Late readback · 2 frames",
    "mtp2": "Early readback · 2 frames",
    "ahead2": "Launch ahead · 2 frames",
    "sglang-4": "SGLang · K=4",
    "sglang-5": "SGLang · K=5",
    "vllm-4": "vLLM · K=4",
}
POLICIES = ("ar2", "late1", "mtp1", "late2", "mtp2", "ahead2")
CONTROLS = {"parallel": "original", "grouped": "recheck", "fused": "reference"}


def settings(case, doc, *, ar):
    engine, _, length = case.partition("-")
    if not length:
        engine = "flash"
    build = engine
    if engine == "flash":
        build = "parallel" if case in POLICIES or case == "recheck" else case
        if case == "reference":
            build = "grouped"
    draft = int(length) if length else int(not ar and case != "ar2")
    require(
        doc["engine"] == engine
        and doc["version"] == VERSIONS[build]
        and doc["slots"] == 64
        and doc["context"] == 1020
        and doc["rows"] == 8192
        and doc["warmup_cap"] == doc["warmup_questions"] == 64
        and doc["draft_tokens"] == draft
        and doc["draft_vocab"] == 248320
        and doc["depth"] == (int(case[-1]) if case in POLICIES else 2)
        and not doc["disable_overlap"]
        and not doc["sampling"]
        and doc["dtype"] == "bfloat16",
        case,
    )
    if engine == "flash":
        mode = case[:-1] if case in POLICIES else "mtp"
        require(
            doc.get("verification") == (mode if draft else None)
            and doc["poll_us"] == 0
            and doc["settings"] == {},
            case,
        )


def changes(flags, clients, before, after, repeats):
    """Pair grades by question, process order and pass index."""
    gained = lost = 0
    for order in "ab":
        prefix = f"{FAMILY}/scale-{clients}/"
        for i in range(repeats):
            left = flags[f"{prefix}{before}.{order}", i][0]
            right = flags[f"{prefix}{after}.{order}", i][0]
            for a, b in zip(left, right, strict=True):
                gained += a != "+" and b == "+"
                lost += a == "+" and b != "+"
    return gained, lost


def collect():
    for suite, folder, repeats in (
        ("engine", ".", 3),
        ("schedule", "schedule", 3),
        ("ar", "ar", 2),
    ):
        study = Trials(ROOT / folder)
        flags = study.flags.copy()

        check = partial(settings, ar=suite == "ar")

        for clients in (8, 32, 64):
            if suite == "engine":
                peers = ("vllm-4", "sglang-5" if clients == 64 else "sglang-4")
                cases = ("original", "parallel", "recheck", "grouped", "reference", "fused", *peers)
            elif suite == "schedule":
                cases = POLICIES
            else:
                cases = ("reference", "fused")
            entries = study.series(FAMILY, clients, cases, check, repeats=repeats)
            for case, stats in entries.items():
                control = CONTROLS.get(case)
                if suite == "schedule" and case != "ar2":
                    control = "ar2"
                counts = changes(flags, clients, control, case, repeats) if control else ("", "")
                yield {
                    "suite": suite,
                    "clients": clients,
                    "case": case,
                    "label": LABELS[case],
                    "passes": 2 * repeats,
                    "score": stats["score"],
                    "correct_s": stats["correct"],
                    "output_tokens_s": stats["tokens"],
                    "first_p95_ms": stats["first"],
                    "gap_p95_ms": stats["gap"],
                    "min_correct_s": stats["min_rate"],
                    "max_correct_s": stats["max_rate"],
                    "control": control or "",
                    "gained": counts[0],
                    "lost": counts[1],
                }
        study.finish()


def csv_output(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})
    return output.getvalue()


def tables(rows):
    yield "# Qwen3.5-0.8B on GSM8K"
    yield ""
    yield "See [the method and run order](README.md#method) before comparing rows."
    yield "Pooled rates include all 1,319 questions in each pass. The range gives"
    yield "the slowest and fastest single-pass rates. Both p95 columns show the"
    yield "median of per-pass percentiles in milliseconds. Hits are per pass."
    for suite, title in (
        ("engine", "Engines and CUDA changes"),
        ("schedule", "Verification schedules"),
        ("ar", "Decode fusion with MTP disabled"),
    ):
        yield ""
        yield "## " + title
        yield ""
        yield ("Four" if suite == "ar" else "Six") + " full passes per row."
        yield ""
        yield "| Clients | Case | Correct/s | Range | Tokens/s | First p95 | Gap p95 | Hits |"
        yield "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
        for r in rows:
            if r["suite"] != suite:
                continue
            yield (
                "| {clients} | {label} | {correct_s:.2f} | {min_correct_s:.2f}–{max_correct_s:.2f} "
                "| {output_tokens_s:,.0f} | {first_p95_ms:.2f} | {gap_p95_ms:.2f} | {score} |"
            ).format(**r)
    yield ""
    yield "## Paired changes"
    yield ""
    yield "A gain is a previously incorrect answer that becomes correct. A loss is the reverse."
    yield "Counts include all passes, paired by process order, pass and question. Each CUDA"
    yield "change uses a new run of the preceding build. Each schedule uses the same"
    yield "autoregressive control at that load."
    yield ""
    yield "| Clients | Case | Control | Correct/s change | Gained | Lost |"
    yield "| ---: | --- | --- | ---: | ---: | ---: |"
    indexed = {(r["suite"], r["clients"], r["case"]): r for r in rows}
    for r in rows:
        if not r["control"]:
            continue
        reference = indexed[r["suite"], r["clients"], r["control"]]
        change = r["correct_s"] / reference["correct_s"] - 1
        label = r["label"] + (" · AR" if r["suite"] == "ar" else "")
        yield (
            f"| {r['clients']} | {label} | {reference['label']} | {change:+.1%} "
            f"| {r['gained']:,} | {r['lost']:,} |"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="refresh the CSV and Markdown tables")
    mode.add_argument("--check", action="store_true", help="verify the CSV and Markdown tables")
    args = parser.parse_args()
    rows = list(collect())
    text = csv_output(rows)
    if args.check or args.write:
        write_or_check(ROOT / "summary.csv", text.splitlines(), args.check)
        write_or_check(ROOT / "tables.md", tables(rows), args.check)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
