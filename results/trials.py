"""Common checks for paired GSM8K process orders and per-question outcomes."""

import json
import math
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent / "serving-20261214"))
from summary import check_suite, outcomes, require


class Trials:
    def __init__(self, root):
        self.root = root
        self.flags = outcomes(root, include_times=True)
        self.files = set((root / "reports").rglob("*.json"))

    def series(self, family, clients, variants, check, *, repeats=3):
        pairs = self.pairs(f"{family}/scale-{clients}", variants, check, repeats=repeats)
        return {
            key: aggregate([run for doc, _ in entries for run in doc["runs"]])
            for key, entries in pairs.items()
        }

    def pairs(self, suite, variants, check, *, repeats=3, arrival_rate=None, orders=("a", "b")):
        """Return the requested process orders with each pass's grades and delivery count."""
        reports = []
        rows = {}
        for variant in variants:
            collected = []
            for order in orders:
                name = f"{suite}/{variant}.{order}"
                path = self.root / "reports" / f"{name}.json"
                doc = json.loads(path.read_text())
                self.files.remove(path)
                reports.append((name, doc))
                require(
                    doc["warmup"] == 2
                    and doc["repeat"] == repeats
                    and doc["seed"] == 1493
                    and doc.get("arrival_rate") == arrival_rate
                    and doc.get("policies") == (["arrivals"] * repeats if arrival_rate else None),
                    name,
                )
                check(variant, doc)
                outcomes = []
                for i, run in enumerate(doc["runs"]):
                    flags, stamps = self.flags.pop((name, i))
                    require(
                        run["requests"] == 1319
                        and flags.count("+") == run["strict_hits"]
                        and flags.count(".") == 1319 - run["strict_answers"]
                        and 1319 <= stamps <= run["output_tokens"]
                        and math.isclose(run["correct_s"] * run["seconds"], run["strict_hits"])
                        and math.isclose(
                            run["output_tokens_s"] * run["seconds"], run["output_tokens"]
                        ),
                        (name, i),
                    )
                    outcomes.append((flags, stamps))
                collected.append((doc, outcomes))
            rows[variant] = collected
        check_suite(reports)
        return rows

    def finish(self):
        require(not self.files and not self.flags, "unused reports or outcomes")


def aggregate(runs):
    seconds = sum(r["seconds"] for r in runs)
    scores = [r["strict_hits"] for r in runs]
    return {
        "score": span(scores),
        "correct": sum(scores) / seconds,
        "tokens": sum(r["output_tokens"] for r in runs) / seconds,
        "first": median(r["ttft_p95_ms"] for r in runs),
        "gap": median(r["itl_p95_ms"] for r in runs),
        "min_rate": min(r["correct_s"] for r in runs),
        "max_rate": max(r["correct_s"] for r in runs),
    }


def span(items):
    lo, hi = min(items), max(items)
    return str(lo) if lo == hi else f"{lo}–{hi}"


def write_or_check(path, lines, check):
    text = "\n".join(lines).rstrip() + "\n"
    if check:
        if path.read_text() != text:
            raise SystemExit(f"out of date: {path}")
    else:
        path.write_text(text)
