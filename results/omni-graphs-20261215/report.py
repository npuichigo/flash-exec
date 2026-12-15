"""Print medians in milliseconds from a run of benchmarks/omni_diffusion.py."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median

MODES = ("step", "window", "conditional")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, nargs="?", default=Path(__file__).with_name("runs.json")
    )
    rows = json.loads(parser.parse_args().path.read_text())["runs"]
    rounds = range(1, max(row["round"] for row in rows) + 1)
    observed = Counter((r["round"], r["diffusion"], r["case"]) for r in rows)
    if observed != Counter(product(rounds, MODES, ("budget", "complete"))):
        raise ValueError("expected a budget and a complete request per mode and round")
    complete = [r for r in rows if r["case"] == "complete"]
    for r in complete:
        if r["first_window_steps"] != 9 or "blue" not in r["text"].lower():
            raise ValueError("unexpected answer or step count")
        if "transcript" in r and "blue" not in r["transcript"].lower():
            raise ValueError("missing color in transcript")
    print(
        f"Replies {len(complete)}, distinct code sequences {len({r['code_digest'] for r in complete})}"
    )
    print("| Graph | First audio | Complete | Thread CPU | Budget error | Steps before stop |")
    print("| --- | ---: | ---: | ---: | ---: | --- |")
    for mode in MODES:
        good = [r for r in complete if r["diffusion"] == mode]
        short = [r for r in rows if r["diffusion"] == mode and r["case"] == "budget"]
        counts = Counter(r["first_window_steps"] for r in short)
        steps = ", ".join(f"{k} × {v}" for k, v in sorted(counts.items()))
        first = median(r["replay"]["first_audio"] for r in good)
        total = median(r["elapsed_ms"] for r in good)
        cpu = median(r["thread_ms"] for r in good)
        stopped = median(r["elapsed_ms"] for r in short)
        print(f"| {mode} | {first:.1f} | {total:,.1f} | {cpu:.1f} | {stopped:.1f} | {steps} |")


if __name__ == "__main__":
    main()
