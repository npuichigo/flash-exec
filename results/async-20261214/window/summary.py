"""Compare complete, matched rounds of four Qwen3 implementations."""
import csv
import json
from math import isclose
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2] / "tools"))
from compare_serving import compare

CELLS = ("sender-sender", "direct-sender", "sender-raw", "direct-raw")


def read():
    records = {}
    versions = {}
    for order in ("a", "b"):
        for cell in CELLS:
            window, ops = cell.split("-")
            name = f"{cell}.{order}"
            report = json.loads((ROOT / "reports" / f"{name}.json").read_text())
            version = report["version"]
            if (report["engine"] != "flash" or report["window"] != window
                    or versions.setdefault(window, version) != version
                    or report["depth"] != 2 or report["clients"] != 64 or report["poll_us"] != 0
                    or report["settings"] != dict(FLASH_BACKEND="custom", FLASH_OPS=ops, FLASH_MMA="0",
                                                  FLASH_ATTENTION="flashinfer", FLASH_GRAPHS="1",
                                                  FLASH_KV_TOKENS="131072", FLASH_FAST="1")
                    or report["repeat"] != 16 or len(report["runs"]) != 16):
                raise ValueError(f"wrong setup in {name}")
            for run in report["runs"]:
                if (run["requests"] != 1319 or not isclose(run["correct_s"], run["strict_hits"] / run["seconds"])
                        or not isclose(run["output_tokens_s"], run["output_tokens"] / run["seconds"])):
                    raise ValueError(f"invalid pass in {name}")
            records[name] = report
    if len(set(versions.values())) != 2 or len(list(compare(records.items()))) != 8:
        raise ValueError("expected two builds, two operator paths and two orders")
    return {key: [r for order in ("a", "b") for r in records[key + "." + order]["runs"]]
            for key in CELLS}


def relative_cost(left, right):
    # A full rotation visits all four positions. Resample whole rotations
    # within each process, pairing all variants on the same round indices.
    def blocks(rows):
        return [(sum(r["seconds"] for r in rows[i:i+4]), sum(r["output_tokens"] for r in rows[i:i+4]))
                for i in range(0, len(rows), 4)]

    a, b = blocks(left), blocks(right)

    def pct(draw):
        def cost(row):
            return sum(row[i][0] for i in draw) / sum(row[i][1] for i in draw)
        return 100 * (cost(a) / cost(b) - 1)

    rng = Random(527)
    samples = sorted(pct(rng.choices(range(4), k=4) + rng.choices(range(4, 8), k=4))
                     for _ in range(10000))
    return pct(range(8)), samples[250], samples[-251]


def main():
    data = read()
    baseline = data["sender-sender"]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["window", "operators", "passes", "min_correct", "max_correct", "correct_s",
                     "output_tokens_s", "ms_per_64", "sender_cost_pct", "lower_pct", "upper_pct"])
    for cell, runs in data.items():
        sec = sum(r["seconds"] for r in runs)
        tokens = sum(r["output_tokens"] for r in runs)
        hits = [r["strict_hits"] for r in runs]
        cost = relative_cost(baseline, runs) if cell != "sender-sender" else ("", "", "")
        values = (sum(hits) / sec, tokens / sec, 64000 * sec / tokens, *cost)
        writer.writerow([*cell.split("-"), len(hits), min(hits), max(hits),
                         *(round(v, 5) if isinstance(v, float) else v for v in values)])


if __name__ == "__main__":
    main()
