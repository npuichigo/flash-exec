"""Check bench-verify counters and report timings from the policy runs."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
MODES = ("ar", "mtp", "late", "ahead")
CASES = ("fixed1", "fixed8", "short1", "short8", "mixed")


def read(path, vocab):
    data = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            trial = int(row["round"]), row["case"], row["mode"]
            mode = row["mode"]
            fields = ("requests", "decode_rows", "accepted", "rejected", "tokens", "discarded")
            n, rows, accepted, rejected, tokens, discarded = (int(row[k]) for k in fields)
            first, end, release = (float(row[k]) for k in ("first_ms", "end_ms", "released_ms"))
            if (trial in data or row["join"] != "sender" or mode not in MODES
                    or int(row["draft_vocab"]) != (0 if mode == "ar" else vocab)
                    or n != (1 if row["case"].endswith("1") else 8)
                    or min(discarded, accepted, rejected) < 0 or tokens < n
                    or not 0 < first <= end <= release < float("inf")
                    or accepted + rejected != (0 if mode == "ar" else rows)
                    or n + rows + accepted != tokens + discarded):
                raise ValueError(f"{path}: inconsistent trial {trial}")
            data[trial] = row
    if len(data) != 32 * len(CASES) * len(MODES):
        raise ValueError(f"{path}: incomplete run")
    for case in CASES:
        for i in range(32):
            cells = [data[i, case, mode] for mode in MODES]
            if {int(r["position"]) for r in cells} != set(range(4)):
                raise ValueError(f"{path}: invalid order")
    return data


def summarize():
    outputs = defaultdict(set)
    print("draft   case    mode    first     end   reuse ms   IDs/s  steps accepted rejected discarded")
    for vocab in (248320, 32768):
        runs = [read(ROOT / f"policy-{vocab}-{k}.csv", vocab) for k in ("a", "b")]
        for case in CASES:
            for mode in MODES:
                rows = [run[i, case, mode] for run in runs for i in range(32)]
                for r in rows:
                    outputs[case, int(r["round"]) % 8].add((r["tokens"], r["hash"]))
                def mid(key):
                    return median(float(r[key]) for r in rows)
                rate = sum(int(r["tokens"]) for r in rows) * 1000 / sum(float(r["released_ms"]) for r in rows)
                print(f"{vocab:6} {case:7} {mode:5} {mid('first_ms'):7.3f} {mid('end_ms'):7.3f}"
                      f" {mid('released_ms'):8.3f} {rate:7.1f} {mid('decode_batches'):6g}"
                      f" {mid('accepted'):8g} {mid('rejected'):8g} {mid('discarded'):9g}")
    print("Input rotations with differing output fingerprints:", sum(len(s) > 1 for s in outputs.values()))


if __name__ == "__main__":
    summarize()
