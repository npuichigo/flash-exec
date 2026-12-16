"""Compare Qwen3.5 replies at matched decoding widths without exposing text."""

import argparse
import csv
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from trials import Trials, require

SUITE = "qwen3.5-0.8b/scale-64"
CASES = ("base", "reject", "ar", "reject-ordinary", "ar-double", "paired64",
         "reject64", "ordinary64", "ar-64", "ar-128")
PAIRS = (
    ("ar", "base"),
    ("base", "reject"),
    ("ar-64", "ar-128"),
    ("ar-128", "ordinary64"),
    ("ordinary64", "paired64"),
    ("paired64", "reject64"),
    ("ar", "ar-64"),
    ("base", "paired64"),
    ("ar", "ar-double"),
    ("ar-double", "reject-ordinary"),
    ("reject-ordinary", "reject"),
)


def check(case, doc):
    mtp = not case.startswith("ar")
    require(doc["model"] == "weights" and doc["engine_defaults"] and not doc["settings"]
            and doc["qwen35"] and doc["clients"] == 64 and doc["sampling"] == {}
            and doc["draft_tokens"] == int(mtp) and doc["draft_vocab"] == 248320
            and doc.get("verification") == ("mtp" if mtp else None)
            and not doc["prefix_cache"] and not doc["disable_overlap"]
            and (doc["context"], doc["rows"], doc["slots"], doc["depth"]) == (2048, 8192, 128, 2)
            and doc["warmup_questions"] == 128 and doc["warmup_cap"] == 64
            and doc["host_cpu"][0]["allowed_cpus"] == 12, case)


def read_passes():
    trials = Trials(ROOT)
    pairs = trials.pairs(SUITE, CASES, check, repeats=1)
    trials.finish()
    reports = {}
    versions = set()
    for case, ((a, ga), (b, gb)) in pairs.items():
        version = a["version"]
        require(version == b["version"] and (version in versions) == (case == "ar"), case)
        versions.add(version)
        require(a["runs"][0]["completion_sha256"] == b["runs"][0]["completion_sha256"]
                and ga[0][0] == gb[0][0], case)
        reports[case] = (a["runs"][0], ga[0][0])
    require(pairs["ar"][0][0]["version"] == pairs["base"][0][0]["version"], "AR build")
    return reports


def groups_from_ids(directory, reports):
    import numpy as np

    # Within a question, number distinct complete replies in first-seen order.
    # The IDs of two different questions cannot be compared.
    seen = [{} for _ in range(1319)]
    groups = {}
    for case in CASES:
        for order in "ab":
            with np.load(directory / SUITE / f"{case}.{order}.npz", allow_pickle=False) as saved:
                ids = saved["ids0"]
                require(ids.shape == (1319, 512) and ids.dtype == np.int32, case)
                digest = hashlib.sha256(ids.tobytes()).hexdigest()
                require(digest == reports[case][0]["completion_sha256"], (case, order))
        groups[case] = "".join(str(d.setdefault(row.tobytes(), len(d)))
                               for d, row in zip(seen, ids, strict=True))
    return groups


def compare(reports, groups):
    require(list(groups) == list(CASES), "case order")
    for i, case in enumerate(CASES):
        require(len(groups[case]) == 1319 and set(groups[case]) <= set("0123456789"[:i + 1]), case)
    for left, right in PAIRS:
        (a, x), (b, y) = reports[left], reports[right]
        changed = gained = lost = 0
        for i, (p, q) in enumerate(zip(x, y, strict=True)):
            different = groups[left][i] != groups[right][i]
            require(different or p == q, (left, right, i))
            changed += different
            gained += q == "+" and p != "+"
            lost += p == "+" and q != "+"
        require((changed == 0) == (a["completion_sha256"] == b["completion_sha256"])
                and x.count("+") + gained - lost == y.count("+"), (left, right))
        yield dict(left=left, right=right, changed_replies=changed, gained=gained, lost=lost,
                   left_hits=x.count("+"), right_hits=y.count("+"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays", type=Path, help="verify groups against the raw reports directory")
    args = parser.parse_args()
    reports = read_passes()
    groups = dict(csv.reader((ROOT / "groups.tsv").read_text().splitlines(), delimiter="\t"))
    if args.arrays:
        require(groups == groups_from_ids(args.arrays, reports), "token groups")
    rows = list(compare(reports, groups))
    out = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)


if __name__ == "__main__":
    main()
