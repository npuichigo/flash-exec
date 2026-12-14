"""Validate paired sender observations and render a standalone trace viewer."""
import argparse
import json
import math
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ordered(times):
    return all(math.isfinite(t) and t >= 0 for t in times) and all(
        a <= b for a, b in zip(times, times[1:]))


def validate(report):
    batch, outputs, steps = (report[k] for k in ("batch", "output", "steps"))
    require(batch == 8 and 2 <= outputs < 2048 and 1 <= steps <= 1000, "unexpected workload")
    policies = {"parallel": 1, "after_first": 1, "paced": 1,
                "blocks": min(5, steps), "whole": steps}
    require(report["runs"].keys() == policies.keys(), "expected the five --trace schedules")
    for name, size in policies.items():
        row, = report["runs"][name]
        total = row["total_ms"]
        tokens, saved = row["tokens_ms"], row["saved_ms"]
        require(row["sender_bytes"] > 0 and row["operation_bytes"] > 0, "missing object sizes")
        require(len(tokens) == len(saved) == batch, "missing text branch")
        require((row["text_done_ms"] is None) == (name == "parallel"), "wrong cleanup policy")
        for stamps, done in zip(tokens, saved):
            require(len(stamps) == outputs and ordered([*stamps, done, row["text_done_ms"]
                    if name != "parallel" else total, total]), "out-of-order text completion")
        chunks = row["chunks"]
        require(row["chunk"] == size and len(chunks) == math.ceil(steps / size), "wrong loop count")
        prev = 0
        for i, chunk in enumerate(chunks):
            submitted, completed = chunk["submitted"], chunk["completed"]
            require(ordered([prev, chunk["waiting"], submitted, completed, total]),
                    "out-of-order DiT submission")
            prev = completed
            target = 0 if name == "parallel" else 1
            if name in ("paced", "blocks"):
                target += i * size * (outputs - 1) // steps
            seen = chunk["observed"]
            require(chunk["required"] == target and target <= seen <= outputs, "wrong gate")
            if target:
                require(all(line[seen-1] <= submitted for line in tokens),
                        "chunk started before the slowest request reached its milestone")
            else:
                require(seen == 0 and submitted == chunk["waiting"], "unexpected gate")
        require(ordered([prev, row["image_ms"], total]), "incomplete image branch")


def render(reports, destination):
    for r in reports:
        validate(r)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(reports, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    destination.write_text(template.replace("<!--TRACE_DATA-->", payload), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path, help="output from paired.py --trace")
    parser.add_argument("-o", "--out", type=Path, help="HTML file, omit to just check the traces")
    args = parser.parse_args()
    data = []
    for path in args.traces:
        report = json.loads(path.read_text(encoding="utf-8"))
        validate(report)
        data.append(report)
        print(path, "verified", len(report["runs"]), "sender graphs")
    if args.out:
        render(data, args.out)
