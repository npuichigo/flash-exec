"""Generate the execution order for the two frame window implementations."""

import csv
import sys
from random import Random


def plan():
    policies = [
        (name, wait, "sender", 1, 1)
        for wait in (0, 50, 500)
        for name in ("one", "early", "late")
        if wait or name != "late"
    ]
    # Isolate readback placement and the cost of constructing the operator
    # sender. The last two cases disable graph replay for every step.
    policies.extend(
        [
            ("early", 50, "sender", 1, 0),
            ("early", 50, "raw", 1, 1),
            ("early", 50, "sender", 0, 1),
            ("early", 50, "raw", 0, 1),
        ]
    )
    for device, card in enumerate("ab"):
        for pair in range(2):
            rng = Random(1493 + 2 * device + pair)
            indices = list(range(len(policies)))
            rng.shuffle(indices)
            for flip in (0, 1):
                block = 2 * pair + flip + 1
                for position, i in enumerate(indices if not flip else reversed(indices)):
                    policy, wait, ops, graphs, copy = policies[i]
                    case = f"{policy}-{wait}"
                    if not graphs:
                        case += "-eager"
                    if ops == "raw":
                        case += "-raw"
                    if not copy:
                        case += "-same"
                    windows = ["sender", "fifo"]
                    if (i + pair + device + flip) % 2:
                        windows.reverse()
                    for offset, window in enumerate(windows):
                        yield dict(
                            card=card,
                            block=block,
                            position=2 * position + offset + 1,
                            case=case,
                            window=window,
                            depth=1 if policy == "one" else 2,
                            layers=6 if policy == "late" else 0,
                            poll_us=wait,
                            ops=ops,
                            graphs=graphs,
                            copy=copy,
                            path=f"qwen3-0.6b/{case}/{window}.{card}{block}.json",
                        )


if __name__ == "__main__":
    rows = list(plan())
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
