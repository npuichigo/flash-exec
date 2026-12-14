"""Create a standalone comparison of simultaneous host and device events."""
import argparse
import json
from pathlib import Path

from summary import ROOT, WAITS, series


def render():
    traces = {}
    for us in WAITS:
        for depth in (1, 2):
            for name, frames, run in series(depth, us):
                traces[name] = dict(hits=run["strict_hits"], output=run["output_tokens"], frames=frames)
    data = json.dumps(traces, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return (ROOT / "view.html.in").read_text().replace("__TRACES__", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--out", type=Path, default=Path("readback.html"))
    args = parser.parse_args()
    args.out.write_text(render(), encoding="utf-8")
    print(args.out)
