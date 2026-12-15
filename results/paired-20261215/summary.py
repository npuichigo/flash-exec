"""Rebuild the paired attention comparisons from pass reports and question outcomes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verification import Case, PEERS, TRACES, main

ROOT = Path(__file__).resolve().parent

BEFORE = "3dea670a9aa0c59abf402c798b7c00bd8683af6bf9442e0141200a100650be6b"
PAIRED = "ad0679162af876817dc2706940c40c741d0c15cc1bfc7ded7b7c7c7d02ad6431"
CASES = {
    "prior": Case("Separate", BEFORE),
    "paired": Case("Paired", PAIRED, control="prior"),
    "earlier": Case("Separate · delay 4", BEFORE, delay=4),
    "delay": Case("Paired · delay 4", PAIRED, delay=4, control="earlier"),
    "short": Case("Paired · delay 4 · short", PAIRED, delay=4, control="delay", vocab=32768),
    **PEERS,
}
KERNELS = ("prior", "paired", "earlier", "delay")


def plan():
    for clients in (8, 32, 64):
        sglang = "sglang-5" if clients == 64 else "sglang-4"
        yield f"scale-{clients}", clients, None, (*KERNELS, "short", "vllm-4", sglang)
    for rate in TRACES:
        cases = ("paired", "delay", "vllm-4", "sglang-4") if rate in (25, 55) else KERNELS
        yield f"arrivals-{rate}", 64, rate, cases


if __name__ == "__main__":
    main(
        ROOT,
        plan,
        CASES,
        title="paired attention",
        axis="attention",
        caption="For each delay, compare paired against separate attention at the same load.",
        controls=("prior", "earlier"),
    )
