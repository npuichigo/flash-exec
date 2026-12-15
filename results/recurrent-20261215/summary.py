"""Rebuild recurrent update, scheduling and peer calibration tables."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verification import Case, PEERS, TRACES, main

ROOT = Path(__file__).resolve().parent

BEFORE = "96a18713bf13083264e84b60aa8843abc535b1620625886767059c0d55485ce3"
DELTA = "961c9f6a6008159b282480c8ad79616104bad32427a1da8309c57898cf4505d2"
CASES = {
    "base": Case("Matrix write", BEFORE),
    "delta": Case("Compact", DELTA, control="base"),
    "earlier": Case("Matrix write · delay 4", BEFORE, delay=4),
    "delay": Case("Compact · delay 4", DELTA, delay=4, control="earlier"),
    "short": Case("Compact · delay 4 · short", DELTA, delay=4, control="delay", vocab=32768),
    "late": Case("Read after draft · delay 4", DELTA, delay=4, control="delay", policy="late"),
    "ahead": Case("Launch ahead · delay 4", DELTA, delay=4, control="delay", policy="ahead"),
    **PEERS,
    "vllm-jit4": Case("vLLM · CUDA 13 JIT", "0.34.0", draft=4, control="vllm-4"),
    "vllm-full4": Case(
        "vLLM · CUDA 13 JIT · full graphs",
        "0.34.0",
        draft=4,
        graph={"compilation_config": {"cudagraph_mode": "FULL"}},
        control="vllm-jit4",
    ),
    "sglang-mixed5": Case(
        "SGLang · mixed chunks",
        "1.0.0",
        draft=5,
        graph={"enable_mixed_chunk": True},
        control="sglang-5",
    ),
}
KERNELS = ("base", "delta", "earlier", "delay")
POLICIES = ("late", "ahead", "short")


def plan():
    for clients in (8, 32, 64):
        peer = "sglang-5" if clients == 64 else "sglang-4"
        yield f"scale-{clients}", clients, None, (*KERNELS, *POLICIES, "vllm-4", peer)
    for rate in TRACES:
        if rate in (25, 55):
            cases = ("delta", "delay", "vllm-4", "sglang-4")
        else:
            cases = (*KERNELS, *POLICIES) if rate == 130 else (*KERNELS, "short")
        yield f"arrivals-{rate}", 64, rate, cases
    yield (
        "peers-64",
        64,
        None,
        ("delta", "delay", "vllm-4", "vllm-jit4", "vllm-full4", "sglang-5", "sglang-mixed5"),
    )


if __name__ == "__main__":
    main(
        ROOT,
        plan,
        CASES,
        title="recurrent update",
        axis="the recurrent update",
        caption="Compare compact updates and matrix writes at the same load and prompt delay.",
        controls=("base", "earlier"),
    )
