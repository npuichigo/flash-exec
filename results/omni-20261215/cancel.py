"""Replay the same captured graphs with two versions of the native adapter."""

import argparse
import ctypes as ct
import json
from pathlib import Path
from time import perf_counter, thread_time

import soundfile as sf
from PIL import Image
from qwen25_omni import Model


def trial(session, size, policy, submit):
    # Both versions have the same C ABI. Use the exact same streams,
    # addresses, prompt and sampling draws for both halves of each pair.
    session._run = submit
    text, audio = [], []
    start = perf_counter()
    cpu = thread_time()
    try:
        session.run(text.append, audio.append)
    except RuntimeError as error:
        if "speech limit" not in str(error):
            raise
    else:
        raise ValueError("expected speech to exhaust the budget")
    elapsed = 1000 * (perf_counter() - start)
    thread_ms = 1000 * (thread_time() - cpu)
    # The native error path drains submitted work before returning.
    steps = session.windows[size].index.item()
    if audio:
        raise ValueError("received audio from an unfinished window")
    return {
        "first_window": size,
        "policy": policy,
        "elapsed_ms": elapsed,
        "thread_ms": thread_ms,
        "steps": steps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--question", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True, help="_pipeline.so from eacdf2b")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    question, rate = sf.read(args.question, dtype="float32")
    if question.ndim != 1 or rate != 16000:
        parser.error("use the same mono 16 kHz question as the main comparison")
    model = Model(args.model)
    prompt = model.prompt(image=Image.new("RGB", (224, 224), "blue"), audio=question)
    rows = []
    for size in (48, 24):
        session = model.capture(prompt, capacity=256, code_limit=size + 2, first_window=size)
        current = session._run
        previous = ct.CDLL(str(args.previous.resolve())).flash_omni
        previous.argtypes, previous.restype = current.argtypes, current.restype
        modes = [("queued", previous), ("await", current)]
        for turn in range(7):
            for policy, fn in modes if turn % 2 == 0 else modes[::-1]:
                result = trial(session, size, policy, fn)
                if turn:
                    rows.append({"round": turn, **result})
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
