"""Compare three diffusion graphs on successful and budget-limited speech."""

import argparse
import json
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from time import perf_counter, thread_time

import numpy as np
import soundfile as sf
import torch
import transformers
from omni import transcribe
from PIL import Image
from qwen25_omni import Model
from qwen25_omni.runtime import DIFFUSION

SETTINGS = {"capacity": 256, "code_limit": 512, "first_window": 48, "window": 96, "seed": 42}
BUDGET = SETTINGS["first_window"] + 2


def trial(model, session, budget):
    tokens, audio = [], []
    start = perf_counter()
    cpu = thread_time()
    try:
        timing = session.run(tokens.append, audio.append, speech_budget=budget)
    except RuntimeError as error:
        if budget is None or "speech limit" not in str(error):
            raise
        if audio:
            raise ValueError("received an incomplete audio window") from error
        timing = None
    else:
        if budget is not None:
            raise ValueError("expected the Talker to exhaust its speech budget")
    elapsed_ms = 1000 * (perf_counter() - start)
    thread_ms = 1000 * (thread_time() - cpu)
    # Read the device counter only after the pipeline drained, outside timing.
    steps = session.windows[SETTINGS["first_window"]].index.item()
    row = {
        "case": "budget" if budget else "complete",
        "elapsed_ms": elapsed_ms,
        "thread_ms": thread_ms,
        "first_window_steps": steps,
        "text": model.decode(tokens),
    }
    if timing is None:
        return row, None

    pcm = np.concatenate(audio)
    codes = session.talker.codes[: timing["speech_codes"]].cpu().numpy()
    if (
        pcm.size != codes.size * 480
        or not np.isfinite(pcm).all()
        or not 0.001 < np.abs(pcm).max() <= 1
    ):
        raise ValueError("invalid audio")
    row.update(
        replay=timing,
        code_digest=sha256(codes.tobytes()).hexdigest(),
        pcm_digest=sha256(pcm.tobytes()).hexdigest(),
    )
    return row, pcm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--question", type=Path, required=True, help="mono 16 kHz color question"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asr", type=Path, help="local faster-whisper-base.en snapshot")
    parser.add_argument("--audio-dir", type=Path, help="new directory for first-round WAVs")
    parser.add_argument("--rounds", type=int, default=12)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("use at least one round")
    if args.audio_dir:
        args.audio_dir.mkdir(parents=True)
    question, rate = sf.read(args.question, dtype="float32")
    if question.ndim != 1 or rate != 16000:
        parser.error("supply a mono 16 kHz recording")
    model = Model(args.model)
    prompt = model.prompt(image=Image.new("RGB", (224, 224), "blue"), audio=question)
    sessions = {mode: model.capture(prompt, diffusion=mode, **SETTINGS) for mode in DIFFUSION}
    orders = list(permutations(sessions))
    rows, waves = [], []
    for turn in range(-1, args.rounds):
        for budget in (BUDGET, None):
            for mode in orders[turn % len(orders)]:
                row, pcm = trial(model, sessions[mode], budget)
                print(turn + 1, mode, row["case"], round(row["elapsed_ms"]), flush=True)
                if turn < 0:
                    continue
                rows.append({"round": turn + 1, "diffusion": mode, **row})
                if pcm is not None:
                    if args.asr:
                        waves.append(pcm)
                    if args.audio_dir and turn == 0:
                        sf.write(args.audio_dir / f"{mode}.wav", pcm, 24000, subtype="PCM_16")

    if args.asr:
        transcribe(args.asr, [row for row in rows if "replay" in row], waves)
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "settings": SETTINGS,
        "budget": BUDGET,
        "question_digest": sha256(question.tobytes()).hexdigest(),
        "runs": rows,
    }
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
