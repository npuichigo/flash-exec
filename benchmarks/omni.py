"""Compare three schedules on a single set of captured Qwen2.5-Omni graphs."""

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
from PIL import Image
from qwen25_omni import Model

SCHEDULES = ("serial", "text-first", "overlap")


def trial(model, session, prompt, schedule):
    ids, audio, arrivals = [], [], []

    def accept(pcm):
        arrivals.append(perf_counter())
        audio.append(pcm)

    start = perf_counter()
    session.prepare(prompt)
    prepared = perf_counter()
    cpu = thread_time()
    timing = session.run(ids.append, accept, schedule=schedule)
    cpu_ms = 1000 * (thread_time() - cpu)
    elapsed_ms = 1000 * (perf_counter() - start)
    samples = np.concatenate(audio)
    codes = session.talker.codes[: timing["speech_codes"]].cpu().numpy()
    if (
        not np.isfinite(samples).all()
        or not 0.001 < np.abs(samples).max() <= 1
        or samples.size != 480 * codes.size
    ):
        raise ValueError("invalid waveform")
    return {
        "schedule": schedule,
        "text": model.decode(ids),
        "code_digest": sha256(codes.tobytes()).hexdigest(),
        "prepare_ms": 1000 * (prepared - start),
        "request_ms": elapsed_ms,
        "thread_ms": cpu_ms,
        "replay": timing,
        "deliveries": [[1000 * (t - prepared), a.size] for t, a in zip(arrivals, audio)],
    }, samples


def transcribe(snapshot, records, waves):
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly

    verifier = WhisperModel(
        str(snapshot), device="cpu", compute_type="float32", cpu_threads=6, local_files_only=True
    )
    for row, wave in zip(records, waves):
        parts, _ = verifier.transcribe(resample_poly(wave, 2, 3), language="en", beam_size=3)
        row["transcript"] = " ".join(part.text.strip() for part in parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--question", type=Path, required=True, help="spoken color question, mono 16 kHz"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asr", type=Path, help="local faster-whisper-base.en snapshot")
    parser.add_argument("--audio-dir", type=Path, help="new directory for first-round WAV files")
    parser.add_argument("--blue-only", action="store_true", help="only run the blue image case")
    parser.add_argument("--rounds", type=int, default=6, help="six cover all schedule orders")
    parser.add_argument("--first-window", type=int, default=48)
    parser.add_argument("--window", type=int, default=96)
    parser.add_argument(
        "--profile", action="store_true", help="trace one blue round with Nsight Systems"
    )
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.audio_dir and args.audio_dir.exists():
        parser.error("choose a new directory for audio")
    question, rate = sf.read(args.question, dtype="float32")
    if question.ndim != 1 or rate != 16000:
        parser.error("supply a mono 16 kHz recording")
    model = Model(args.model)
    blue_only = args.profile or args.blue_only
    prompts = {
        color: model.prompt(image=Image.new("RGB", (224, 224), color), audio=question)
        for color in (("blue",) if blue_only else ("red", "blue"))
    }
    if not blue_only:
        prompts["paris"] = model.prompt(
            "What is the capital of France? Answer in one complete sentence."
        )
    settings = {
        "capacity": 256,
        "seed": 42,
        "first_window": args.first_window,
        "window": args.window,
    }
    session = model.capture(next(iter(prompts.values())), **settings)
    for prompt in prompts.values():
        trial(model, session, prompt, "overlap")
    rows, waves = [], []
    if args.profile:
        torch.cuda.cudart().cudaProfilerStart()
    orders = list(permutations(SCHEDULES))
    for turn in range(1 if args.profile else args.rounds):
        for name, prompt in prompts.items():
            for schedule in orders[turn % len(orders)]:
                if args.profile:
                    torch.cuda.nvtx.range_push(schedule)
                try:
                    row, wave = trial(model, session, prompt, schedule)
                finally:
                    if args.profile:
                        torch.cuda.nvtx.range_pop()
                rows.append({"round": turn + 1, "case": name, **row})
                if args.asr or (args.audio_dir and turn == 0):
                    waves.append(wave)
                print(turn + 1, name, schedule, round(row["replay"]["first_audio"]), flush=True)
    if args.profile:
        torch.cuda.cudart().cudaProfilerStop()
    if args.audio_dir:
        args.audio_dir.mkdir(parents=True)
        for row, wave in zip(rows, waves):
            if row["round"] == 1:
                name = f"{row['case']}-{row['schedule']}.wav"
                sf.write(args.audio_dir / name, wave, 24000, subtype="PCM_16")
    if args.asr:
        transcribe(args.asr, rows, waves)
    results = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "settings": settings,
        "question_digest": sha256(question.tobytes()).hexdigest(),
        "runs": rows,
    }
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
