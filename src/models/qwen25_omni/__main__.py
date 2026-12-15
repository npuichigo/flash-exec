"""Stream one multimodal reply to the terminal and a 24 kHz WAV file."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import soundfile as sf
import torch
from PIL import Image
from scipy.signal import resample_poly
from transformers import TextStreamer

from . import Model
from .projection import PROJECTIONS
from .runtime import DIFFUSION, SCHEDULES
from .vocoder import ACTIVATIONS


def read_audio(path):
    data, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    return mono if rate == 16000 else resample_poly(mono, rate, 16000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, help="local snapshot (default downloads Qwen2.5-Omni-3B)"
    )
    parser.add_argument("--text", help="user prompt")
    parser.add_argument("--image", type=Path, help="image to include in the prompt")
    parser.add_argument("--audio", type=Path, help="audio to include in the prompt")
    parser.add_argument("--output", type=Path, default=Path("answer.wav"))
    parser.add_argument("--speaker", choices=["Chelsie", "Ethan"], default="Chelsie")
    parser.add_argument("--schedule", choices=SCHEDULES, default="overlap")
    parser.add_argument("--diffusion", choices=DIFFUSION, default="step")
    parser.add_argument("--dit-projection", choices=PROJECTIONS, default="fp32")
    parser.add_argument("--vocoder-activation", choices=ACTIVATIONS, default="torch")
    parser.add_argument(
        "--first-window", type=int, default=48, help="speech codes in the first window"
    )
    parser.add_argument(
        "--window", type=int, default=96, help="speech codes per subsequent window"
    )
    parser.add_argument("--text-limit", type=int, default=128)
    parser.add_argument("--code-limit", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not any((args.text, args.image, args.audio)):
        parser.error("pass --text, --image or --audio")
    if args.output.exists():
        parser.error("choose an unused output path")
    image = None
    if args.image:
        with Image.open(args.image) as src:
            image = src.convert("RGB")
    audio = read_audio(args.audio) if args.audio else None

    start = perf_counter()
    model = Model(
        args.model,
        dit_projection=args.dit_projection,
        vocoder_activation=args.vocoder_activation,
    )
    loaded = perf_counter()
    inputs = model.prompt(args.text, image=image, audio=audio)
    session = model.capture(
        inputs,
        speaker=args.speaker,
        seed=args.seed,
        first_window=args.first_window,
        window=args.window,
        diffusion=args.diffusion,
        text_limit=args.text_limit,
        code_limit=args.code_limit,
    )
    captured = perf_counter()
    display = TextStreamer(model.processor.tokenizer, skip_special_tokens=True)
    with sf.SoundFile(args.output, mode="x", samplerate=24000, channels=1, format="WAV") as wav:
        stats = session.run(
            lambda token: display.put(torch.tensor([token])),
            wav.write,
            schedule=args.schedule,
        )
    display.end()
    print(args.output)
    print(
        json.dumps(
            {
                "load_ms": 1000 * (loaded - start),
                "prepare_ms": 1000 * (captured - loaded),
                "replay": stats,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
