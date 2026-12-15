"""Synthesize a CustomVoice utterance into a mono 24 kHz WAV file."""

import argparse
import json
import tempfile
from pathlib import Path
from time import perf_counter

import soundfile as sf

from . import Model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument(
        "--model",
        type=Path,
        help="local snapshot (default downloads the pinned revision)",
    )
    parser.add_argument("--output", type=Path, default=Path("speech.wav"))
    parser.add_argument("--voice", default="Ryan")
    parser.add_argument("--language", default="English")
    parser.add_argument("--backend", choices=("torch", "cuda"), default="torch")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--capacity",
        type=int,
        default=96,
        help="text positions including control tokens",
    )
    parser.add_argument(
        "--limit", type=int, default=256, help="maximum number of 80 ms codec frames"
    )
    parser.add_argument("--first", type=int, default=1, help="frames per initial chunk")
    parser.add_argument(
        "--chunk", type=int, default=4, help="frames per subsequent chunk"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument(
        "--serial",
        action="store_true",
        help="generate all codes before rendering audio",
    )
    args = parser.parse_args()
    model = Model(args.model, device=args.device, backend=args.backend)
    session = model.capture(
        capacity=args.capacity,
        limit=args.limit,
        first=args.first,
        chunk=args.chunk,
        sample=not args.greedy,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        output = Path(temp) / "speech.wav"
        with sf.SoundFile(output, "w", 24000, 1, subtype="PCM_16") as audio:
            start = perf_counter()
            times = session.run(
                args.text,
                audio.write,
                voice=args.voice,
                language=args.language,
                seed=args.seed,
                overlap=not args.serial,
            )
            times["request_ms"] = 1000 * (perf_counter() - start)
            times["seconds"] = audio.frames / audio.samplerate
        output.replace(args.output)
    print(json.dumps(times, indent=2))


if __name__ == "__main__":
    main()
