"""Time one request at a time over a persistent loopback connection."""

import argparse
import json
import wave
from contextlib import closing
from hashlib import sha256
from http.client import HTTPConnection
from pathlib import Path

from metrics import RATE

from workloads import TEXTS, check_recordings, mentions, omni, omni_request, tts


def tts_trials(connection, args):
    modes = ("overlap", "serial") if args.paired else (None,)
    for turn in range(-1, args.repeat):
        order = modes if turn % 2 == 0 else modes[::-1]
        for prompt in range(len(TEXTS)):
            for mode in order:
                stats, pcm = tts(connection, prompt, 42 + turn, mode, args.vllm)
                if turn >= 0:
                    name = f"{prompt}-{turn:02d}"
                    if mode:
                        name += "-" + mode
                    yield (
                        {
                            "id": name,
                            "round": turn + 1,
                            "prompt": prompt,
                            "schedule": mode,
                            **stats,
                        },
                        pcm,
                    )


def omni_trials(connection, args):
    import soundfile as sf

    info = sf.info(args.question)
    if info.format != "WAV" or info.samplerate != 16000 or info.channels != 1:
        raise ValueError("use a mono 16 kHz WAV for the color question")
    question = args.question.read_bytes()
    digest = sha256(question).hexdigest()
    connection.request("GET", "/v1/models")
    response = connection.getresponse()
    if response.status != 200:
        raise RuntimeError((response.status, response.read(512)))
    model = json.loads(response.read())["data"][0]["id"]
    for turn in range(-1, args.repeat):
        for case in ("paris", "blue") if turn < 0 else ("paris", "red", "blue"):
            stats, pcm = omni(connection, omni_request(model, case, question))
            if not mentions(stats["text"], case):
                raise ValueError(f"missing {case} in reply")
            if turn >= 0:
                yield (
                    {
                        "id": f"{case}-{turn:02d}",
                        "round": turn + 1,
                        "prompt": case,
                        "question_sha256": digest if case != "paris" else None,
                        **stats,
                    },
                    pcm,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    t = sub.add_parser("tts")
    o = sub.add_parser("omni")
    t.set_defaults(trials=tts_trials)
    o.set_defaults(trials=omni_trials)
    for command, count in ((t, 10), (o, 6)):
        command.add_argument("--port", type=int, required=True)
        command.add_argument("--output", type=Path, required=True, help="new directory")
        command.add_argument("--repeat", type=int, default=count)
    opts = t.add_mutually_exclusive_group()
    opts.add_argument("--paired", action="store_true", help="alternate Flash Exec schedules")
    opts.add_argument("--vllm", action="store_true", help="use vLLM-Omni PCM streaming fields")
    o.add_argument("--question", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    args.output.mkdir(parents=True)
    with (
        closing(HTTPConnection("127.0.0.1", args.port, timeout=180)) as connection,
        (args.output / "runs.jsonl").open("x") as report,
    ):
        for row, pcm in args.trials(connection, args):
            with wave.open(str(args.output / f"{row['id']}.wav"), "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
            print(json.dumps(row, allow_nan=False), file=report, flush=True)
            print(row["id"], round(row["first_ms"], 2), round(row["wall_ms"], 2), flush=True)
    check_recordings(args.output)


if __name__ == "__main__":
    main()
