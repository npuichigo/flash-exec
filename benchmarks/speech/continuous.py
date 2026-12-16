"""Measure staggered, closed-loop clients over persistent loopback connections."""

import argparse
import json
import math
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
from itertools import count
from pathlib import Path
from statistics import median
from threading import Barrier, Lock
from time import perf_counter, sleep

from metrics import RATE

from workloads import TEXTS, check_recordings, mentions, omni, omni_request, tts


def summarize(rows):
    """Use one common wall interval including the initial ramp and final drain."""
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("expected a nonempty set of unique requests")
    if len({r["clients"] for r in rows}) != 1:
        raise ValueError("summarize one concurrency level at a time")
    start = min(r["start_ms"] for r in rows)
    end = max(r["start_ms"] + r["wall_ms"] for r in rows)
    wall = (end - start) / 1000
    if not math.isfinite(wall) or wall <= 0:
        raise ValueError("invalid measurement interval")
    completed = [r for r in rows if "error" not in r]
    result = {
        "clients": rows[0]["clients"],
        "requests": len(rows),
        "failed": len(rows) - len(completed),
        "wall_s": wall,
        "requests_s": len(completed) / wall,
        "audio_s_per_s": sum(r["seconds"] for r in completed) / wall,
    }
    if not completed:
        return result
    if all("at_frame_limit" in r for r in completed):
        result["at_frame_limit"] = sum(r["at_frame_limit"] for r in completed)
    for metric in ("first_ms", "active_ms", "continuous_ms", "wall_ms"):
        values = sorted(r[metric] for r in completed)
        result["median_" + metric] = median(values)
        result["p95_" + metric] = values[math.ceil(0.95 * len(values)) - 1]
    return result


def workload(args):
    if args.model == "tts":

        def generate(connection, i, epoch):
            prompt = i % len(TEXTS)
            seed = 42 + i // len(TEXTS) if args.seeded else None
            stats, pcm = tts(connection, prompt, seed, args.schedule, args.vllm, epoch=epoch)
            if args.schedule:
                stats["schedule"] = args.schedule
            return {"prompt": prompt, **stats}, pcm

        return generate

    import soundfile as sf

    info = sf.info(args.question)
    if info.format != "WAV" or info.samplerate != 16000 or info.channels != 1:
        raise ValueError("use a mono 16 kHz WAV for the color question")
    question = args.question.read_bytes()
    digest = sha256(question).hexdigest()
    with closing(HTTPConnection("127.0.0.1", args.port, timeout=30)) as connection:
        connection.request("GET", "/v1/models")
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError((response.status, response.read(512)))
        model = json.loads(response.read())["data"][0]["id"]
    cases = ("paris", "red", "blue")
    bodies = {case: omni_request(model, case, question) for case in cases}

    def generate(connection, i, epoch):
        case = cases[i % len(cases)]
        stats, pcm = omni(connection, bodies[case], epoch=epoch, schedule=args.schedule)
        if args.schedule:
            stats["schedule"] = args.schedule
        if not mentions(stats["text"], case):
            raise ValueError(f"missing {case} in reply {stats['text']!r}")
        return {
            "prompt": case,
            "question_sha256": digest if case != "paris" else None,
            **stats,
        }, pcm

    return generate


def run_level(generate, port, clients, requests, stagger_ms):
    """Let each finished client take the next request, without a round barrier."""
    if not 1 <= clients <= requests:
        raise ValueError("each client needs at least one request")
    pending = count(clients)
    lock = Lock()
    epoch = None
    stopped = False

    def start():
        nonlocal epoch
        epoch = perf_counter()

    ready = Barrier(clients, action=start, timeout=30)

    def worker(client):
        nonlocal stopped
        rows = []
        try:
            with closing(HTTPConnection("127.0.0.1", port, timeout=300)) as connection:
                connection.connect()
                ready.wait()
                sleep(max(0, epoch + client * stagger_ms / 1000 - perf_counter()))
                i = client
                while i < requests:
                    start = perf_counter()
                    try:
                        stats, pcm = generate(connection, i, epoch)
                    except (HTTPException, OSError, RuntimeError, ValueError) as exc:
                        # Count the failed attempt and its time. Never retry
                        # it or let a partial response raise throughput.
                        stats = {
                            "error": type(exc).__name__,
                            "detail": str(exc)[:300],
                            "start_ms": 1000 * (start - epoch),
                            "wall_ms": 1000 * (perf_counter() - start),
                        }
                        connection.close()
                        pcm = None
                    row = {
                        "id": f"c{clients:02d}-{i:04d}",
                        "clients": clients,
                        "client": client,
                        "index": i,
                        "stagger_ms": stagger_ms,
                        **stats,
                    }
                    rows.append((row, pcm))
                    with lock:
                        if stopped:
                            break
                        i = next(pending)
        except BaseException:
            ready.abort()
            with lock:
                stopped = True
            raise
        return rows

    with ThreadPoolExecutor(max_workers=clients) as pool:
        groups = list(pool.map(worker, range(clients)))
    return sorted(
        (item for group in groups for item in group), key=lambda item: item[0]["index"]
    )


def warm_up(generate, port, clients, stagger_ms, report):
    """Keep warmup failures visible and outside the timed interval."""
    runs = run_level(generate, port, clients, max(3, clients), stagger_ms)
    for row, _ in runs:
        print(json.dumps(row, allow_nan=False), file=report)
    report.flush()
    failed = sum("error" in row for row, _ in runs)
    if failed == len(runs):
        raise RuntimeError(f"all warmups failed at {clients} clients, see warmup.jsonl")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="model", required=True)
    t = sub.add_parser("tts")
    o = sub.add_parser("omni")
    t.add_argument("--vllm", action="store_true", help="use vLLM-Omni PCM streaming fields")
    t.add_argument(
        "--seeded",
        action="store_true",
        help="send explicit seeds (some servers isolate these requests from batches)",
    )
    o.add_argument("--question", type=Path, required=True)
    t.add_argument("--schedule", choices=("overlap", "serial"), help="Flash Exec only")
    o.add_argument(
        "--schedule", choices=("overlap", "text-first", "serial"), help="Flash Exec only"
    )
    for command, repeat, delay in ((t, 16, 5), (o, 8, 30)):
        command.add_argument("--port", type=int, required=True)
        command.add_argument("--output", type=Path, required=True, help="new directory")
        command.add_argument("--clients", type=int, nargs="+", default=[1, 2, 4, 8, 16])
        command.add_argument("--stagger-ms", type=float, default=delay)
        command.add_argument(
            "--repeat", type=int, default=repeat, help="rounds of three prompts per level"
        )
    args = parser.parse_args()
    if args.model == "tts" and args.vllm and args.schedule:
        parser.error("--schedule requires the Flash Exec adapter")
    if not math.isfinite(args.stagger_ms) or args.stagger_ms < 0:
        parser.error("use a nonnegative finite stagger")
    if (
        len(set(args.clients)) != len(args.clients)
        or min(args.clients) < 1
        or max(args.clients) > 3 * args.repeat
    ):
        parser.error("use distinct positive client counts up to three times --repeat")
    args.output.mkdir(parents=True)
    generate = workload(args)
    failed = warmup_failures = 0
    with (
        (args.output / "warmup.jsonl").open("x") as warm,
        (args.output / "runs.jsonl").open("x") as report,
    ):
        for clients in args.clients:
            missed = warm_up(generate, args.port, clients, args.stagger_ms, warm)
            warmup_failures += missed
            runs = run_level(generate, args.port, clients, args.repeat * 3, args.stagger_ms)
            for row, pcm in runs:
                if pcm is None:
                    failed += 1
                else:
                    with wave.open(str(args.output / f"{row['id']}.wav"), "wb") as wav:
                        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                        wav.writeframes(pcm)
                print(json.dumps(row, allow_nan=False), file=report)
            report.flush()
            summary = summarize([r for r, _ in runs])
            summary["warmup_failures"] = missed
            print(json.dumps(summary, allow_nan=False), flush=True)
    check_recordings(args.output)
    if failed or warmup_failures:
        raise SystemExit(
            f"{failed} measured requests and {warmup_failures} warmups failed, "
            "see runs.jsonl and warmup.jsonl"
        )


if __name__ == "__main__":
    main()
