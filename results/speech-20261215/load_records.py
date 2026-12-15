"""Export concurrent benchmark logs to auditable CSV and read them back."""

import argparse
import csv
import gzip
import json
import math
import re
import sys
from collections import Counter
from itertools import groupby
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "speech"))

from workloads import mentions, reply_errors

from report import HERE, TEXTS, metrics

DATA = HERE / "load"
TTS_LEVELS = (1, 2, 4, 8, 12, 16, 24, 32)
OMNI_LEVELS = (1, 2, 4, 8, 16)
SCHEDULE_LEVELS = (8, 32)
QUESTION = "6b1396f49c812b0ec862e4266590e1b34356696a7a4e1c50595946bc0c05e6ac"
FIELDS = (
    "clients",
    "index",
    "client",
    "start_ms",
    "wall_ms",
    "error",
    "prompt",
    "seconds",
    "first_ms",
    "active_ms",
    "continuous_ms",
    "lead_ms",
    "sha256",
    "transcript",
    "text",
    "first_text_ms",
    "last_text_ms",
    "arrivals",
)


def levels(rows, omni, *, control=False, clients=None, attempts=None):
    """Check coverage, closed-loop ordering and the measured intervals."""
    expected = clients or (
        SCHEDULE_LEVELS if control else (OMNI_LEVELS if omni else TTS_LEVELS)
    )
    measured = []
    size = attempts or (24 if omni else 96)
    for count, group in groupby(rows, key=lambda r: r["clients"]):
        if not expected or expected[0] != count:
            raise ValueError(f"unexpected load level {count}")
        expected = expected[1:]
        group = list(group)
        if [r["index"] for r in group] != list(range(size)):
            raise ValueError(f"expected {size} ordered requests at {count} clients")
        available = [0] * count
        for r in group:
            i, client = r["index"], r["client"]
            if (
                not 0 <= client < count
                or (i < count and client != i)
                or not math.isfinite(r["start_ms"])
                or not math.isfinite(r["wall_ms"])
                or r["start_ms"] + 0.000002 < available[client]
                or r["wall_ms"] <= 0
            ):
                raise ValueError(f"invalid client interval at {r['id']}")
            available[client] = r["start_ms"] + r["wall_ms"]
            if "error" in r:
                if not re.fullmatch("[A-Za-z][A-Za-z0-9]*", r["error"]):
                    raise ValueError(f"unexpected error class at {r['id']}")
                continue
            case = ("paris", "red", "blue")[i % 3] if omni else str(i % 3)
            if str(r["prompt"]) != case or not re.fullmatch("[0-9a-f]{64}", r["sha256"]):
                raise ValueError(f"prompt or digest missing at {r['id']}")
            if omni and not (
                mentions(r["text"], case)
                and 0 <= r["first_text_ms"] <= r["last_text_ms"] <= r["wall_ms"]
            ):
                raise ValueError(f"unexpected text reply at {r['id']}")
            verify_timing(r)
        measured.extend(group)
        yield count, group
    if expected:
        raise ValueError(f"missing levels {expected}")
    if errors := reply_errors(measured):
        raise ValueError(", ".join(errors))


def verify_timing(r):
    readings = r["arrivals"]
    if not readings or any(size <= 0 for _, size in readings):
        raise ValueError(f"missing audio at {r['id']}")
    total = sum(size for _, size in readings)
    lead = round(r["lead_ms"] * metrics.RATE / 1000)
    gap_free, active = metrics.playback(readings, lead)
    expected = {
        "first_ms": readings[0][0],
        "active_ms": active,
        "continuous_ms": gap_free,
        "seconds": total / (2 * metrics.RATE),
        "lead_ms": 1000 * lead / metrics.RATE,
    }
    if (
        lead < 0
        or lead % metrics.BLOCK
        or total % 2
        or readings[-1][0] > r["wall_ms"]
        or any(
            not math.isclose(value, r[key], rel_tol=0, abs_tol=0.000501)
            for key, value in expected.items()
        )
    ):
        raise ValueError(f"PCM clock mismatch at {r['id']}")


def log_rows(source, omni, vllm, control, *, seeded=False):
    with source.open() as file:
        for line in file:
            r = json.loads(line)
            if r["stagger_ms"] != (30 if omni else 5):
                raise ValueError("unexpected stagger")
            if "error" not in r:
                if r.get("schedule") != control:
                    raise ValueError("unexpected schedule")
                if omni:
                    if r["question_sha256"] != (None if r["prompt"] == "paris" else QUESTION):
                        raise ValueError("unexpected spoken question")
                    r["first_text_ms"] = r["text_ms"][0]
                    r["last_text_ms"] = r["text_ms"][-1]
                else:
                    expected = {
                        "voice": "Ryan",
                        "task_type": "CustomVoice",
                        "language": "English",
                        "response_format": "pcm",
                        "stream": True,
                        "max_new_tokens": 256,
                        "input": TEXTS[r["prompt"]],
                    }
                    if vllm:
                        expected.update(stream_format="audio", non_streaming_mode=True)
                    if control or seeded:
                        expected["seed"] = 42 + r["index"] // 3
                    if r["request"] != expected:
                        raise ValueError(f"unexpected TTS sampling request at {r['id']}")
                if not isinstance(r["transcript"], str):
                    raise ValueError(f"missing transcript at {r['id']}")
            yield r


def write_csv(target, records):
    first = records[0]
    with target.open("w", newline="") as f:
        writer = csv.DictWriter(f, first.keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def pack(
    source, target, omni, vllm, control=None, *, clients=None, attempts=None, seeded=False
):
    rows = []
    plan = {"control": bool(control), "clients": clients, "attempts": attempts}
    for _, group in levels(log_rows(source, omni, vllm, control, seeded=seeded), omni, **plan):
        for r in group:
            out = {k: r.get(k, "") for k in FIELDS}
            for key, value in out.items():
                if isinstance(value, float):
                    out[key] = round(value, 6)
            if "error" not in r:
                out["arrivals"] = " ".join(
                    f"{round(ms * 1000)}:{size}" for ms, size in r["arrivals"]
                )
            rows.append(out)
    write_csv(target, rows)
    return dict(levels(read_rows(target), omni, **plan))


def open_csv(path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open(newline="")


def read_rows(source):
    with open_csv(source) as file:
        for r in csv.DictReader(file):
            if tuple(r) != FIELDS:
                raise ValueError(f"unexpected columns in {source}")
            for field in ("clients", "index", "client"):
                r[field] = int(r[field])
            r["id"] = f"c{r['clients']:02d}-{r['index']:04d}"
            for field in ("start_ms", "wall_ms"):
                r[field] = float(r[field])
            if r["error"]:
                if any(r[k] for k in FIELDS[6:]):
                    raise ValueError(f"partial response counted at {r['id']}")
            else:
                del r["error"]
                if not r["text"]:
                    del r["text"]
                for key in (
                    "first_ms",
                    "continuous_ms",
                    "lead_ms",
                    "active_ms",
                    "seconds",
                    "first_text_ms",
                    "last_text_ms",
                ):
                    if r[key]:
                        r[key] = float(r[key])
                r["arrivals"] = [
                    (int(t) / 1000, int(n))
                    for t, n in (event.split(":") for event in r["arrivals"].split())
                ]
            yield r


def stages(omni):
    return ("thinker", "talker", "waveform") if omni else ("talker", "codec")


def warm_completions(warmup):
    with warmup.open() as file:
        rows = map(json.loads, file)
        return Counter(r["clients"] for r in rows if "error" not in r)


def pack_batches(log, groups, warmed, target, omni, *, configuration=None):
    """Server stats are per completion. Match levels by count and verify durations."""
    pattern = r'{"(?:schedule|first_text)": .*?}}}'

    def records():
        for x in re.findall(pattern, log.read_text()):
            reply = json.loads(x)
            if configuration and any(reply[k] != v for k, v in configuration.items()):
                raise ValueError("unexpected configuration in server log")
            yield reply

    replies = records()
    rows = []
    for c, requests in groups.items():
        for _ in range(warmed[c]):
            next(replies)
        for _ in range(sum("error" not in r for r in requests)):
            r = next(replies)
            duration = 20 * r["speech_codes"] if omni else 80 * r["frames"]
            out = {"clients": c, "slot": r["slot"], "audio_ms": duration}
            if configuration:
                out.update({k: r[k] for k in configuration})
            for stage in stages(omni):
                for k in ("steps", "shared", "peak"):
                    out[stage + "_" + k] = r["batches"][stage][k]
            rows.append(out)
    if next(replies, None) is not None:
        raise ValueError("extra responses in server log")
    write_csv(target, rows)


def check_batches(path, groups, omni, slots, *, configuration=None):
    with open_csv(path) as file:
        rows = []
        for r in csv.DictReader(file):
            if configuration and any(r.pop(k) != str(v) for k, v in configuration.items()):
                raise ValueError(f"unexpected configuration in {path}")
            rows.append({k: int(v) for k, v in r.items()})
    if {r["clients"] for r in rows} != groups.keys():
        raise ValueError("wrong set of client counts in server stats")
    for clients, requests in groups.items():
        batch = [r for r in rows if r["clients"] == clients]
        if Counter(r["audio_ms"] for r in batch) != Counter(
            round(r["seconds"] * 1000) for r in requests if "error" not in r
        ):
            raise ValueError(f"server and client durations differ at {clients} clients")
        for r in batch:
            if not 0 <= r["slot"] < slots:
                raise ValueError("unexpected slot")
            for stage in stages(omni):
                steps, shared, peak = (r[stage + "_" + k] for k in ("steps", "shared", "peak"))
                if (
                    not 0 <= shared <= steps
                    or not steps
                    or (shared > 0) != (peak > 1)
                    or not 1 <= peak <= min(clients, slots)
                ):
                    raise ValueError(f"unexpected {stage} counters at {clients} clients")
        yield clients, batch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="directory with checked.jsonl")
    p.add_argument("target", type=Path, help="output CSV")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--omni", action="store_true")
    mode.add_argument("--vllm", action="store_true")
    mode.add_argument(
        "--control", choices=("serial", "overlap"), help="seeded TTS schedule test"
    )
    p.add_argument("--server", type=Path, help="dedicated Flash Exec server log for this sweep")
    p.add_argument("--slots", type=int)
    p.add_argument("--clients", type=int, nargs="+", help="expected order of client counts")
    p.add_argument("--attempts", type=int, help="measured requests per client count")
    a = p.parse_args()
    if bool(a.server) != bool(a.slots):
        p.error("use --server and --slots together")
    if a.clients and (min(a.clients) < 1 or len(set(a.clients)) != len(a.clients)):
        p.error("expected distinct positive client counts")
    if a.attempts is not None and a.attempts < 1:
        p.error("--attempts must be positive")
    groups = pack(
        a.run / "checked.jsonl",
        a.target,
        a.omni,
        a.vllm,
        a.control,
        clients=a.clients,
        attempts=a.attempts,
    )
    if a.server:
        path = a.target.with_name(a.target.stem + "-batches.csv")
        pack_batches(a.server, groups, warm_completions(a.run / "warmup.jsonl"), path, a.omni)
        list(check_batches(path, groups, a.omni, a.slots))


if __name__ == "__main__":
    main()
