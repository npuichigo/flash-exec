"""Fixed speech inputs and transports for the loopback comparison."""

import base64
import io
import json
import re
from time import perf_counter

from metrics import RATE, measure

TEXTS = (
    "The capital of France is Paris.",
    "The meeting starts at nine. Please bring two notebooks and a pencil.",
    (
        "On Saturday morning we took the train to the coast. The sky was clear, the water was "
        "cold, and we walked along the beach until it was time for lunch."
    ),
)

SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)


def post(connection, route, request, headers=None):
    payload = json.dumps(request)
    fields = {"Content-Type": "application/json", **(headers or {})}
    start = perf_counter()
    connection.request("POST", route, payload, fields)
    response = connection.getresponse()
    if response.status != 200:
        raise RuntimeError((response.status, response.read(512)))
    return start, response


def mentions(text, case):
    return re.search(rf"\b{re.escape(case)}\b", text, re.IGNORECASE) is not None


def reply_errors(rows):
    """Check the fixed, distinct answers after measurement. Repeats are intentional."""
    prompts, errors, misses = {}, [], []
    for row in rows:
        if "error" in row:
            continue
        prompt, name = row["prompt"], row["id"]
        original, first = prompts.setdefault(row["sha256"], (prompt, name))
        if prompt != original and not errors:
            errors.append(
                f"identical PCM across different prompts including {first} and {name}"
            )
        if "text" in row and "transcript" in row and not mentions(row["transcript"], prompt):
            misses.append(name)
    if misses:
        errors.append(
            f"missing spoken answer in {len(misses)} of the transcripts including {misses[0]}"
        )
    return errors


def check_recordings(directory):
    with (directory / "runs.jsonl").open() as source:
        errors = reply_errors(map(json.loads, source))
    if errors:
        raise SystemExit(f"{directory}: " + ", ".join(errors))


def scheduled_post(connection, route, request, schedule):
    headers = {"X-Flash-Exec-Schedule": schedule} if schedule else {}
    start, response = post(connection, route, request, headers)
    if schedule and response.getheader("X-Flash-Exec-Schedule") != schedule:
        raise RuntimeError("a schedule requires the Flash Exec benchmark adapter")
    return start, response


def tts(connection, prompt, seed, schedule, vllm, *, epoch=None):
    body = {
        "voice": "Ryan",
        "task_type": "CustomVoice",
        "language": "English",
        "response_format": "pcm",
        "stream": True,
        "max_new_tokens": 256,
        "input": TEXTS[prompt],
    }
    if seed is not None:
        body["seed"] = seed
    if vllm:
        # Condition on all the text, stream the audio as raw PCM.
        body.update(stream_format="audio", non_streaming_mode=True)
    start, response = scheduled_post(connection, "/v1/audio/speech", body, schedule)
    arrivals, buffers = [], []
    while data := response.read1(131072):
        arrivals.append((1000 * (perf_counter() - start), len(data)))
        buffers.append(data)
    elapsed = 1000 * (perf_counter() - start)
    pcm = b"".join(buffers)
    stats = measure(pcm, arrivals, elapsed)
    if response.getheader("Trailer") == "X-Flash-Exec-Finish-Reason":
        # http.client drops trailers. Count replies at the cap separately,
        # including a natural EOS exactly on the last permitted frame.
        stats["at_frame_limit"] = len(pcm) == body["max_new_tokens"] * 1920 * 2
    if epoch is not None:
        stats["start_ms"] = 1000 * (start - epoch)
    return {"request": body, **stats}, pcm


def omni_request(model, case, question):
    if case == "paris":
        content = [
            {
                "type": "text",
                "text": "What is the capital of France? Answer in one complete sentence.",
            }
        ]
    else:
        from PIL import Image

        image = io.BytesIO()
        Image.new("RGB", (224, 224), case).save(image, format="PNG")
        png = base64.b64encode(image.getvalue()).decode()
        wav = base64.b64encode(question).decode()
        content = [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}},
            {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + wav}},
        ]
    return {
        "model": model,
        "stream": True,
        "modalities": ["text", "audio"],
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": content},
        ],
    }


def events(response):
    """Read text or audio deltas. All timed events end at a parsed SSE line."""
    for raw in response:
        if not raw.startswith(b"data:"):
            continue
        data = raw.partition(b":")[2].strip()
        if data == b"[DONE]":
            return
        if not data:
            continue
        chunk = json.loads(data)
        if "error" in chunk:
            raise RuntimeError(str(chunk["error"])[:512])
        for choice in chunk.get("choices", []):
            delta = choice["delta"]
            if delta.get("audio"):
                yield "audio", delta["audio"]["data"]
            if delta.get("content"):
                yield chunk.get("modality", "text"), delta["content"]
    raise ValueError("missing end of stream")


def omni(connection, request, *, epoch=None, schedule=None):
    import numpy as np
    import soundfile as sf

    start, response = scheduled_post(connection, "/v1/chat/completions", request, schedule)
    tokens, audio, text_ms = [], [], []
    for kind, value in events(response):
        ms = 1000 * (perf_counter() - start)
        if kind == "audio":
            audio.append((ms, base64.b64decode(value, validate=True)))
        elif kind == "text":
            text_ms.append(ms)
            tokens.append(value)
        else:
            raise ValueError(f"unexpected output modality {kind}")
    response.read()  # Consume the end of the HTTP message before reusing the connection.
    elapsed = 1000 * (perf_counter() - start)
    if not audio or not tokens:
        raise ValueError("expected both text and speech")

    arrivals, buffers = [], []
    for ms, chunk in audio:
        if chunk.startswith(b"RIFF"):
            wave, rate = sf.read(io.BytesIO(chunk), dtype="float32")
            if rate != RATE or wave.ndim != 1 or not np.isfinite(wave).all():
                raise ValueError("expected 24 kHz mono audio")
            chunk = np.clip(np.rint(wave * 32768), -32768, 32767).astype("<i2").tobytes()
        if not chunk or len(chunk) % 2:
            raise ValueError("invalid audio chunk")
        arrivals.append((ms, len(chunk)))
        buffers.append(chunk)
    pcm = b"".join(buffers)
    stats = measure(pcm, arrivals, elapsed)
    if epoch is not None:
        stats["start_ms"] = 1000 * (start - epoch)
    return {"text": "".join(tokens), "text_ms": text_ms, **stats}, pcm
