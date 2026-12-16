"""Graph owners and submission APIs for native TTS sender pipelines."""

import ctypes as ct
from pathlib import Path
from threading import Lock

import numpy as np

from . import batching


class Options(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in ("limit", "first", "chunk")]


class Generator(ct.Structure):
    _fields_ = [(k, ct.c_void_p) for k in ("stream", "prefill", "step", "token")]


class Wave(ct.Structure):
    _fields_ = [(k, ct.c_void_p) for k in ("stream", "graph", "span", "samples")] + [
        ("width", ct.c_int),
        ("history", ct.c_int),
    ]


class Times(ct.Structure):
    _fields_ = [
        (k, ct.c_double)
        for k in ("prefill", "first_frame", "first_audio", "codes_done", "done")
    ] + [("frames", ct.c_int), ("chunks", ct.c_int), ("truncated", ct.c_bool)]


_Audio = ct.CFUNCTYPE(ct.c_int, ct.POINTER(ct.c_float), ct.c_int)


def _load():
    run = ct.CDLL(str(Path(__file__).with_name("_pipeline.so"))).flash_tts
    run.argtypes = [
        ct.POINTER(Options),
        ct.POINTER(Generator),
        ct.POINTER(Wave),
        ct.c_int,
        _Audio,
        ct.c_int,
        ct.POINTER(Times),
        ct.c_char_p,
        ct.c_size_t,
    ]
    run.restype = ct.c_int
    return run


def _validate(capacity, limit, first, chunk):
    if not 2 <= limit <= 8000 or not 12 <= capacity <= 4096:
        raise ValueError("require capacity 12..4096 and limit 2..8000")
    if not 1 <= first <= 64 or not 1 <= chunk <= 64:
        raise ValueError("require first and chunk in 1..64")


def _inputs(prompt, text, voice, language, seed, capacity, limit):
    words, codes = prompt(text, voice, language)
    if len(words) > capacity:
        raise ValueError(f"prompt needs {len(words)} positions, capacity is {capacity}")
    draws = np.random.default_rng(seed).random((limit + 1, 16), dtype=np.float32)
    return words, codes, draws


class BatchOptions(ct.Structure):
    _fields_ = [
        ("generation", Options),
        ("history", ct.c_int),
        ("playback_reserve_ms", ct.c_int),
        ("mixed", ct.c_void_p),
    ]


class Batcher(batching.Batcher):
    """One shared Talker and one streaming codec for independently arriving requests.

    By default, the oldest offer chooses each batch shape. Set playback_reserve_ms
    to prioritize listeners approaching an empty buffer, then first audio. When
    first < chunk, playback can refill with another first-sized chunk. Playback
    is estimated from completed audio callbacks at 24 kHz.
    """

    def __init__(
        self,
        model,
        max_batch,
        max_pending,
        trace,
        *,
        capacity=96,
        limit=256,
        first=1,
        chunk=4,
        sample=True,
        replay_streams=2,
        mix_prompts=False,
        playback_reserve_ms=None,
    ):
        _validate(capacity, limit, first, chunk)
        if not isinstance(mix_prompts, bool):
            raise TypeError("mix_prompts must be a bool")
        if playback_reserve_ms is not None:
            if isinstance(playback_reserve_ms, bool) or not isinstance(
                playback_reserve_ms, int
            ):
                raise TypeError("playback_reserve_ms must be an integer or None")
            if not 0 <= playback_reserve_ms <= 2**31 - 1:
                raise ValueError("playback_reserve_ms must be a nonnegative int32")
        self._prompt = model.prompt
        self._capacity = capacity
        self._limit = limit

        def capture(slots):
            backend = model.backend.capture_batch(
                slots,
                capacity=capacity,
                limit=limit,
                first=first,
                chunk=chunk,
                sample=sample,
                mix_prompts=mix_prompts,
            )
            return backend, BatchOptions(
                Options(limit, first, chunk),
                backend.history,
                -1 if playback_reserve_ms is None else playback_reserve_ms,
                backend.mixed,
            )

        super().__init__(
            max_batch,
            max_pending,
            trace,
            capture,
            limit,
            ("talker", "codec"),
            Times,
            replay_streams,
        )

    def submit(
        self,
        text,
        on_audio,
        *,
        voice="Ryan",
        language="English",
        seed=42,
        speech_budget=None,
        overlap=True,
    ):
        """Enqueue one utterance. Set overlap=False to buffer codes before playback.

        result()["truncated"] indicates that the frame budget ended generation before EOS.
        """
        if not isinstance(overlap, bool):
            raise TypeError("overlap must be a boolean")
        inputs = _inputs(self._prompt, text, voice, language, seed, self._capacity, self._limit)
        budget = self._limit if speech_budget is None else speech_budget
        return self._service.submit(inputs, budget, int(overlap), on_audio, None)


class Session:
    """Each session owns its KV cache, code history and audio buffers."""

    def __init__(self, model, capacity, limit, first, chunk, sample):
        _validate(capacity, limit, first, chunk)
        self._lock = Lock()
        self._run = _load()
        self._prompt = model.prompt
        self._capacity = capacity
        self._options = Options(limit, first, chunk)
        self._graphs = model.backend.capture(capacity, limit, first, chunk, sample)

    def run(
        self,
        text,
        on_audio,
        *,
        voice="Ryan",
        language="English",
        seed=42,
        overlap=True,
        replay_streams=2,
    ):
        """Call on_audio with owned mono 24 kHz float32 chunks. Return timings in ms.

        Raising in on_audio cancels generation. The call drains outstanding
        GPU work before returning or propagating an exception.
        Set replay_streams=1 to interleave both branches on one stream.
        """
        if not callable(on_audio):
            raise TypeError("an audio callback is required")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("session already in use")
        try:
            talker, waves = batching.bind_replays(
                replay_streams, self._graphs.talker, self._graphs.waves
            )
            words, codes, draws = _inputs(
                self._prompt, text, voice, language, seed, self._capacity, self._options.limit
            )
            with self._graphs.activate():
                self._graphs.prepare(words, codes, draws)
                return self._generate(on_audio, overlap, talker, waves)
        finally:
            self._lock.release()

    def _generate(self, on_audio, overlap, talker, waves):
        failure = None

        @_Audio
        def emit(ptr, count):
            nonlocal failure
            try:
                on_audio(np.ctypeslib.as_array(ptr, shape=(count,)).copy())
                return 0
            except BaseException as exc:  # noqa: BLE001 - re-raised after draining GPU work
                failure = exc
                return -1

        error = ct.create_string_buffer(1024)
        times = Times()
        result = self._run(
            self._options,
            talker,
            waves,
            len(waves),
            emit,
            int(overlap),
            times,
            error,
            len(error),
        )
        if failure is not None:
            raise failure
        if result:
            raise RuntimeError(error.value.decode(errors="replace"))
        return {name: getattr(times, name) for name, _ in times._fields_}
