"""The native sender graph borrows streams and graph handles for one call."""

import ctypes as ct
from pathlib import Path
from threading import Lock

import numpy as np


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
    ] + [(k, ct.c_int) for k in ("frames", "chunks")]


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


class Session:
    """Each session owns its KV cache, code history and audio buffers."""

    def __init__(self, model, capacity, limit, first, chunk, sample):
        if not 2 <= limit <= 8000 or not 12 <= capacity <= 4096:
            raise ValueError("require capacity 12..4096 and limit 2..8000")
        if not 1 <= first <= 64 or not 1 <= chunk <= 64:
            raise ValueError("require first and chunk in 1..64")
        self._lock = Lock()
        self._run = _load()
        self._prompt = model.prompt
        self._capacity = capacity
        self._options = Options(limit, first, chunk)
        self._graphs = model.backend.capture(capacity, limit, first, chunk, sample)

    def run(
        self, text, on_audio, *, voice="Ryan", language="English", seed=42, overlap=True
    ):
        """Call on_audio with owned mono 24 kHz float32 chunks. Return timings in ms.

        Raising in on_audio cancels generation. The call drains outstanding
        GPU work before returning or propagating an exception.
        """
        if not callable(on_audio):
            raise TypeError("an audio callback is required")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("session already in use")
        try:
            words, codes = self._prompt(text, voice, language)
            if len(words) > self._capacity:
                raise ValueError(
                    f"prompt needs {len(words)} positions, capacity is {self._capacity}"
                )
            draws = np.random.default_rng(seed).random(
                (self._options.limit + 1, 16), dtype=np.float32
            )
            with self._graphs.activate():
                self._graphs.prepare(words, codes, draws)
                return self._generate(on_audio, overlap)
        finally:
            self._lock.release()

    def _generate(self, on_audio, overlap):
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
        waves = self._graphs.waves
        result = self._run(
            self._options,
            self._graphs.talker,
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
