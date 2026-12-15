"""Own captured CUDA graphs for an utterance and run a native sender pipeline."""

import ctypes as ct
from pathlib import Path
from threading import Lock

import numpy as np
import torch

from .decoder import Talker, Thinker
from .waveform import Waveform

# These indices are the Schedule values at the native boundary.
SCHEDULES = ("serial", "overlap", "text-first")


class _Limits(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in ("text", "codes", "first_window", "window")]


class _Decoder(ct.Structure):
    _fields_ = [(k, ct.c_void_p) for k in ("stream", "prefill", "step", "token")]

    def __init__(self, stream, stage):
        super().__init__(
            stream.cuda_stream,
            stage.prefill.raw_cuda_graph_exec(),
            stage.step.raw_cuda_graph_exec(),
            stage.host.data_ptr(),
        )


class _Audio(ct.Structure):
    _fields_ = [(k, ct.c_void_p) for k in ("stream", "start", "step", "end", "span", "pcm")] + [
        ("size", ct.c_int),
        ("steps", ct.c_int),
    ]

    def __init__(self, stream, stage):
        super().__init__(
            stream.cuda_stream,
            stage.start.raw_cuda_graph_exec(),
            stage.step.raw_cuda_graph_exec(),
            stage.end.raw_cuda_graph_exec(),
            stage.host_range.data_ptr(),
            stage.pcm.data_ptr(),
            stage.pcm.numel(),
            stage.steps,
        )


class _Timings(ct.Structure):
    _fields_ = [
        (k, ct.c_double)
        for k in (
            "first_text",
            "text_done",
            "talk_start",
            "first_code",
            "codes_done",
            "render_start",
            "first_audio",
            "done",
        )
    ] + [(k, ct.c_int) for k in ("text_tokens", "speech_codes", "chunks")]


_TextCallback = ct.CFUNCTYPE(ct.c_int, ct.c_int)
_AudioCallback = ct.CFUNCTYPE(ct.c_int, ct.POINTER(ct.c_float), ct.c_int)


def _load():
    run = ct.CDLL(str(Path(__file__).with_name("_pipeline.so"))).flash_omni
    run.argtypes = [
        ct.POINTER(_Limits),
        ct.POINTER(_Decoder),
        ct.POINTER(_Decoder),
        ct.POINTER(_Audio),
        _TextCallback,
        _AudioCallback,
        ct.c_int,
        ct.POINTER(_Timings),
        ct.c_char_p,
        ct.c_size_t,
    ]
    run.restype = ct.c_int
    return run


class Session:
    """Capture once, then prepare and run one utterance at a time."""

    @torch.inference_mode()
    def __init__(
        self,
        model,
        inputs,
        *,
        capacity=None,
        speaker="Chelsie",
        seed=42,
        text_limit=128,
        code_limit=1024,
        first_window=48,
        window=96,
    ):
        self._run = _load()
        self._lock = Lock()
        self.device = inputs.input_ids.device
        if (
            inputs.input_ids.ndim != 2
            or inputs.input_ids.shape[0] != 1
            or self.device.type != "cuda"
        ):
            raise ValueError("one CUDA prompt is required")
        if not 2 <= text_limit <= 32768 or not 2 <= code_limit <= 32768:
            raise ValueError("invalid decoder limits")
        if not 8 <= first_window <= window <= 32768:
            raise ValueError("require 8 <= first_window <= window <= 32768")
        if capacity is None:
            capacity = inputs.input_ids.size(1)
        if (
            capacity < inputs.input_ids.size(1)
            or capacity + max(text_limit, 2 + code_limit) > 32768
        ):
            raise ValueError("prompt and generation limits exceed the model context")
        self._limits = _Limits(text_limit, code_limit, first_window, window)
        self.model = model
        voice = model.speaker_map[speaker]
        with torch.cuda.device(self.device):
            self.streams = [torch.cuda.Stream() for _ in range(3)]
            self.streams[0].wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.streams[0]):
                self.thinker = Thinker(model, capacity, text_limit, code_limit, voice)
                self.talker = Talker(model.talker, self.thinker, code_limit, seed)
                self.windows = {
                    width: Waveform(model.token2wav, self.talker.codes, voice, width, seed)
                    for width in dict.fromkeys((first_window, window))
                }
            self.prepare(inputs)
            # Capture each stage on its own replay stream. Library workspaces
            # cached by stream must never alias across concurrent graphs.
            for stream, stage in zip(self.streams, (self.thinker, self.talker)):
                with torch.cuda.stream(stream):
                    stage.capture()
                stream.synchronize()
            with torch.cuda.stream(self.streams[2]):
                for wave in self.windows.values():
                    wave.capture()
            self.streams[2].synchronize()
            self._graphs = (
                _Decoder(self.streams[0], self.thinker),
                _Decoder(self.streams[1], self.talker),
                (_Audio * 2)(
                    *(_Audio(self.streams[2], self.windows[w]) for w in (first_window, window))
                ),
            )

    @torch.inference_mode()
    def prepare(self, inputs):
        """Replace the prompt, including its media, without recapturing any graphs."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("this session is already running")
        try:
            self._prepared = False
            ids = inputs.input_ids
            if ids.device != self.device or ids.ndim != 2 or ids.size(0) != 1:
                raise ValueError("one prompt on the session device is required")
            if not 0 < ids.size(1) <= self.thinker.length:
                raise ValueError("prompt does not fit this session")
            if "pixel_values_videos" in inputs or not inputs.attention_mask.all().item():
                raise ValueError("expected unpadded text, image or audio input")
            self.streams[0].wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.streams[0]):
                self.thinker.prepare(self.model.thinker, inputs)
                self.talker.prepare()
            self.streams[0].synchronize()
            self._prepared = True
        finally:
            self._lock.release()

    def run(self, on_text, on_audio, *, schedule="overlap"):
        """Deliver token IDs and owned 24 kHz float32 chunks on this thread.

        Callbacks run on the progress path. Keep them short. Raising from a
        callback stops submission, drains outstanding work and re-raises here.
        Times in the returned dict count milliseconds from native submission.
        Choose "overlap" to start both consumers early, "text-first" to
        defer speech until the text is complete or "serial" to wait at
        both boundaries.
        """
        if schedule not in SCHEDULES:
            raise ValueError(f"expected one of {SCHEDULES}")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("this session is already running")
        try:
            if not self._prepared:
                raise RuntimeError("prepare a valid prompt before running this session")
            with torch.cuda.device(self.device):
                return self._deliver(on_text, on_audio, SCHEDULES.index(schedule))
        finally:
            self._lock.release()

    def _deliver(self, on_text, on_audio, schedule):
        # Exceptions must never unwind through a C callback.
        errors = []

        @_TextCallback
        def text(token):
            try:
                on_text(token)
                return 0
            except BaseException as error:  # noqa: BLE001 - re-raised after drain
                errors.append(error)
                return 1

        @_AudioCallback
        def audio(data, count):
            try:
                on_audio(np.ctypeslib.as_array(data, shape=(count,)).copy())
                return 0
            except BaseException as error:  # noqa: BLE001 - re-raised after drain
                errors.append(error)
                return 1

        times = _Timings()
        message = ct.create_string_buffer(512)
        result = self._run(
            self._limits, *self._graphs, text, audio, schedule, times, message, len(message)
        )
        if errors:
            raise errors[0]
        if result:
            raise RuntimeError(message.value.decode())
        return {name: getattr(times, name) for name, _ in times._fields_}
