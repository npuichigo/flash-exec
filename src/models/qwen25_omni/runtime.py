"""Own captured CUDA graphs for an utterance and run a native sender pipeline."""

import ctypes as ct
from pathlib import Path
from threading import Lock

import numpy as np
import torch

from .batching import bind_replays
from .decoder import Talker, Thinker
from .waveform import Waveform

# These indices are the Schedule values at the native boundary.
SCHEDULES = ("serial", "overlap", "text-first")
DIFFUSION = ("step", "window", "conditional")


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
    _fields_ = [
        (k, ct.c_void_p) for k in ("stream", "start", "step", "end", "control", "pcm")
    ] + [
        ("size", ct.c_int),
        ("steps", ct.c_int),
    ]

    def __init__(self, stream, stage):
        super().__init__(
            stream.cuda_stream,
            stage.start.raw_cuda_graph_exec() if stage.start is not None else None,
            stage.step.raw_cuda_graph_exec(),
            stage.end.raw_cuda_graph_exec() if stage.end is not None else None,
            stage.control.data_ptr(),
            stage.pcm.data_ptr(),
            stage.pcm.numel(),
            stage.steps if stage.start is not None else 1,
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


def validate_limits(capacity, text_limit, code_limit, first_window, window, diffusion):
    if not 2 <= text_limit <= 32768 or not 2 <= code_limit <= 32768:
        raise ValueError("invalid decoder limits")
    if not 8 <= first_window <= window <= 32768:
        raise ValueError("require 8 <= first_window <= window <= 32768")
    if diffusion not in DIFFUSION:
        raise ValueError(f"expected diffusion in {DIFFUSION}")
    if capacity < 1 or capacity + max(text_limit, 2 + code_limit) > 32768:
        raise ValueError("prompt and generation limits exceed the model context")


def validate_prompt(inputs, device, capacity, config):
    ids = inputs.input_ids
    if ids.device != device or ids.ndim != 2 or ids.size(0) != 1:
        raise ValueError("one prompt on the session device is required")
    if not 0 < ids.size(1) <= capacity:
        raise ValueError("prompt does not fit this session")
    if "pixel_values_videos" in inputs or inputs.attention_mask.shape != ids.shape:
        raise ValueError("expected unpadded text, image or audio input")
    # Masked scatter packs media in prompt order. Check the counts for
    # each prompt before packing, so two malformed rows cannot cancel out.
    valid = (
        inputs.attention_mask.all() & ((ids >= 0) & (ids < config.text_config.vocab_size)).all()
    )
    image_tokens = audio_tokens = 0
    if "pixel_values" in inputs or "image_grid_thw" in inputs:
        if (
            "pixel_values" not in inputs
            or "image_grid_thw" not in inputs
            or inputs.image_grid_thw.shape != (1, 3)
        ):
            raise ValueError("expected one image with its patch grid")
        patches = inputs.image_grid_thw.prod()
        valid &= (inputs.image_grid_thw > 0).all() & (patches == inputs.pixel_values.size(0))
        image_tokens = patches // (config.vision_config.spatial_merge_size**2)
    if "input_features" in inputs or "feature_attention_mask" in inputs:
        if "input_features" not in inputs or "feature_attention_mask" not in inputs:
            raise ValueError("expected audio features and their mask")
        mask = inputs.feature_attention_mask
        if mask.shape != (1, inputs.input_features.size(-1)):
            raise ValueError("expected one audio clip")
        audio_tokens = ((mask.sum() + 1) // 2) // 2
    valid &= (ids == config.image_token_index).sum() == image_tokens
    valid &= (ids == config.audio_token_index).sum() == audio_tokens
    if not valid.item():
        raise ValueError("expected unpadded tokens with matching media features")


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
        diffusion="step",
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
        if capacity is None:
            capacity = inputs.input_ids.size(1)
        validate_limits(capacity, text_limit, code_limit, first_window, window, diffusion)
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
                    wave.capture(diffusion)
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
            validate_prompt(inputs, self.device, self.thinker.length, self.model.thinker.config)
            self.streams[0].wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.streams[0]):
                self.thinker.prepare(self.model.thinker, inputs)
                self.talker.prepare()
            self.streams[0].synchronize()
            self._prepared = True
        finally:
            self._lock.release()

    def run(
        self, on_text, on_audio, *, schedule="overlap", speech_budget=None, replay_streams=3
    ):
        """Deliver token IDs and owned 24 kHz float32 chunks on this thread.

        Callbacks run on the progress path. Keep them short. Raising from a
        callback stops submission, drains outstanding work and re-raises here.
        Times in the returned dict count milliseconds from native submission.
        Choose "overlap" to start both consumers early, "text-first" to
        defer speech until the text is complete or "serial" to wait at
        both boundaries. An optional speech_budget limits Talker steps
        including EOS for this request without resizing the captured graphs.
        Use one replay stream for all stages, two to isolate the renderer,
        or three to run each stage on its own stream.
        """
        if schedule not in SCHEDULES:
            raise ValueError(f"expected one of {SCHEDULES}")
        views = bind_replays(replay_streams, *self._graphs)
        limits = _Limits.from_buffer_copy(self._limits)
        if speech_budget is not None:
            if not isinstance(speech_budget, int) or not 2 <= speech_budget <= limits.codes:
                raise ValueError(f"speech_budget must be an integer from 2 to {limits.codes}")
            limits.codes = speech_budget
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("this session is already running")
        try:
            if not self._prepared:
                raise RuntimeError("prepare a valid prompt before running this session")
            with torch.cuda.device(self.device):
                return self._deliver(
                    on_text, on_audio, SCHEDULES.index(schedule), limits, views
                )
        finally:
            self._lock.release()

    def _deliver(self, on_text, on_audio, schedule, limits, views):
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
        result = self._run(limits, *views, text, audio, schedule, times, message, len(message))
        if errors:
            raise errors[0]
        if result:
            raise RuntimeError(message.value.decode())
        return {name: getattr(times, name) for name, _ in times._fields_}
