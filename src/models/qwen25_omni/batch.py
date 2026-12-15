"""Continuous batching for the Thinker, Talker and windowed Token2Wav."""

from itertools import pairwise

import torch
import torch.nn.functional as F
from transformers import BatchFeature

from . import batching
from .cache import Talker, Thinker
from .decode import CudaDecode
from .decoder import encode
from .runtime import SCHEDULES, _Limits, _Timings, validate_limits, validate_prompt
from .torch_graph import Replay
from .waveform import Waveform


def collate(prompts, capacity):
    """Left-pad text, pack the images and right-pad only the audio features."""
    result = BatchFeature()
    for key in ("input_ids", "attention_mask"):
        result[key] = torch.cat(
            [F.pad(p[key], (capacity - p[key].size(1), 0)) for p in prompts]
        )
    for key in ("pixel_values", "image_grid_thw"):
        values = [p[key] for p in prompts if key in p]
        if values:
            result[key] = torch.cat(values)
    for key in ("input_features", "feature_attention_mask"):
        values = [p[key] for p in prompts if key in p]
        if values:
            length = max(t.size(-1) for t in values)
            result[key] = torch.cat([F.pad(t, (0, length - t.size(-1))) for t in values])
    return result


class Graphs:
    @torch.inference_mode()
    def __init__(
        self,
        model,
        slots,
        capacity,
        limits,
        speaker,
        seed,
        diffusion,
        waveform_shapes,
        decode_attention="sdpa",
    ):
        self.model = model
        self.device = model.thinker.device
        voice = model.speaker_map[speaker]
        self.captures = []
        self.inputs = torch.cuda.Stream(device=self.device)
        self.streams = [torch.cuda.Stream(device=self.device) for _ in range(3)]
        self.streams[0].wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.streams[0]):
            # Widths between buckets use disjoint padding slots. Padded
            # lanes can never touch an inactive or in-flight request.
            self.thinker = Thinker(model, slots * 2, capacity, limits.text, limits.codes, voice)
            self.talker = Talker(model.talker, self.thinker, slots * 2, limits.codes, seed)
        self.streams[0].synchronize()
        for stage, decoder in enumerate((self.thinker, self.talker)):
            with torch.cuda.stream(self.streams[stage]):
                if decode_attention == "cuda":
                    decoder.decode = CudaDecode(decoder.model, decoder.cache)
                for lanes in batching.widths(slots):
                    self.captures.append(Replay(stage, 0, lanes, decoder.prompt))
                    self.captures.append(Replay(stage, 1, lanes, decoder.step, position=1))
            self.streams[stage].synchronize()
        with torch.cuda.stream(self.streams[2]):
            for width, rows in waveform_shapes:
                for lanes in batching.widths(rows):
                    wave = Waveform(
                        model.token2wav, self.talker.codes, voice, width, seed, lanes
                    )
                    wave.capture(diffusion)
                    wave.bind(width, lanes)
                    self.captures.append(wave)
        self.streams[2].synchronize()
        self.graphs = (batching.Graph * len(self.captures))(*(c.handle for c in self.captures))

    def activate(self):
        return torch.cuda.device(self.device)

    def prepare(self, prompt, event, *, slot):
        self.prepare_many([(slot, (prompt, event))])

    @torch.inference_mode()
    def prepare_many(self, group):
        # Publish a slot only after all writes to it are complete. This
        # stream belongs to the preparation worker. Live decoders on the
        # other streams need no dependencies on an incoming prompt.
        stream = self.inputs
        with torch.cuda.stream(stream):
            prompts = []
            for _, (prompt, event) in group:
                stream.wait_event(event)
                for value in prompt.values():
                    if isinstance(value, torch.Tensor) and value.is_cuda:
                        value.record_stream(stream)
                prompts.append(prompt)
            inputs = collate(prompts, self.thinker.length)
            slots = self.thinker.first.new_tensor([i for i, _ in group])
            positions, embeddings, text_only = encode(self.model.thinker, inputs)
            lengths = inputs.attention_mask.sum(-1)
            self.thinker.prepare(slots, lengths, positions, embeddings, text_only)
            self.talker.prepare(slots, positions)
        stream.synchronize()


class Batcher(batching.Batcher):
    """Share one model across live multimodal requests on a single device."""

    def __init__(
        self,
        model,
        max_batch,
        max_pending,
        trace,
        *,
        capacity=256,
        speaker="Chelsie",
        seed=42,
        text_limit=128,
        code_limit=1024,
        first_window=48,
        window=96,
        diffusion="step",
        replay_streams=3,
        decode_attention="sdpa",
        waveform_max_batch=None,
        waveform_batch_budget=None,
        wider_windows=(),
    ):
        validate_limits(capacity, text_limit, code_limit, first_window, window, diffusion)
        if decode_attention not in ("sdpa", "cuda"):
            raise ValueError("decode_attention must be sdpa or cuda")
        windows = (window, *wider_windows)
        if any(
            not isinstance(width, int) or not prev < width <= 32768
            for prev, width in pairwise(windows)
        ):
            raise ValueError("wider_windows must increase from window up to 32768")
        if waveform_max_batch is not None and (
            type(waveform_max_batch) is not int or not 1 <= waveform_max_batch <= 64
        ):
            raise ValueError("waveform_max_batch must be an integer from 1 to 64")
        if waveform_batch_budget is not None and (
            not isinstance(waveform_batch_budget, int) or waveform_batch_budget < windows[-1]
        ):
            raise ValueError("waveform_batch_budget must fit the largest window")
        self.device = model.thinker.device
        self.capacity = capacity
        self.config = model.thinker.config
        self.code_limit = code_limit
        limits = _Limits(text_limit, code_limit, first_window, window)

        def capture(slots):
            shapes = []
            limit = min(slots, waveform_max_batch or slots)
            for width in dict.fromkeys((first_window, *windows)):
                rows = limit
                if waveform_batch_budget is not None:
                    rows = min(rows, waveform_batch_budget // width)
                shapes.append((width, rows))

            with torch.cuda.device(self.device):
                graphs = Graphs(
                    model,
                    slots,
                    capacity,
                    limits,
                    speaker,
                    seed,
                    diffusion,
                    shapes,
                    decode_attention=decode_attention,
                )
            return graphs, limits

        super().__init__(
            max_batch,
            max_pending,
            trace,
            capture,
            code_limit,
            ("thinker", "talker", "waveform"),
            _Timings,
            replay_streams,
        )

    def submit(self, inputs, on_text, on_audio, *, speech_budget=None, schedule="overlap"):
        """Choose overlap, text-first or serial for this prompt's text and audio streams."""
        if schedule not in SCHEDULES:
            raise ValueError(f"expected one of {SCHEDULES}")
        validate_prompt(inputs, self.device, self.capacity, self.config)
        if not callable(on_text):
            raise TypeError("a text callback is required")
        budget = self.code_limit if speech_budget is None else speech_budget
        ready = torch.cuda.current_stream(self.device).record_event()
        return self._service.submit(
            (inputs, ready), budget, SCHEDULES.index(schedule), on_audio, on_text
        )
