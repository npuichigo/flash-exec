"""Capture a fixed-address Talker and causal speech codec on separate streams."""

import torch
from qwen_tts import Qwen3TTSModel

from .batching import Graph, widths
from .runtime import Generator, Wave
from .talk import Talker, capture
from .torch_graph import Replay, upstream


class TorchModel:
    def __init__(self, path, device):
        self.device = torch.device("cuda", device)
        with torch.cuda.device(self.device):
            self.module = Qwen3TTSModel.from_pretrained(
                str(path),
                device_map=str(self.device),
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                local_files_only=True,
            ).model.eval()
            torch.cuda.synchronize()

    @torch.inference_mode()
    def capture(self, capacity, limit, first, chunk, sample):
        with torch.cuda.device(self.device):
            return Graphs(self, capacity, limit, first, chunk, sample)

    @torch.inference_mode()
    def capture_batch(self, slots, *, capacity, limit, first, chunk, sample, mix_prompts=False):
        if mix_prompts:
            raise ValueError("mixed prompt batches require the native CUDA backend")
        with torch.cuda.device(self.device):
            return BatchGraphs(self, slots, capacity, limit, first, chunk, sample)


def _windows(first, chunk, limit):
    maximum = min(limit, 72 + chunk)
    return sorted(
        {
            maximum,
            min(first, limit),
            *(i for i in (4, 8, 16, 32, 64) if first < i < maximum),
        }
    )


class Window:
    """Decode the available prefix. Static right padding never reads a future code."""

    def __init__(self, decoder, codes, width):
        self.span = torch.tensor([0, 1], dtype=torch.long, pin_memory=True)
        self.device_span = self.span.to(codes.device)
        self.indices = torch.arange(width, device=codes.device)
        self.pcm = torch.empty(width * 1920, device="cpu", pin_memory=True, dtype=torch.float32)

        def render():
            span = self.device_span.copy_(self.span, non_blocking=True)
            rows = torch.minimum(self.indices + span[0], span[1] - 1)
            features = codes.index_select(0, rows).T[None]
            self.pcm.copy_(decoder(features).float().flatten(), non_blocking=True)

        self.graph = capture(render)
        self.handle = Wave(
            torch.cuda.current_stream().cuda_stream,
            self.graph.raw_cuda_graph_exec(),
            self.span.data_ptr(),
            self.pcm.data_ptr(),
            width,
            72,
        )


class Graphs:
    def __init__(self, model, capacity, limit, first, chunk, sample):
        self.model = model
        self.speech = torch.cuda.Stream()
        self.audio = torch.cuda.Stream()
        with torch.cuda.stream(self.speech):
            self.stage = Talker(model.module.talker, capacity, limit, sample)
            self.stage.capture()
            self.stage.codes.zero_()
            self.talker = Generator(
                self.speech.cuda_stream,
                self.stage.begin.raw_cuda_graph_exec(),
                self.stage.next.raw_cuda_graph_exec(),
                self.stage.host.data_ptr(),
            )
        self.speech.synchronize()
        with torch.cuda.stream(self.audio):
            decoder = model.module.speech_tokenizer.model.decoder
            self.windows = [
                Window(decoder, self.stage.codes[0], w) for w in _windows(first, chunk, limit)
            ]
            self.waves = (Wave * len(self.windows))(*(w.handle for w in self.windows))
        self.audio.synchronize()

    def activate(self):
        return torch.cuda.device(self.model.device)

    @torch.inference_mode()
    def prepare(self, words, codes, draws, *, slot=0):
        with torch.cuda.stream(self.speech):
            self.stage.prepare(words, codes, draws, slot)


class BatchGraphs(Graphs):
    mixed = None
    history = 72

    @torch.inference_mode()
    def prepare(self, words, codes, draws, *, slot):
        with torch.cuda.stream(self.inputs):
            self.stage.prepare(words, codes, draws, slot)
        self.inputs.synchronize()

    @torch.inference_mode()
    def prepare_many(self, group):
        with torch.cuda.stream(self.inputs):
            self.stage.prepare_many(group)
        self.inputs.synchronize()

    def __init__(self, model, slots, capacity, limit, first, chunk, sample):
        self.model = model
        self.speech = torch.cuda.Stream()
        self.audio = torch.cuda.Stream()
        self.captures = []
        self.inputs = torch.cuda.Stream()
        with torch.cuda.stream(self.speech):
            self.stage = Talker(model.module.talker, capacity, limit, sample, slots * 2)
            for n in widths(slots):
                self.captures.append(Replay(0, 0, n, self.stage.prompt))
                self.captures.append(Replay(0, 1, n, self.stage.frame, position=1))
            self.stage.codes.zero_()
        self.speech.synchronize()
        with torch.cuda.stream(self.audio):
            decoder = model.module.speech_tokenizer.model.decoder
            self.indices = {
                w: torch.arange(w, device=model.device) for w in _windows(first, chunk, limit)
            }
            for w, indices in self.indices.items():

                def render(begin, end, slots, indices=indices):
                    rows = torch.minimum(begin[:, None] + indices, end[:, None] - 1)
                    source = upstream(slots, self.stage.codes)
                    features = self.stage.codes[source[:, None], rows].transpose(1, 2)
                    return decoder(features).float()

                for n in widths(slots):
                    self.captures.append(Replay(1, w, n, render, samples=w * 1920))
        self.audio.synchronize()
        self.graphs = (Graph * len(self.captures))(*(g.handle for g in self.captures))
