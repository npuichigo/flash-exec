"""Capture a fixed-address Talker and causal speech codec on separate streams."""

import torch
from qwen_tts import Qwen3TTSModel

from .runtime import Generator, Wave
from .talk import Talker, capture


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


class Window:
    """Decode the available prefix. Static right padding never reads a future code."""

    def __init__(self, decoder, codes, width):
        self.span = torch.tensor([0, 1], dtype=torch.long, pin_memory=True)
        span = self.span.to(codes.device)
        indices = torch.arange(width, device=codes.device)
        self.pcm = torch.empty(
            width * 1920, device="cpu", pin_memory=True, dtype=torch.float32
        )

        def render():
            span.copy_(self.span, non_blocking=True)
            rows = torch.minimum(indices + span[0], span[1] - 1)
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
            maximum = min(limit, 72 + chunk)
            widths = sorted(
                {
                    maximum,
                    min(first, limit),
                    *(i for i in (4, 8, 16, 32, 64) if first < i < maximum),
                }
            )
            self.windows = [Window(decoder, self.stage.codes, w) for w in widths]
            self.waves = (Wave * len(widths))(*(w.handle for w in self.windows))
        self.audio.synchronize()

    def activate(self):
        return torch.cuda.device(self.model.device)

    @torch.inference_mode()
    def prepare(self, words, codes, draws):
        with torch.cuda.stream(self.speech):
            self.stage.prepare(words, codes, draws)
