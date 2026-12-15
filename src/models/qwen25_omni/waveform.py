"""Windowed Token2Wav. Each replay uses the same noise for shared context."""

import ctypes as ct

import torch

from .batching import Graph, Sequence
from .conditional import Conditional
from .conditioning import Velocity
from .decoder import capture
from .torch_graph import upstream


class Waveform:
    # Qwen2.5-Omni uses ten time points and the RK4 3/8 rule.
    steps = 9

    def __init__(self, token2wav, codes, speaker, size, seed, lanes=1):
        dit = token2wav.code2wav_dit_model
        self.vocoder = token2wav.code2wav_bigvgan_model
        self.codes = codes
        # The third word is a mapped stop flag. Never snapshot it with
        # the range, it may change while diffusion is running.
        self.control = torch.tensor([0, 1, 0], dtype=torch.long, pin_memory=True)
        if codes.ndim == 1:
            self.host_range = self.control[:2]
        else:
            self.host_range = torch.zeros(lanes, 3, dtype=torch.long, pin_memory=True)
            self.host_range[:, 1] = 1
            self.host_range[:, 2] = torch.arange(lanes)
        self.span = self.host_range.to(codes.device)
        self.indices = torch.arange(size, device=codes.device)
        self.window = codes.new_zeros((lanes, size))
        frames = size * dit.repeats
        self.state = torch.zeros((lanes, frames, dit.mel_dim), device=codes.device)
        noise_shape = (max(size, codes.size(-1)), dit.repeats, dit.mel_dim)
        self.noise = torch.randn(noise_shape, generator=torch.Generator().manual_seed(seed)).to(
            codes.device
        )
        self.index = codes.new_zeros(1)
        t = torch.linspace(0, 1, self.steps + 1, device=codes.device)
        self.time = t - (torch.cos(torch.pi / 2 * t) - 1 + t)
        self.velocity = Velocity(dit, self.time, speaker, self.state)
        self.pcm = torch.empty(lanes * size * 480, dtype=torch.float32, pin_memory=True)

    def bind(self, width, lanes):
        """Expose a batched window and, optionally, its stop boundary to C++."""
        self.sequence = Sequence(
            self.start.raw_cuda_graph_exec() if self.start is not None else None,
            self.end.raw_cuda_graph_exec() if self.end is not None else None,
            self.control[2].data_ptr() if self.conditional else None,
            self.steps if self.start is not None else 1,
        )
        self.handle = Graph(
            torch.cuda.current_stream().cuda_stream,
            self.step.raw_cuda_graph_exec(),
            self.host_range.data_ptr(),
            self.pcm.data_ptr(),
            2,
            width,
            lanes,
            width * 480,
            ct.pointer(self.sequence),
        )

    def begin(self):
        self.index.zero_()
        self.span.copy_(self.host_range, non_blocking=True)
        # Only utterances shorter than one window need padding. Never
        # read a future code that the Talker might still be writing.
        if self.codes.ndim == 1:
            offsets = self.indices + self.span[0]
            valid = torch.minimum(offsets, self.span[1] - 1)
            self.window.copy_(self.codes.index_select(0, valid))
        else:
            begin, end, slots = self.span.unbind(1)
            offsets = self.indices + begin[:, None]
            valid = torch.minimum(offsets, end[:, None] - 1)
            self.window.copy_(self.codes[upstream(slots, self.codes)[:, None], valid])
        self.state.copy_(self.noise.index_select(0, offsets.flatten()).view_as(self.state))
        self.velocity.begin(self.window)

    def advance(self):
        t = self.time.index_select(0, self.index)
        row = self.index * 4
        self.index.add_(1)
        end = self.time.index_select(0, self.index)
        x, dt = self.state, end - t
        k1 = self.velocity(row, x)
        k2 = self.velocity(row + 1, x + dt * k1 / 3)
        k3 = self.velocity(row + 2, x + dt * (k2 - k1 / 3))
        k4 = self.velocity(row + 3, x + dt * (k1 - k2 + k3))
        self.state.add_((k1 + 3 * (k2 + k3) + k4) * dt / 8)

    def finish(self):
        # The reference BigVGAN forward constructs a device scalar from
        # the CPU and calls .cpu(). Keep the floor constant and copy to
        # pinned memory so the entire operation can run in a CUDA graph.
        net = self.vocoder
        amplitude = self.state.transpose(1, 2).exp().clamp_min(10 ** (-115 / 20))
        db = amplitude.log10() * 20 - 20
        x = net.conv_pre(net.normalize_spectrogram(db, 1, -115))
        count = net.num_residual_blocks
        for i, up in enumerate(net.ups):
            x = up[0](x)
            blocks = range(i * count, (i + 1) * count)
            x = sum(net.resblocks[j](x) for j in blocks) / count
        wave = net.conv_post(net.activation_post(x)).clamp(-1, 1)
        if self.conditional:
            # The IF branch publishes directly into the mapped PCM buffer.
            self.device_pcm = wave.view(-1)
        else:
            self.pcm.copy_(wave.view(-1), non_blocking=True)

    def render(self):
        self.begin()
        for _ in range(self.steps):
            self.advance()
        self.finish()

    def capture(self, diffusion):
        self.codes.zero_()
        self.conditional = diffusion == "conditional"
        self.start = self.end = None
        if self.conditional:
            parts = tuple(
                capture(fn, keep=True) for fn in (self.begin, self.advance, self.finish)
            )
            self.step = Conditional(self, parts)
        elif diffusion == "window":
            self.step = capture(self.render)
        else:
            self.start = capture(self.begin)
            self.step = capture(self.advance)
            self.end = capture(self.finish)
