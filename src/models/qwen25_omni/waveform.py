"""Windowed Token2Wav. Each replay uses the same noise for shared context."""

import torch

from .decoder import capture


class Waveform:
    # Qwen2.5-Omni uses ten time points and the RK4 3/8 rule.
    steps = 9

    def __init__(self, token2wav, codes, speaker, size, seed):
        self.dit = token2wav.code2wav_dit_model
        self.vocoder = token2wav.code2wav_bigvgan_model
        self.codes = codes
        self.host_range = torch.tensor([0, 1], dtype=torch.long, pin_memory=True)
        self.span = self.host_range.to(codes.device)
        self.indices = torch.arange(size, device=codes.device)
        self.window = codes.new_zeros((1, size))
        frames = size * self.dit.repeats
        self.state = torch.zeros((1, frames, self.dit.mel_dim), device=codes.device)
        noise_shape = (max(size, codes.numel()), self.dit.repeats, self.dit.mel_dim)
        self.noise = torch.randn(noise_shape, generator=torch.Generator().manual_seed(seed)).to(
            codes.device
        )
        self.condition = speaker["cond"].to(self.state).unsqueeze(1).expand(1, frames, -1)
        self.reference = speaker["ref_mel"].to(self.state)
        self.index = codes.new_zeros(1)
        t = torch.linspace(0, 1, self.steps + 1, device=codes.device)
        self.time = t - (torch.cos(torch.pi / 2 * t) - 1 + t)
        self.pcm = torch.empty(size * 480, dtype=torch.float32, pin_memory=True)

    def begin(self):
        self.index.zero_()
        self.span.copy_(self.host_range, non_blocking=True)
        offsets = self.indices + self.span[0]
        # Only utterances shorter than one window need padding. Never
        # read a future code that the Talker might still be writing.
        valid = torch.minimum(offsets, self.span[1] - 1)
        self.window.copy_(self.codes.index_select(0, valid))
        self.state.copy_(self.noise.index_select(0, offsets).view_as(self.state))

    def velocity(self, t, x):
        pair = self.dit(
            hidden_states=x,
            condition_vector=self.reference,
            speaker_embedding=self.condition,
            quantized_code=self.window,
            time_step=t,
            apply_cfg=True,
        )
        conditioned, plain = pair.chunk(2)
        return conditioned + 0.5 * (conditioned - plain)

    def advance(self):
        t = self.time.index_select(0, self.index)
        self.index.add_(1)
        end = self.time.index_select(0, self.index)
        x, dt = self.state, end - t
        k1 = self.velocity(t, x)
        k2 = self.velocity(t + dt / 3, x + dt * k1 / 3)
        k3 = self.velocity(t + dt * (2 / 3), x + dt * (k2 - k1 / 3))
        k4 = self.velocity(end, x + dt * (k1 - k2 + k3))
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
        self.pcm.copy_(wave.view(-1), non_blocking=True)

    def capture(self):
        self.codes.zero_()
        self.start = capture(self.begin)
        self.step = capture(self.advance)
        self.end = capture(self.finish)
