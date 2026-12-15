"""Optional FP32 CUDA activation for the Token2Wav BigVGAN vocoder."""

import ctypes as ct

import torch

from .kernels import operation

ACTIVATIONS = ("torch", "cuda")


class FilteredSnake(torch.nn.Module):
    """Fuse interpolation, SnakeBeta and decimation for one trained channel bank."""

    def __init__(self, layer, kernel):
        super().__init__()
        from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
            SnakeBeta,
            TorchActivation1d,
        )

        if not isinstance(layer, TorchActivation1d) or not isinstance(layer.act, SnakeBeta):
            raise TypeError("expected the Qwen2.5-Omni SnakeBeta activation")
        up, down, act = layer.upsample, layer.downsample, layer.act
        if (
            (up.ratio, up.stride, down.stride) != (2, 2, 2)
            or (up.pad, up.pad_left, up.pad_right) != (5, 15, 15)
            or (down.pad_left, down.pad_right) != (5, 6)
            or up.filter.shape != (1, 1, 12)
            or down.filter.shape != (1, 1, 12)
            or act.alpha.ndim != 1
            or act.beta.shape != act.alpha.shape
            or not act.alpha.is_cuda
            or any(
                t.dtype != torch.float32 or t.device != act.alpha.device
                for t in (act.alpha, act.beta, up.filter, down.filter)
            )
        ):
            raise ValueError("unsupported Qwen2.5-Omni resampling parameters")
        self.kernel = kernel
        frequency = act.alpha.exp()
        gain = (act.beta.exp() + act.no_div_by_zero).reciprocal()
        self.register_buffer("params", torch.stack((frequency, gain), dim=1))
        self.register_buffer("up", up.filter.contiguous())
        self.register_buffer("down", down.filter.contiguous())

    def forward(self, x):
        if (
            x.ndim != 3
            or x.size(1) != self.params.size(0)
            or not x.numel()
            or x.device != self.params.device
            or x.dtype != torch.float32
            or self.params.dtype != torch.float32
        ):
            raise ValueError("expected FP32 vocoder input with matching channels and device")
        x = x.contiguous()
        y = torch.empty_like(x)
        stream = torch.cuda.current_stream(x.device)
        status = self.kernel(
            x.data_ptr(),
            y.data_ptr(),
            self.params.data_ptr(),
            self.up.data_ptr(),
            self.down.data_ptr(),
            *x.shape,
            stream.cuda_stream,
        )
        if status:
            raise RuntimeError(f"SnakeBeta activation failed with CUDA error {status}")
        return y


@torch.no_grad()
def prepare_vocoder(net):
    """Check every activation before replacing any of them."""
    if net.training:
        raise ValueError("expected a vocoder in evaluation mode")
    kernel = operation("snake", 5, [ct.c_int] * 3)
    targets = [
        (f"resblocks.{i}.activations.{j}", layer)
        for i, block in enumerate(net.resblocks)
        for j, layer in enumerate(block.activations)
    ]
    targets.append(("activation_post", net.activation_post))
    packed = [(name, FilteredSnake(layer, kernel)) for name, layer in targets]
    for name, activation in packed:
        net.set_submodule(name, activation)
