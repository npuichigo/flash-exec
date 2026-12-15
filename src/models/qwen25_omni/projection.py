"""Tensor Core projections and local attention for the Qwen2.5-Omni flow network."""

import ctypes as ct
from pathlib import Path

import torch

PROJECTIONS = ("fp32", "split-bf16")


def _operation(name, pointers, sizes):
    library = ct.CDLL(str(Path(__file__).with_name("_pipeline.so")))
    try:
        operation = getattr(library, "flash_omni_" + name)
    except AttributeError as exc:
        raise RuntimeError(
            "split-bf16 needs FLASH_EXEC_BACKEND=cuda or hopper and CUDA 12.8 or newer"
        ) from exc
    operation.argtypes = [ct.c_void_p] * pointers + sizes + [ct.c_void_p]
    operation.restype = ct.c_int
    return operation


def expansion_kernel():
    return _operation("expand", 2, [ct.c_size_t, ct.c_int])


def expand_rows(x, kernel):
    """Represent each FP32 row by three BF16 residuals in one contiguous allocation."""
    if (
        x.dtype != torch.float32
        or not x.is_cuda
        or x.size(-1) not in (1024, 2048)
        or not x.numel()
    ):
        raise ValueError("expected FP32 DiT rows on CUDA")
    x = x.contiguous()
    if x.data_ptr() % 16:
        x = x.clone()
    width = x.size(-1)
    packed = x.new_empty((x.numel() // width, 3 * width), dtype=torch.bfloat16)
    stream = torch.cuda.current_stream(x.device)
    status = kernel(x.data_ptr(), packed.data_ptr(), x.numel(), width, stream.cuda_stream)
    if status:
        raise RuntimeError(f"DiT row expansion failed with CUDA error {status}")
    return packed


class SplitLinear(torch.nn.Module):
    """Keep the individual PyTorch projections callable with the same packed weights."""

    def __init__(self, packed, bias, kernel):
        super().__init__()
        self.kernel = kernel
        self.register_buffer("packed", packed)
        self.register_buffer("bias", bias)

    def project(self, rows):
        return torch.mm(rows, self.packed.T, out_dtype=torch.float32)

    def forward(self, x):
        projected = self.project(expand_rows(x, self.kernel))
        return (projected + self.bias).view(*x.shape[:-1], -1)


class SplitBlocks:
    """Capture projections with their adjacent operations. Only the scratch state h changes."""

    def __init__(self):
        self.normalize = _operation("norm", 5, [ct.c_int])
        self.attend = _operation("attention", 5, [ct.c_int] * 3)
        self.activate = _operation("gelu", 3, [ct.c_int])

    def __call__(self, blocks, h, params, positions):
        batch, frames, width = h.shape
        rows = batch * frames
        if (
            width != 1024
            or not h.is_cuda
            or not 0 < rows < 2**30
            or params.shape != (6 * len(blocks) + 2, 1, 1, width)
            or len(positions) != 2
            or any(p.shape != (batch, frames, 64) for p in positions)
            or any(
                x.dtype != torch.float32 or x.device != h.device or not x.is_contiguous()
                for x in (h, params, *positions)
            )
        ):
            raise ValueError("unexpected Qwen2.5-Omni diffusion inputs")
        stream = torch.cuda.current_stream(h.device).cuda_stream

        def launch(op, inputs, features, *sizes):
            packed = h.new_empty((rows, 3 * features), dtype=torch.bfloat16)
            args = [x.data_ptr() if x is not None else None for x in inputs]
            status = op(*args, packed.data_ptr(), *sizes, stream)
            if status:
                raise RuntimeError(f"{op.__name__} failed with CUDA error {status}")
            return packed

        # Each pair of shift and scale follows the previous projection's gate.
        # Commit the previous residual while preparing the next projection.
        delta = bias = None
        for i, block in enumerate(blocks):
            start = i * 6
            modulation = params[max(0, start - 1) : start + 2]
            packed = launch(self.normalize, (h, delta, bias, modulation), width, rows)
            attn = block.attn
            qkv = torch.mm(packed, attn.split_qkv.T, out_dtype=torch.float32)
            neighbor = block.look_ahead_block - block.look_backward_block
            packed = launch(
                self.attend,
                (qkv, attn.split_bias, *positions),
                width,
                batch,
                frames,
                neighbor,
            )
            out = attn.to_out[0]
            delta = out.project(packed)
            modulation = params[start + 2 : start + 5]
            packed = launch(self.normalize, (h, delta, out.bias, modulation), width, rows)
            up, down = block.ff.ff[0], block.ff.ff[3]
            packed = launch(self.activate, (up.project(packed), up.bias), 2048, rows)
            delta, bias = down.project(packed), down.bias
        return h + params[-3] * (delta + bias).view_as(h)


def _validate(block, device):
    if (
        block.attn.heads != 16
        or (block.look_backward_block, block.look_ahead_block) not in ((0, 0), (1, 0), (0, 1))
        or any(
            not isinstance(layer, torch.nn.LayerNorm)
            or layer.eps != 1e-6
            or layer.elementwise_affine
            or layer.normalized_shape != (1024,)
            for layer in (block.attn_norm.norm, block.ff_norm)
        )
        or not isinstance(block.ff.ff[1], torch.nn.GELU)
        or block.ff.ff[1].approximate != "tanh"
    ):
        raise ValueError("unexpected Qwen2.5-Omni DiT block")
    shapes = {
        "attn.to_q": (1024, 1024),
        "attn.to_k": (1024, 1024),
        "attn.to_v": (1024, 1024),
        "attn.to_out.0": (1024, 1024),
        "ff.ff.0": (2048, 1024),
        "ff.ff.3": (1024, 2048),
    }
    for name, shape in shapes.items():
        layer = block.get_submodule(name)
        if (
            not isinstance(layer, torch.nn.Linear)
            or layer.weight.shape != shape
            or layer.bias is None
            or layer.bias.shape != (shape[0],)
            or any(
                t.dtype != torch.float32 or t.device != device
                for t in (layer.weight, layer.bias)
            )
        ):
            raise ValueError("unexpected Qwen2.5-Omni DiT projection")
        yield torch.all(layer.weight == layer.weight.bfloat16().float())


@torch.no_grad()
def prepare_projections(dit):
    """Pack the six dense maps evaluated at every diffusion substep."""
    kernel = expansion_kernel()
    split = SplitBlocks()
    device = next(dit.parameters()).device
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 8:
        raise RuntimeError(
            "split-bf16 requires a CUDA GPU with compute capability 8.0 or newer"
        )
    if dit.block_size != 24 or not dit.transformer_blocks or dit.training:
        raise ValueError("expected Qwen2.5-Omni DiT in evaluation mode")
    # The checkpoint loads BF16 parameters and promotes Token2Wav to float.
    # Check every matrix before replacing any layer.
    exact = [ok for block in dit.transformer_blocks for ok in _validate(block, device)]
    if not torch.stack(exact).all().item():
        raise ValueError("split-bf16 requires DiT weights exactly representable in BF16")
    for block in dit.transformer_blocks:
        attn = block.attn
        qkv = (attn.to_q, attn.to_k, attn.to_v)
        matrix = torch.cat([layer.weight for layer in qkv]).bfloat16().repeat(1, 3)
        bias = torch.cat([layer.bias for layer in qkv])
        attn.register_buffer("split_qkv", matrix, persistent=False)
        attn.register_buffer("split_bias", bias, persistent=False)
        # Each original PyTorch projection is a view into the joint allocation.
        for name, w, b in zip(("to_q", "to_k", "to_v"), matrix.chunk(3), bias.chunk(3)):
            setattr(attn, name, SplitLinear(w, b, kernel))
        for name in ("attn.to_out.0", "ff.ff.0", "ff.ff.3"):
            layer = block.get_submodule(name)
            w = layer.weight.bfloat16().repeat(1, 3)
            block.set_submodule(name, SplitLinear(w, layer.bias.detach().contiguous(), kernel))
    dit.split_blocks = split
