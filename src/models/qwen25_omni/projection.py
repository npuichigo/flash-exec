"""Optional Tensor Core projections for the Qwen2.5-Omni diffusion transformer."""

import ctypes as ct
from pathlib import Path

import torch

PROJECTIONS = ("fp32", "split-bf16")


def expansion_kernel():
    library = ct.CDLL(str(Path(__file__).with_name("_pipeline.so")))
    try:
        expand = library.flash_omni_expand
    except AttributeError as exc:
        raise RuntimeError(
            "split-bf16 needs FLASH_EXEC_BACKEND=cuda or hopper and CUDA 12.8 or newer"
        ) from exc
    expand.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_void_p]
    expand.restype = ct.c_int
    return expand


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
    """Replay one wide projection. Bias and output stay in FP32."""

    def __init__(self, layer, kernel):
        super().__init__()
        self.kernel = kernel
        self.register_buffer("packed", layer.weight.detach().bfloat16().repeat(1, 3))
        self.register_buffer("bias", layer.bias.detach())

    def forward(self, x):
        rows = expand_rows(x, self.kernel)
        projected = torch.mm(rows, self.packed.T, out_dtype=torch.float32)
        return (projected + self.bias).view(*x.shape[:-1], -1)


@torch.no_grad()
def prepare_projections(dit):
    """Pack only the six dense maps evaluated at every diffusion substep."""
    kernel = expansion_kernel()
    device = next(dit.parameters()).device
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 8:
        raise RuntimeError(
            "split-bf16 requires a CUDA GPU with compute capability 8.0 or newer"
        )
    targets = []
    for block in dit.transformer_blocks:
        for name in (
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_out.0",
            "ff.ff.0",
            "ff.ff.3",
        ):
            layer = block.get_submodule(name)
            if (
                not isinstance(layer, torch.nn.Linear)
                or layer.in_features not in (1024, 2048)
                or layer.weight.dtype != torch.float32
                or layer.bias is None
            ):
                raise ValueError("unexpected Qwen2.5-Omni DiT projection")
            targets.append((block, name, layer))

    # The pinned model loads BF16 parameters and promotes Token2Wav to
    # float. Check every matrix before replacing any of the layers.
    exact = [torch.all(m.weight == m.weight.bfloat16().float()) for _, _, m in targets]
    if not torch.stack(exact).all().item():
        raise ValueError("split-bf16 requires DiT weights exactly representable in BF16")
    for block, name, layer in targets:
        block.set_submodule(name, SplitLinear(layer, kernel))
