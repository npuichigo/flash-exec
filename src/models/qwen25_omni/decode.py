"""Capture one BF16 decode step directly against the batcher's KV slots."""

import ctypes as ct
import math

import torch

from .kernels import operation

# Hidden width -> (query heads, head size, multimodal rotary sections).
_LAYOUTS = {896: (14, 64, (16, 16, 0)), 2048: (16, 128, (16, 24, 24))}


class CudaDecode:
    """Use the model's projections and MLPs without changing its prompt path."""

    def __init__(self, model, cache):
        self.model = model
        self.cache = cache
        self.device = cache.keys.device
        self.width = model.config.hidden_size
        if self.width not in _LAYOUTS or model.training or self.device.type != "cuda":
            raise ValueError(
                "CUDA decode requires a Qwen2.5-Omni-3B decoder in evaluation mode"
            )
        heads, self.dim, sections = _LAYOUTS[self.width]
        self.slots, self.capacity = cache.keys.shape[1:3]
        if not model.layers or not 1 <= self.capacity <= 32768:
            raise ValueError("invalid decoder cache capacity or layer count")
        shape = (len(model.layers), self.slots, self.capacity, 2, self.dim)
        self._check(shape, cache.keys, cache.values)
        for layer in model.layers:
            attn = layer.self_attn
            if (
                attn.num_heads != heads
                or attn.head_dim != self.dim
                or attn.num_key_value_heads != 2
                or attn.scaling != self.dim**-0.5
                or attn.sliding_window is not None
                or tuple(attn.rope_scaling.get("mrope_section", ())) != sections
            ):
                raise ValueError("unsupported CUDA decode attention layout")
        self.attend = operation("decode", 11, [ct.c_int] * 3)
        self.add_norm = operation("add_norm", 5, [ct.c_int, ct.c_int, ct.c_float])

    def _check(self, shape, *tensors, dtype=torch.bfloat16):
        # Validate the pointers once when building graphs. The batch driver
        # supplies slot IDs and positions on replay, without a device readback.
        for t in tensors:
            if (
                t.shape != shape
                or t.dtype != dtype
                or t.device != self.device
                or not t.is_contiguous()
                or t.data_ptr() % 16
            ):
                raise ValueError(
                    f"CUDA decode expected aligned contiguous {dtype} tensor {shape}"
                )

    def _residual(self, x, change, norm, stream):
        self._check(x.shape, change)
        self._check((self.width,), norm.weight)
        epsilon = norm.variance_epsilon
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("CUDA decode requires a positive RMSNorm epsilon")
        residual, normalized = torch.empty_like(x), torch.empty_like(x)
        status = self.add_norm(
            x.data_ptr(),
            change.data_ptr(),
            norm.weight.data_ptr(),
            residual.data_ptr(),
            normalized.data_ptr(),
            x.size(0),
            self.width,
            epsilon,
            stream,
        )
        if status:
            raise RuntimeError(f"CUDA residual RMSNorm failed with error {status}")
        return residual, normalized

    def __call__(self, x, slots, rows, starts, positions):
        n = x.size(0)
        self._check((n, 1, self.width), x)
        slots, rows = slots.contiguous(), rows.contiguous()
        self._check((n,), slots, rows, dtype=torch.long)
        self._check((self.slots,), starts, dtype=torch.long)
        cosine, sine = (z.contiguous() for z in self.model.rotary_emb(x, positions))
        self._check((3, n, 1, self.dim), cosine, sine)
        stream = torch.cuda.current_stream(self.device).cuda_stream

        layers = self.model.layers
        y = layers[0].input_layernorm(x)
        for i, layer in enumerate(layers):
            attn = layer.self_attn
            q, k, v = attn.q_proj(y), attn.k_proj(y), attn.v_proj(y)
            self._check(x.shape, q)
            self._check((n, 1, 2 * self.dim), k, v)
            out = torch.empty_like(q)
            status = self.attend(
                q.data_ptr(),
                k.data_ptr(),
                v.data_ptr(),
                cosine.data_ptr(),
                sine.data_ptr(),
                self.cache.keys[i].data_ptr(),
                self.cache.values[i].data_ptr(),
                slots.data_ptr(),
                rows.data_ptr(),
                starts.data_ptr(),
                out.data_ptr(),
                n,
                self.capacity,
                self.dim,
                stream,
            )
            if status:
                raise RuntimeError(f"CUDA slot attention failed with error {status}")

            # Each residual feeds the next sublayer and its normalized input.
            x, post = self._residual(
                x, attn.o_proj(out), layer.post_attention_layernorm, stream
            )
            following = (
                layers[i + 1].input_layernorm if i + 1 < len(layers) else self.model.norm
            )
            x, y = self._residual(x, layer.mlp(post), following, stream)
        return y
