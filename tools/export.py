"""Pack BF16 Qwen3 checkpoints with shared or separate vocabulary weights."""
import argparse
import json
import struct
from contextlib import ExitStack
from pathlib import Path


def export(config, get, target):
    import torch

    c = config
    rope = c.get("rope_parameters") or {}
    tied = c["tie_word_embeddings"]
    if (c["model_type"] != "qwen3" or not isinstance(tied, bool) or
            c["head_dim"] != 128 or c["hidden_act"] != "silu" or
            c.get("attention_bias") or c["rms_norm_eps"] != 1e-6 or
            c.get("sliding_window") or c.get("rope_scaling") or
            rope.get("rope_type", "default") != "default" or
            rope.get("rope_theta", c.get("rope_theta")) != 1_000_000):
        raise ValueError("expected Qwen3 with full attention and default 1M RoPE")
    h, f, a, k, layers, v = (c[key] for key in (
        "hidden_size", "intermediate_size", "num_attention_heads",
        "num_key_value_heads", "num_hidden_layers", "vocab_size"))
    with open(target, "wb") as out:
        out.write(struct.pack("<4s6I", b"FXQ1" if tied else b"FXQ2", h, f, a, k, layers, v))

        def put(name, *shape):
            prefix = "" if name == "lm_head" else "model."
            w = get(prefix + name + ".weight")
            if tuple(w.shape) != shape or w.dtype != torch.bfloat16:
                raise ValueError(f"{name} expected BF16 {shape}, got {w.dtype} {w.shape}")
            w.detach().cpu().contiguous().view(torch.int16).numpy().tofile(out)

        put("embed_tokens", v, h)
        for i in range(layers):
            p = f"layers.{i}."
            put(p + "input_layernorm", h)
            for name, heads in (("q", a), ("k", k), ("v", k)):
                put(p + f"self_attn.{name}_proj", heads * 128, h)
            for name in ("q", "k"):
                put(p + f"self_attn.{name}_norm", 128)
            put(p + "self_attn.o_proj", h, a * 128)
            put(p + "post_attention_layernorm", h)
            for name in ("gate", "up"):
                put(p + f"mlp.{name}_proj", f, h)
            put(p + "mlp.down_proj", h, f)
        put("norm", h)
        if not tied:
            put("lm_head", v, h)


def export_snapshot(snapshot, target):
    from safetensors import safe_open
    config = json.loads((snapshot / "config.json").read_text())
    single = snapshot / "model.safetensors"
    with ExitStack() as stack:
        if single.is_file():
            weights = stack.enter_context(safe_open(single, framework="pt"))
            export(config, weights.get_tensor, target)
        else:
            index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
            shards = {}
            for name in set(index.values()):
                if Path(name).name != name or not name.endswith(".safetensors"):
                    raise ValueError("expected a local safetensors shard")
                shards[name] = stack.enter_context(safe_open(snapshot / name, framework="pt"))
            export(config, lambda key: shards[index[key]].get_tensor(key), target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    export_snapshot(args.snapshot, args.target)
