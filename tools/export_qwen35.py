"""Pack the text backbone and single MTP head from Qwen3.5-0.8B."""
import argparse
import contextlib
import json
from pathlib import Path
import struct
import tempfile


def export(snapshot: Path, target: Path):
    import torch
    from safetensors import safe_open

    config = json.loads((snapshot / "config.json").read_text())
    cfg = config.get("text_config", {})
    required = dict(hidden_size=1024, intermediate_size=3584, num_hidden_layers=24,
                    vocab_size=248320, head_dim=256, num_attention_heads=8,
                    num_key_value_heads=2, full_attention_interval=4,
                    linear_num_key_heads=16, linear_num_value_heads=16,
                    linear_key_head_dim=128, linear_value_head_dim=128,
                    linear_conv_kernel_dim=4, mtp_num_hidden_layers=1,
                    mtp_use_dedicated_embeddings=False,
                    tie_word_embeddings=True, attention_bias=False, attn_output_gate=True,
                    rms_norm_eps=1e-6, hidden_act="silu")
    rope = cfg.get("rope_parameters", {})
    layers = (["linear_attention"] * 3 + ["full_attention"]) * 6
    if (config.get("model_type") != "qwen3_5" or cfg.get("layer_types") != layers
            or any(cfg.get(k) != v for k, v in required.items())
            or rope.get("rope_type") != "default" or rope.get("rope_theta") != 10_000_000
            or rope.get("partial_rotary_factor") != 0.25):
        raise ValueError("expected the Qwen3.5-0.8B text configuration with one MTP layer")

    with contextlib.ExitStack() as files:
        def open_shard(name):
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError("expected a safetensors filename in the snapshot directory")
            path = snapshot / name
            if path.resolve() == target.resolve():
                raise ValueError("checkpoint output must be separate from the source tensors")
            return files.enter_context(safe_open(path, framework="pt", device="cpu"))

        index_file = snapshot / "model.safetensors.index.json"
        if index_file.exists():
            index = json.loads(index_file.read_text())["weight_map"]
            shards = {name: open_shard(name) for name in set(index.values())}

            def get(key):
                return shards[index[key]].get_tensor(key)
        else:
            get = open_shard("model.safetensors").get_tensor

        output = files.enter_context(tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=target.name + ".", delete=False))
        partial = Path(output.name)

        def tensor(name, shape, dtype=torch.bfloat16):
            value = get(name)
            if tuple(value.shape) != shape or value.dtype != dtype:
                raise ValueError(f"{name} expected {dtype} with shape {shape}")
            return value

        def write(x):
            x.contiguous().view(torch.int16).numpy().tofile(output)

        def layer(prefix, linear):
            def weight(name, *shape):
                write(tensor(prefix + name + ".weight", shape))

            weight("input_layernorm", 1024)
            if linear:
                p = prefix + "linear_attn."
                for key, size in (("qkv", 6144), ("z", 2048), ("b", 16), ("a", 16)):
                    write(tensor(p + "in_proj_" + key + ".weight", (size, 1024)))
                conv = tensor(p + "conv1d.weight", (6144, 1, 4))
                write(conv[:, 0, :].T)
                write(tensor(p + "A_log", (16,), torch.float32))
                write(tensor(p + "dt_bias", (16,)).float())
                write(tensor(p + "norm.weight", (128,), torch.float32))
                weight("linear_attn.out_proj", 1024, 2048)
            else:
                weight("self_attn.q_proj", 4096, 1024)
                weight("self_attn.k_proj", 512, 1024)
                weight("self_attn.v_proj", 512, 1024)
                weight("self_attn.q_norm", 256)
                weight("self_attn.k_norm", 256)
                weight("self_attn.o_proj", 1024, 2048)
            weight("post_attention_layernorm", 1024)
            weight("mlp.gate_proj", 3584, 1024)
            weight("mlp.up_proj", 3584, 1024)
            weight("mlp.down_proj", 1024, 3584)

        try:
            output.write(struct.pack("<4sIII", b"FX35", 1, 24, 248320))
            text = "model.language_model."
            write(tensor(text + "embed_tokens.weight", (248320, 1024)))
            for i, kind in enumerate(layers):
                layer(f"{text}layers.{i}.", kind == "linear_attention")
            write(tensor(text + "norm.weight", (1024,)))
            write(tensor("mtp.pre_fc_norm_embedding.weight", (1024,)))
            write(tensor("mtp.pre_fc_norm_hidden.weight", (1024,)))
            write(tensor("mtp.fc.weight", (1024, 2048)))
            layer("mtp.layers.0.", False)
            write(tensor("mtp.norm.weight", (1024,)))
            output.close()
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    export(args.snapshot, args.target)
