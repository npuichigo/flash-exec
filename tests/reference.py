"""Check sampled prefixes against Transformers. Use --random only for shape coverage."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from export import export

ap = argparse.ArgumentParser()
ap.add_argument("binary")
source = ap.add_mutually_exclusive_group(required=True)
source.add_argument("--random", action="store_true")
source.add_argument("--model", type=Path)
ap.add_argument("--weights", type=Path)
ap.add_argument("--boundary", action="store_true",
                help="exercise both sides of the 256-token attention dispatch in one graph")
args = ap.parse_args()

torch.manual_seed(2026)
torch.set_num_threads(8)

with tempfile.TemporaryDirectory() as temp, torch.inference_mode():
    if args.random:
        print("Random 0.6B geometry check only", flush=True)
        cfg = Qwen3Config(hidden_size=1024, intermediate_size=3072, head_dim=128,
                          num_attention_heads=16, num_key_value_heads=8, num_hidden_layers=28,
                          vocab_size=151936, tie_word_embeddings=True, rope_theta=1_000_000.,
                          rms_norm_eps=1e-6, max_position_embeddings=40960)
        model = Qwen3ForCausalLM(cfg).eval().bfloat16()
        weights = Path(temp) / "random.fxq"
        export(cfg.to_dict(), model.state_dict().__getitem__, weights)
        prompts = [[175, 32, 3, 545, 6181], [8599, 14351, 333]]
        length = 4
    else:
        from tokenizers import Tokenizer
        if not args.weights:
            ap.error("provide the exported --weights for --model")
        weights = args.weights
        tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        texts = ["The capital of France is", "The capital of Japan is",
                 "The first five positive integers are 1, 2, 3,",
                 "def square(x):\n    return"]
        prompts = [tokenizer.encode(t, add_special_tokens=False).ids for t in texts]
        model = Qwen3ForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).eval()
        length = 16

    limits = ["2", "128", "8"]
    if args.boundary:
        # Fixed batch size across the switch, different positions per slot.
        # A cached decode graph must still select the kernel per row.
        prompts = [[32] * (size - len(ids)) + ids
                   for size, ids in zip((253, 257, 254, 256), prompts)]
        limits = ["2", "288", "512"]
    data = "".join(f"{length} " + " ".join(map(str, ids)) + "\n" for ids in prompts)
    result = subprocess.run([args.binary, weights, *limits], input=data,
                            capture_output=True, text=True, timeout=180)
    if result.returncode:
        raise RuntimeError(result.stderr)
    rows = [json.loads(row)["ids"] for row in result.stdout.splitlines()]
    assert len(rows) == len(prompts)
    gaps = []
    for prompt, ids in zip(prompts, rows):
        assert len(ids) == length
        if not args.random:
            print(tokenizer.decode(prompt[-24:] + ids))
        # Score every choice on the prefix the engine actually saw.
        logits = model(torch.tensor([prompt + ids[:-1]]), use_cache=False).logits[0, -length:].float()
        chosen = logits[torch.arange(length), ids]
        gaps.extend((logits.amax(-1) - chosen).tolist())
    print(f"reference greedy choices {gaps.count(0.)}/{len(gaps)}, worst logit gap {max(gaps):.4g}")
    if not torch.isfinite(torch.tensor(gaps)).all() or max(gaps) > 1.0:
        raise AssertionError("large departure from the BF16 reference, inspect outputs")
