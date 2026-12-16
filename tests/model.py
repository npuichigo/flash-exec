"""Train a tiny Qwen3 to copy a prefix after a delimiter, then test cached decoding."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from export import export


torch.set_num_threads(2)
torch.manual_seed(41)
cfg = Qwen3Config(hidden_size=128, intermediate_size=256, head_dim=128,
                  num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=2,
                  vocab_size=64, tie_word_embeddings=True, rope_theta=1_000_000.,
                  rms_norm_eps=1e-6, max_position_embeddings=64)
cfg._attn_implementation = "eager"
model = Qwen3ForCausalLM(cfg)
prefixes = torch.tensor([[1, 2, 3], [4, 7, 6], [8, 2, 9], [11, 2, 9]])
prompts = torch.cat((prefixes, torch.full((4, 1), 42)), dim=1)
train = torch.cat((prompts, prefixes), dim=1)
opt = torch.optim.AdamW(model.parameters(), lr=0.002)
for _ in range(45):
    opt.zero_grad()
    logits = model(train[:, :-1], use_cache=False).logits[:, 3:]
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), prefixes.flatten())
    loss.backward()
    opt.step()
model.eval().bfloat16()
with torch.no_grad():
    ref = prompts
    for _ in range(3):
        t = model(ref, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
        ref = torch.cat((ref, t), dim=1)
    assert ref[:, 4:].equal(prefixes), ref

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "copy.fxq"
    export(cfg.to_dict(), model.state_dict().__getitem__, path)
    # Mixed prompt lengths, cache reuse and staggered completions.
    cases = [(i, j) for i in range(4) for j in (0, 2, 1)]
    data = "".join(f"{3-j} " + " ".join(map(str, train[i, :4+j].tolist())) + "\n"
                   for i, j in cases) + "\n"
    for path_name in ("raw", "sender"):
        for slots, budget, depth, graphs in [(1, 1, 2, 1), (3, 5, 2, 1), (4, 32, 2, 1),
                                             (3, 5, 1, 1), (3, 5, 2, 0)]:
            env = dict(os.environ, FLASH_OPS=path_name, FLASH_DEPTH=str(depth),
                       FLASH_GRAPHS=str(graphs))
            result = subprocess.run([sys.argv[1], path, str(slots), "6", str(budget)],
                                    input=data*2, env=env, text=True, stdout=subprocess.PIPE,
                                    check=True, timeout=90)
            got = [json.loads(line) for line in result.stdout.splitlines()]
            assert len(got) == len(cases)*2
            for row, (i, j) in zip(got, cases*2):
                assert row["ids"] == prefixes[i, j:].tolist(), (row, i, j)
                assert len(row["ms"]) == 3-j and row["ms"] == sorted(row["ms"])
            print(f"{path_name} copy task passed for {slots} slots, {budget} rows, "
                  f"depth {depth}, graphs flag {graphs}, {len(got)} requests")

    # Rotate only lm_head. Reusing the embedding at sample time would
    # silently return the unshifted tokens above. Keep the prompt unchanged.
    state = model.state_dict()
    state["lm_head.weight"] = state["lm_head.weight"].roll(1, dims=0)
    export(dict(cfg.to_dict(), tie_word_embeddings=False), state.__getitem__, path)
    assert path.read_bytes()[:4] == b"FXQ2"
    data = "".join("1 " + " ".join(map(str, row.tolist())) + "\n" for row in prompts) + "\n"
    for path_name in ("raw", "sender"):
        result = subprocess.run([sys.argv[1], path, "4", "6", "32"], input=data, text=True,
                                env=dict(os.environ, FLASH_OPS=path_name), check=True,
                                stdout=subprocess.PIPE, timeout=90)
        ids = [json.loads(line)["ids"] for line in result.stdout.splitlines()]
        assert ids == (prefixes[:, :1] + 1).tolist(), ids

    # Labelling a tied image as untied must fail before the weights are used.
    path.write_bytes(path.read_bytes()[:-cfg.vocab_size * cfg.hidden_size * 2])
    result = subprocess.run([sys.argv[1], path, "4", "6", "32"], input=data,
                            text=True, capture_output=True, timeout=90)
    assert result.returncode and "wrong checkpoint length" in result.stderr, result
