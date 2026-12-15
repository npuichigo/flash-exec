"""Score ragged, paged Qwen generations on their actual causal prefixes.

Exercises non-power-of-two batches, ragged tail buckets, slot recycling,
constrained page budgets, mixed prefill/decode, graph reuse and long prompts.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from tokenizers import Tokenizer
from transformers import Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from bench import workload


def cases(tok):
    sizes = (255, 256, 257, 511, 512, 513, 80, 128, 254, 259, 640,
             768, 769, 777, 1023, 1024, 1025, 1200, 1535, 1536, 1793,
             2020, 99, 320, 385, 192, 255, 260, 511, 769, 124, 65, 528)
    # Exercise a padded batch entirely within one page before the longest
    # rows cross into the second. Repeat with recycled pages.
    short = (64, 95, 127, 99, 171, 193, 192, 158, 239, 240, 250, 247, 252,
             237, 107, 218, 125, 236, 245)
    groups = []
    for round_id, lengths in enumerate((sizes, sizes, sizes, short, short)):
        group = []
        for i, size in enumerate(lengths):
            prompts, answers = workload(tok, 8, size)
            index = (i + round_id) % 8
            group.append((prompts[index], 5 + (i * 7 + round_id) % 16, answers[index]))
        groups.append(group)
    return groups


def launch(args, groups, budget, graphs):
    data = "".join("".join(f"{n} " + " ".join(map(str, ids)) + "\n" for ids, n, _ in group)
                   + "\n" for group in groups)
    proc = subprocess.run([args.binary, args.weights, "25", "2048", "4096"], input=data,
                          capture_output=True, text=True, timeout=300,
                          env=dict(os.environ, FLASH_OPS="sender", FLASH_TRACE="1",
                                   FLASH_KV_TOKENS=str(budget), FLASH_GRAPHS=str(graphs)))
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    trace = [line for line in proc.stderr.splitlines() if line.startswith(("page_size=", "graph="))]
    if not any(s.startswith("page_size=") for s in trace):
        raise AssertionError("paged backend was not used")
    expected = "suffix" if os.getenv("FLASH_SUFFIX") == "1" else "decode"
    if graphs and not any(f"graph={expected} " in s and int(s.split("replays=")[1]) > 0
                          for s in trace):
        raise AssertionError(f"{expected} graph was not replayed")
    result = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(result) == sum(map(len, groups))
    return result, trace


@torch.inference_mode()
def score(model, tokenizer, cases, output):
    hits, gaps = 0, []
    for (prompt, n, answer), row in zip(cases, output, strict=True):
        ids = row["ids"]
        assert len(ids) == n and len(row["ms"]) == n and sorted(row["ms"]) == row["ms"]
        hits += tokenizer.decode(ids).strip().lower().startswith(answer.lower())
        tokens = torch.tensor([prompt + ids[:-1]], device=model.device)
        logits = model(tokens, use_cache=False, logits_to_keep=n).logits[0].float()
        chosen = logits.gather(1, torch.tensor(ids, device=model.device)[:, None]).squeeze(1)
        gaps.append(logits.amax(-1) - chosen)
    gaps = torch.cat(gaps).cpu()
    return dict(requests=len(output), fact_hits=hits, choices=gaps.numel(),
                greedy_matches=(gaps == 0).sum().item(), mean_gap=gaps.mean().item(),
                max_gap=gaps.max().item(), finite=gaps.isfinite().all().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("binary", type=Path)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    groups = cases(tok)
    # First plan exercises a full decode bucket. The second forces queueing
    # and reuses physical pages. Run the same constraints eagerly too.
    runs = [(budget, graphs, *launch(args, groups, budget, graphs))
            for budget, graphs in ((32768, 1), (4608, 1), (4608, 0))]
    model = Qwen3ForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                            local_files_only=True).cuda().eval()
    records = []
    for budget, graphs, output, trace in runs:
        stats = score(model, tok, [q for group in groups for q in group], output)
        print(budget, graphs, stats, flush=True)
        records.append(dict(budget=budget, graphs=graphs, trace=trace, **stats))
    args.out.write_text(json.dumps(records, indent=2)+"\n")
    if any(not r["finite"] or r["max_gap"] > 1.0 for r in records):
        raise AssertionError("large gap to the BF16 reference")


if __name__ == "__main__":
    main()
