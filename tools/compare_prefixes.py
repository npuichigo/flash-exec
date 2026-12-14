"""Score the first differing greedy choices in two saved math sweeps on one shared prefix."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from math_sweep import DATA_SHA256, grade, prepare


def read(path, index):
    report = json.loads(path.read_text())
    if (report["data_sha256"] != DATA_SHA256 or report.get("temperature", 0)
            or report.get("sampling") or report.get("dtype", "bfloat16") != "bfloat16"):
        raise ValueError("expected a greedy BF16 GSM8K report")
    if not 0 <= index < len(report["runs"]):
        raise ValueError("missing pass")
    run = report["runs"][index]
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as saved:
        ids = saved[f"ids{index}"]
    if (run["requests"] < 1 or ids.dtype != np.int32
            or ids.shape != (run["requests"], report["max_tokens"])
            or sha256(ids.tobytes()).hexdigest() != run["completion_sha256"]):
        raise ValueError("saved token IDs disagree with report")
    lengths = (ids >= 0).sum(axis=1)
    cols = np.arange(ids.shape[1])[None, :]
    stops = np.isin(ids, report["stop_ids"])
    if (not lengths.min() or not np.array_equal(ids >= 0, cols < lengths[:, None])
            or (ids < -1).any() or (stops & (cols != lengths[:, None] - 1)).any()
            or not (stops.any(axis=1) | (lengths == ids.shape[1])).all()):
        raise ValueError("invalid padding or stop token")
    return report, ids


def prompts_for_pair(left, right, model, data, size):
    keys = ("model", "workload_sha256", "max_tokens", "stop_ids", "thinking", "qwen35")
    if any(left.get(k) != right.get(k) for k in keys):
        raise ValueError("different workloads or models")
    options = SimpleNamespace(model=model, data=data, limit=size, max_tokens=left["max_tokens"],
                              context=left["context"], qwen35=left.get("qwen35", False),
                              thinking=left.get("thinking", False))
    tok, prompts, stops, gold = prepare(options)
    digest = sha256(json.dumps(prompts).encode()).hexdigest()
    if digest != left["workload_sha256"] or stops != left["stop_ids"]:
        raise ValueError("different input tokens or stops")
    return tok, prompts, gold


def decisions(prompts, left, right):
    if left.shape != right.shape or len(prompts) != len(left):
        raise ValueError("different response counts or caps")
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        indices = np.flatnonzero(a != b)
        if indices.size:
            j = int(indices[0])
            if min(a[j], b[j]) < 0:
                raise ValueError("one response ended without a shared stop rule")
            yield i, j, prompts[i] + a[:j].tolist(), int(a[j]), int(b[j])


def statistics(gaps, ranks):
    if not len(gaps):
        return {}
    values = np.asarray(gaps)
    return dict(at_maximum=int((values == 0).sum()), in_top_five=int((np.asarray(ranks) < 5).sum()),
                mean_gap=float(values.mean()), p95_gap=float(np.percentile(values, 95)),
                p99_gap=float(np.percentile(values, 99)), max_gap=float(values.max()))


def reference(model_dir, hybrid):
    import torch
    if hybrid:
        from transformers import Qwen3_5ForCausalLM as Target
    else:
        from transformers import Qwen3ForCausalLM as Target
    model, info = Target.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="eager",
                                         local_files_only=True, output_loading_info=True)
    if any(info.values()):
        raise ValueError("reference checkpoint did not load cleanly")
    model = model.cuda().eval()

    @torch.inference_mode()
    def score(prefix, a, b):
        x = torch.tensor([prefix], device="cuda")
        logits = model(x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        selected = logits[[a, b]]
        gaps = logits.max() - selected
        ranks = (logits[:, None] > selected).sum(dim=0)
        if not torch.isfinite(logits).all():
            raise ValueError("non-finite reference logits")
        return gaps.tolist(), ranks.tolist()
    return score


def compare(args):
    left, a = read(args.left, args.index)
    right, b = read(args.right, args.index)
    tok, prompts, gold = prompts_for_pair(left, right, args.model, args.data, len(a))
    choices = list(decisions(prompts, a, b))
    summaries = []
    correct = []
    for report, ids in ((left, a), (right, b)):
        run = report["runs"][args.index]
        hits = grade(tok, ids, report.get("thinking", False))[:, 0] == gold
        if int(hits.sum()) != run["strict_hits"]:
            raise ValueError("score changed")
        correct.append(hits)
        summaries.append(dict(engine=report["engine"], draft_tokens=report.get("draft_tokens", 0),
                              strict_hits=run["strict_hits"], completion_sha256=run["completion_sha256"]))
    both = 0
    if choices:
        score = reference(args.model, left.get("qwen35", False))
        gaps, ranks = [[], []], [[], []]
        for i, (_, _, prefix, u, v) in enumerate(choices):
            distance, rank = score(prefix, u, v)
            both += max(distance) == 0
            for k in (0, 1):
                gaps[k].append(distance[k])
                ranks[k].append(rank[k])
            if (i + 1) % 250 == 0:
                print(f"Scored {i+1} of {len(choices)} shared prefixes", flush=True)
        for k, summary in enumerate(summaries):
            summary.update(statistics(gaps[k], ranks[k]))
    return dict(workload_sha256=left["workload_sha256"], index=args.index, requests=len(prompts),
                different=len(choices), tied_at_maximum=both,
                left_only=int((correct[0] & ~correct[1]).sum()),
                right_only=int((correct[1] & ~correct[0]).sum()), left=summaries[0], right=summaries[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--index", type=int, default=0, help="zero-based pass in both reports")
    parser.add_argument("--model", type=Path, required=True, help="matching local Transformers snapshot")
    parser.add_argument("--data", type=Path, required=True, help="official GSM8K test.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sources = (args.left, args.right, args.left.with_suffix(".npz"), args.right.with_suffix(".npz"),
               args.data)
    if args.out.resolve() in {p.resolve() for p in sources}:
        parser.error("use a separate output file")
    result = compare(args)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("Different responses", result["different"], "of", result["requests"])


if __name__ == "__main__":
    main()
