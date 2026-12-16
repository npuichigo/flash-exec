"""Check the first differing greedy choices at a common Qwen3.5 prefix."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from compare_prefixes import decisions, prompts_for_pair, read, statistics
from math_sweep import INVALID, grade


def cases(source, model, data):
    # Only the first timed pass from each fresh process enters this comparison.
    reports = {}
    for draft in (0, 1):
        for order in ("a", "b"):
            name = f"flash-{draft}.{order}"
            left, a = read(source / f"{name}.json", 0)
            for engine in ("vllm", "sglang"):
                other = f"{engine}-{draft}.{order}"
                right, b = read(source / f"{other}.json", 0)
                tok, prompts, gold = prompts_for_pair(left, right, model, data, len(a))
                if (not left.get("qwen35") or len(a) != 1319 or left["engine"] != "flash"
                        or right["engine"] != engine):
                    raise ValueError("expected all Qwen3.5 questions")
                rows = []
                for d, ids in ((left, a), (right, b)):
                    if (d["clients"] != 64 or d["draft_tokens"] != draft or not d["engine_defaults"]):
                        raise ValueError("wrong run configuration")
                    run = d["runs"][0]
                    predictions = grade(tok, ids, False)
                    hits = predictions == gold[:, None]
                    valid = predictions[:, 0] != INVALID
                    stopped = np.isin(ids, d["stop_ids"]).any(axis=1)
                    if hits.sum(0).tolist() != [run["strict_hits"], run["last_number_hits"]]:
                        raise ValueError("saved score does not match regraded answers")
                    if valid.sum() != run["strict_answers"] or stopped.sum() != run["stopped"]:
                        raise ValueError("different answer or stop counts")
                    rows.append((hits[:, 0], valid, stopped))
                (u, parse_a, stop_a), (v, parse_b, stop_b) = rows
                stopped = stop_a & stop_b
                parsed = parse_a & parse_b
                groups = {"both_parsed": stopped & parsed, "unparsed": stopped & ~parsed,
                          "at_least_one_capped": ~stopped}
                counts = {k: dict(questions=int(g.sum()), left_only=int((u & ~v & g).sum()),
                                  right_only=int((~u & v & g).sum())) for k, g in groups.items()}
                changed = list(decisions(prompts, a, b))
                reports[f"{name}-vs-{other}"] = (left, right, changed, u, v, counts)
    return reports


def scorer(path):
    import torch
    from transformers import Qwen3_5ForCausalLM
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    ref, info = Qwen3_5ForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager",
        local_files_only=True, output_loading_info=True)
    if any(info.values()):
        raise ValueError(f"unexpected checkpoint contents: {str(info)[:300]}")
    ref = ref.eval().cuda()

    @torch.inference_mode()
    def score(prefixes, choices):
        # Right padding cannot enter the causal past. Gather the hidden state
        # at each real last token, then project just those rows to the vocabulary.
        lengths = [len(p) for p in prefixes]
        width = max(lengths)
        x = torch.tensor([p + (0,) * (width - len(p)) for p in prefixes], device="cuda")
        end = torch.tensor(lengths, device="cuda") - 1
        index = torch.arange(len(prefixes), device="cuda")
        hidden = ref.model(x, use_cache=False).last_hidden_state
        logits = ref.lm_head(hidden[index, end])
        if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
            raise ValueError("invalid reference logits")
        peak = logits.amax(dim=1)
        selected = torch.tensor(choices, device="cuda")
        scores = logits.gather(1, selected)
        distances = peak[:, None] - scores
        ranks = (logits[:, None, :] > scores[:, :, None]).sum(dim=2)
        return distances.tolist(), ranks.tolist()
    return score


def run(args):
    runs = cases(args.reports, args.model, args.data)
    wanted = defaultdict(set)
    for _, _, changes, _, _, _ in runs.values():
        for _, _, p, a, b in changes:
            wanted[tuple(p)].update((a, b))
    paths = sorted(wanted, key=len)
    print(len(paths), "shared prefixes", flush=True)
    score = scorer(args.model)
    values = {}
    size = args.batch
    for offset in range(0, len(paths), size):
        batch = paths[offset:offset + size]
        count = max(len(wanted[p]) for p in batch)
        selected = [sorted(wanted[p]) + [0] * (count - len(wanted[p])) for p in batch]
        gaps, ranks = score(batch, selected)
        for i, p in enumerate(batch):
            for j, token in enumerate(sorted(wanted[p])):
                values[p, token] = gaps[i][j], ranks[i][j]
        if offset % 320 == 0:
            print(offset, "of", len(paths), flush=True)
    out = {}
    for label, (left, right, changes, u, v, counts) in runs.items():
        result = {"workload_sha256": left["workload_sha256"], "different": len(changes),
                  "left_only": int((u & ~v).sum()), "right_only": int((v & ~u).sum()),
                  "first_token": sum(j == 0 for _, j, *_ in changes), "groups": counts}
        pairs = [(values[tuple(p), a], values[tuple(p), b]) for _, _, p, a, b in changes]
        result["both_top_two"] = sum(max(x[1], y[1]) < 2 for x, y in pairs)
        result["neither_first"] = sum(min(x[1], y[1]) > 0 for x, y in pairs)
        result["both_first"] = sum(max(x[1], y[1]) == 0 for x, y in pairs)
        flips = [c for c in changes if u[c[0]] != v[c[0]]]
        for report, col in ((left, 3), (right, 4)):
            name = report["engine"]
            run = report["runs"][0]
            keys = ("completion_sha256", "strict_hits", "strict_answers", "last_number_hits", "stopped")
            result[name] = {key: run[key] for key in keys}
            result[name].update(stats(values, changes, col))
            result[name]["grade_flips"] = stats(values, flips, col)
        out[label] = result
    with args.out.open("x") as file:
        json.dump(dict(batch=size, prefixes=len(paths), comparisons=out), file, indent=2)
        file.write("\n")


def stats(values, rows, col):
    if not rows:
        return {}
    gaps, ranks = zip(*(values[tuple(row[2]), row[col]] for row in rows))
    return statistics(gaps, ranks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("reports", "model", "data", "out"):
        ap.add_argument("--" + arg, type=Path, required=True)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    if args.batch < 1 or args.out.exists():
        ap.error("use a positive batch size and a new output path")
    run(args)
