"""Verify the optional serving archive using the original tokenizers and test split."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

from summary import ROOT, outcomes, require

sys.path.insert(0, str(ROOT.parents[1] / "tools"))
from math_sweep import INVALID, check_saved, prepare


def rescore(reports, data, family, model, reference=ROOT):
    source = reference / "reports"
    flags = outcomes(reference, include_times=True)
    options = SimpleNamespace(model=model, data=data, qwen35=family == "qwen3.5-0.8b",
                              thinking=False, max_tokens=512, limit=1319, regrade=None,
                              context=1020 if family == "qwen3.5-0.8b" else 2048)
    inputs = prepare(options)
    passed = 0
    for path in sorted((source / family).rglob("*.json")):
        relative = path.relative_to(source)
        options.out = reports / relative
        require(path.read_bytes() == options.out.read_bytes(), relative)
        check_saved(options, *inputs)
        with np.load(options.out.with_suffix(".npz"), allow_pickle=False) as saved:
            for i, _ in enumerate(json.loads(path.read_text())["runs"]):
                result = saved[f"pred{i}"][:, 0]
                symbols = np.where(result == saved["gold"], "+", np.where(result == INVALID, ".", "-"))
                expected, count = flags.pop((relative.with_suffix("").as_posix(), i))
                require("".join(symbols) == expected, relative)
                if count is not None:
                    # Each row has one initial delivery. Positive offsets
                    # after the first token mark a new delivery timestamp.
                    extra = np.count_nonzero(saved[f"us{i}"][:, 2:-1] > 0)
                    require(len(result) + extra == count, (relative, i, "delivery timestamps"))
                passed += 1
    require(passed > 0 and not any(key.startswith(family + "/") for key, _ in flags), family)
    print(f"Verified {passed} passes and {passed * 1319:,} answers for {family}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, help="extracted reports directory with JSON and NPZ pairs")
    parser.add_argument("data", type=Path, help="original GSM8K test.jsonl")
    parser.add_argument("family", choices=sorted(p.name for p in (ROOT / "reports").iterdir() if p.is_dir()))
    parser.add_argument("model", type=Path, help="local model directory with the original tokenizer")
    parser.add_argument("--reference", type=Path, default=ROOT, help="checked-in study with reports and outcomes.tsv")
    rescore(**vars(parser.parse_args()))
