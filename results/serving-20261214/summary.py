"""Rebuild the H100 report from pass records and strict per-question outcomes."""
from collections import defaultdict
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "tools"))
from compare_serving import COMMON, compare


def require(ok, label):
    if not ok:
        raise ValueError(f"inconsistent results for {label}")


def outcomes(root=ROOT, *, include_times=False):
    saved = {}
    with (root / "outcomes.tsv").open() as data:
        for row in csv.DictReader(data, delimiter="\t"):
            key = row["report"], int(row["pass"])
            flags = row["strict"]
            require(key not in saved and len(flags) == 1319 and set(flags) <= set("+.-"), key)
            count = int(row["distinct_times"]) if "distinct_times" in row else None
            saved[key] = (flags, count) if include_times else flags
    return saved


def check_case(name, d):
    family, suite, variant = name.split("/")
    hybrid = family == "qwen3.5-0.8b"
    prompt = ("6a939af8ddc37da0c4ca0924cb1bb3b6f97e05425b22e892bbd7bae8ba89b657" if hybrid else
              "e0df94ac719c0dc40df6165302fb89210b8fc425d4c4d732857daec40b525704")
    require(d["data_sha256"] == "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
            and d["workload_sha256"] == prompt and d["max_tokens"] == 512
            and d.get("qwen35", False) == hybrid and d["input_tokens"] == (138788 if hybrid else 137582)
            and d["stop_ids"] == ([248046, 248044] if hybrid else [151645, 151643]), name)
    case = variant.partition(".")[0]
    if d["engine"] == "native":
        require(suite == "refill" or case == "cpp", name)
        return
    engine, _, tag = case.partition("-")
    if engine in ("sglang", "vllm", "flash"):
        require(engine == d["engine"], name)
        if tag.isdigit():
            require(int(tag) == d["draft_tokens"], name)
    else:
        require(d["engine"] == "flash", name)
    require(d["stream_interval"] == (8 if suite == "grouped" else 1), name)
    if suite == "release":
        require(not hybrid and d["clients"] == 64 and d["slots"] == 128
                and d["context"] == 2048 and d["rows"] == 8192 and d["seed"] == 73
                and d["depth"] == 2 and d["warmup"] == 2 and d["warmup_questions"] == 128
                and d["warmup_cap"] == 512 and d["repeat"] == 3
                and "policies" not in d and "arrival_rate" not in d, name)
        if engine == "flash":
            require(d["poll_us"] == 0 and d["settings"] == {
                "FLASH_ATTENTION": "flashinfer", "FLASH_BACKEND": "custom", "FLASH_FAST": "1",
                "FLASH_GRAPHS": "1", "FLASH_KV_TOKENS": "131072", "FLASH_OPS": "sender",
                "FLASH_MMA": "2" if family == "qwen3-4b" else "0"}, name)
    if suite.startswith(("rate-", "wide-")):
        require(d["arrival_rate"] == int(suite.partition("-")[2])
                and d["clients"] == (8 if hybrid else 128 if suite.startswith("wide-") else 64), name)
    if suite.startswith(("load-", "tune-")):
        require(hybrid and d["clients"] == int(suite.partition("-")[2])
                and d["slots"] == 64 and d["context"] == 1020 and d["rows"] == 8192
                and d["warmup"] == 2 and d["warmup_questions"] == d["warmup_cap"] == 64
                and d["repeat"] == 3 and d["seed"] == 1493 and "policies" not in d
                and not d["disable_overlap"] and d["draft_tokens"] == int(tag.removesuffix("s"))
                and d["draft_vocab"] == (32768 if case == "flash-1s" else 248320), name)
        if engine == "flash":
            require(d["depth"] == 2 and d.get("verification") == ("mtp" if d["draft_tokens"] else None), name)
    if suite == "controls":
        require(d["depth"] == (1 if case == "one" else 2)
                and d["settings"]["FLASH_OPS"] == ("raw" if case == "raw" else "sender")
                and d["settings"]["FLASH_GRAPHS"] == ("0" if case == "eager" else "1"), name)
    if suite == "baseline-overlap":
        require(d["draft_tokens"] == 3 and d["disable_overlap"] == (tag == "off"), name)
    if suite == "overlap":
        require(d["depth"] == (1 if case.endswith("1") else 2)
                and d["draft_tokens"] == int(not case.startswith("ar"))
                and d.get("verification") == (None if case.startswith("ar") else case.rstrip("1")), name)


def check_suite(trials):
    suite = trials[0][0].split("/")[1]
    cases = {Path(name).name for name, _ in trials}
    if suite == "release":
        require(cases == {f"{engine}.{order}" for engine in ("flash", "vllm", "sglang")
                          for order in ("a", "b")}, suite)
        for engine in ("flash", "vllm", "sglang"):
            require(len({d["version"] for _, d in trials if d["engine"] == engine}) == 1, suite)
    if suite.startswith(("load-", "tune-")):
        expected = ({"flash-0", "flash-1", "flash-1s", "vllm-0", "vllm-1", "vllm-6",
                     "sglang-0", "sglang-1", "sglang-5"} if suite.startswith("load-") else
                    {"flash-1", "vllm-2", "vllm-4", "vllm-6", "vllm-8", "vllm-10",
                     "sglang-2", "sglang-4", "sglang-5", "sglang-6", "sglang-8"})
        require(cases == expected, suite)
    # Validate each client path independently with the same workload guard
    # as the benchmark CLI. The interface study also matches the two paths.
    for native in (False, True):
        list(compare((name, d) for name, d in trials if (d["engine"] == "native") == native))
    defaults = trials[0][1].get("engine_defaults", False)
    fields = COMMON + ("model", "clients", "warmup", "warmup_questions", "warmup_cap", "arrival_sha256")
    if not defaults:
        fields += ("context", "slots", "rows")
    for name, d in trials:
        check_case(name, d)
        require(all(d.get(k) == trials[0][1].get(k) for k in fields), name)
        require(d.get("temperature", 0) == 0 and d.get("dtype", "bfloat16") == "bfloat16"
                and (defaults or not d.get("prefix_cache")) and not d.get("thinking"), name)
        if "/readback/" in name:
            config = Path(name).name.split(".")[0]
            require(d["depth"] == int(config[-1])
                    and d["settings"]["FLASH_COPY_STREAM"] == str(int(config.startswith("copy"))), name)
        if "/scale-" in name:
            require(d["clients"] == int(name.split("/")[1].split("-")[1]), name)
        if "repeat" in d:
            pairs = 2 if "waves" in d.get("policies", ()) else 1
            require(len(d["runs"]) == pairs * d["repeat"], name)


def aggregate(suite, case, policy, entries):
    runs, scores, leases = zip(*entries)
    sec = sum(r["seconds"] for r in runs)
    hits = [r["strict_hits"] for r in runs]
    changed = sum(len(set(column)) > 1 for column in zip(*scores, strict=True))
    result = dict(suite=suite, case=case, policy=policy, passes=len(entries),
                  min_correct=min(hits), max_correct=max(hits), changed=changed,
                  correct_pct=100 * sum(hits) / (len(hits) * 1319), correct_s=sum(hits) / sec,
                  output_tokens_s=sum(r["output_tokens"] for r in runs) / sec,
                  seconds=sec / len(runs),
                  mean_correct=mean(hits),
                  mean_wrong_number=mean(r["strict_answers"] - r["strict_hits"] for r in runs),
                  mean_unparsed=mean(1319 - r["strict_answers"] for r in runs),
                  mean_capped=mean(1319 - r["stopped"] for r in runs),
                  mean_last_number_hits=mean(r["last_number_hits"] for r in runs))
    for clock in ("dispatch", "ttft", "itl", "latency"):
        key = clock + "_p95_ms"
        result["mean_" + key] = mean(r[key] for r in runs) if key in runs[0] else ""
    result.update(occupied_pct="", mean_decode_rows="")
    if leases[0]:
        require(all(0 <= row["occupied_fraction"] <= 1 and row["decode_steps"] > 0
                    for row in leases), suite)
        result.update(occupied_pct=100 * mean(row["occupied_fraction"] for row in leases),
                      mean_decode_rows=sum(row["decode_rows"] for row in leases) /
                                       sum(row["decode_steps"] for row in leases))
    # Preserve enough precision for two-decimal presentation of rates and timings.
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in result.items()}


def check_prefixes(flags):
    for record in json.loads((ROOT / "prefixes.json").read_text()):
        rows = []
        n, ties = record["different"], record["tied_at_maximum"]
        require(0 <= ties <= n <= record["requests"] == 1319, "prefix counts")
        for side in ("left", "right"):
            data = record[side]
            name = data["source"]
            trial = json.loads((ROOT / "reports" / f"{name}.json").read_text())
            i = record["index"]
            require(trial["workload_sha256"] == record["workload_sha256"]
                    and trial["engine"] == data["engine"]
                    and trial.get("draft_tokens", 0) == data["draft_tokens"], name)
            for key in ("strict_hits", "completion_sha256"):
                require(trial["runs"][i][key] == data[key], name)
            require(ties <= data["at_maximum"] <= data["in_top_five"] <= n
                    and 0 <= data["mean_gap"] <= data["max_gap"]
                    and 0 <= data["p95_gap"] <= data["p99_gap"] <= data["max_gap"], name)
            rows.append({j for j, flag in enumerate(flags[name, i]) if flag == "+"})
        require(len(rows[0] - rows[1]) == record["left_only"]
                and len(rows[1] - rows[0]) == record["right_only"]
                and len(rows[0] ^ rows[1]) <= n, "scoring disagreements")


def summary():
    flags = outcomes()
    check_prefixes(flags)
    reports = ROOT / "reports"
    suites = defaultdict(list)
    for path in sorted(reports.rglob("*.json")):
        key = path.relative_to(reports).with_suffix("")
        suites[key.parent.as_posix()].append((key.as_posix(), json.loads(path.read_text())))
    for suite, trials in suites.items():
        check_suite(trials)
        groups = defaultdict(list)
        for name, trial in trials:
            case = Path(name).name.partition(".")[0]  # pool reversed process orders .a and .b
            runs = trial["runs"]
            policies = trial.get("policies", ["continuous"] * len(runs))
            leases = trial.get("leases", [None] * len(runs))
            for i, (r, policy, lease) in enumerate(zip(runs, policies, leases, strict=True)):
                row = flags.pop((name, i))
                require(r["requests"] == len(row) and row.count("+") == r["strict_hits"]
                        and len(row) - row.count(".") == r["strict_answers"], name)
                require(0 <= r["stopped"] <= len(row) and 0 <= r["last_number_hits"] <= len(row)
                        and 0 <= r["itl_p95_ms"] and isfinite(r["itl_p95_ms"]), name)
                require(isclose(r["correct_s"] * r["seconds"], r["strict_hits"])
                        and isclose(r["output_tokens_s"] * r["seconds"], r["output_tokens"]), name)
                groups[case, policy].append((r, [char == "+" for char in row], lease))
        for (case, policy), entries in groups.items():
            yield aggregate(suite, case, policy, entries)
    require(not flags, "unused outcomes")


if __name__ == "__main__":
    rows = list(summary())
    csv_out = csv.DictWriter(sys.stdout, rows[0].keys(), lineterminator="\n")
    csv_out.writeheader()
    csv_out.writerows(rows)
