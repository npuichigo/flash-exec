"""Turn checked H100 reports into an offline, interactive comparison."""
import argparse
import csv
import io
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DEFAULTS = "defaults-20261216"
OVERHEAD = "overhead-20261214"
HOST = "host-20261215"
HYBRID = "qwen35-20261215"
PAIRED = "paired-20261215"
RECURRENT = "recurrent-20261215"
ADMISSION = "admission-20261215"
PLANNING = "planning-20261215"
FRAMES = "frames-20261215"
SLICES = "slices-20261215"
SERVING = "serving-20261214"
FIXED = "fixed-20261214"
OFFLINE = "offline-20261214"
WORKER = "async-20261214/progress"
LOOKAHEAD = "async-20261214/lookahead"
JOINT = "async-20261214/diffusion"
NAMES = dict(flash="Flash Exec", sglang="SGLang", vllm="vLLM", nano="Nano-vLLM", mini="Mini-SGLang",
             base="Base", xqa="XQA", tune="GEMM search", both="XQA + GEMM search")
PLACEMENTS = {"plain": "Shared streams", "0": "Full green contexts",
              "h48": "84 / 48 SMs", "h56": "76 / 56 SMs"}
SCHEDULES = dict(live_join="Live join", live_gate="Live, image after token 1", streams_after="Two graphs",
                 window_5="Five-step windows", fork_consumer="One graph", loop_inline="Device loops")


def rows(folder):
    study = ROOT / folder
    data = subprocess.check_output([sys.executable, "-B", study / "summary.py"], text=True)
    if data != (study / "summary.csv").read_text():
        raise ValueError(f"stale summary in {folder}")
    return csv.DictReader(io.StringIO(data))


def model(s):
    return s.replace("qwen", "Qwen").replace("b", "B")


def timing(r):
    return dict(tokens=float(r["output_tokens_s"]), first=float(r["mean_ttft_p95_ms"]),
                last=float(r["mean_latency_p95_ms"]))


def scores(r):
    return dict(**timing(r), good=float(r["correct_s"]), low=int(r["min_correct"]),
                high=int(r["max_correct"]))


def outcomes(folder):
    with (ROOT / folder / "outcomes.tsv").open() as f:
        return {(r["report"], int(r["pass"])): r["strict"] for r in csv.DictReader(f, delimiter="\t")}


def gpu_time(row):
    return dict(wall=float(row["wall_ms_64"]), busy=float(row["active_ms_64"]),
                outside=float(row["outside_ms_64"]))


def host():
    labels = {"flash-2-50": "Flash Exec · 50 µs", "flash-2-0": "Flash Exec · active",
              "vllm-on": "vLLM 0.34.0", "sglang-on": "SGLang 1.0.0"}
    controls = {"flash-1-50": "Flash Exec · 1 frame", "flash-2-50": "Flash Exec · 2 frames",
                "vllm-off": "vLLM · off", "vllm-on": "vLLM · on",
                "sglang-off": "SGLang · off", "sglang-on": "SGLang · on"}
    waits = {f"flash-{depth}-{us}": f"{depth} frame{'s' if depth == 2 else ''} · {name}"
             for us, name in ((0, "active"), (50, "50 µs"), (500, "500 µs")) for depth in (1, 2)}
    panels = [("Every token", "per-token", labels), ("Two CPU cores", "two-cores", labels),
              ("Interval of 8", "interval-8", labels), ("Scheduling", "per-token", controls),
              ("Wait between checks", "per-token", waits)]
    panels.append(("Sender vs FIFO", "window", {
        "sender-1": "Sender · 1 frame", "fifo-1": "FIFO · 1 frame",
        "sender-2": "Sender · 2 frames", "fifo-2": "FIFO · 2 frames"}))
    flags = outcomes(HOST)
    data = {(r["suite"], r["card"], r["case"]): r for r in rows(HOST)}
    for panel, suite, variants in panels:
        for card, device in (("both", "Both cards"), ("a", "Card A"), ("b", "Card B")):
            for case, label in variants.items():
                r = data[suite, card, case]
                results = [flags[f"qwen3-0.6b/{suite}/{case}.{c}{block}", i]
                           for c in ("ab" if card == "both" else card)
                           for block in range(1, 5) for i in range(4)]
                if len(results) != int(r["passes"]):
                    raise ValueError(f"incomplete host results for {suite}/{card}/{case}")
                yield dict(mode="host", model="Qwen3-0.6B", panel=panel, device=device,
                           engine=r["engine"], label=label, passes=len(results), flags=results,
                           work=float(r["cpu_us_per_token"]), parent=float(r["root_us_per_token"]),
                           cores=float(r["cpu_cores"]),
                           cost=float(r["cpu_ms_per_correct"]), **gpu_time(r), **scores(r))


def overhead():
    flags = outcomes(OVERHEAD)
    panels = {"pooled": "Both cards", "rotation": "Card A", "second": "Card B",
              "coverage": "Graph coverage", "stages": "Flash Exec changes", "scheduling": "Scheduling"}
    labels = {"flash-default": "Earlier build", "flash-one": "One frame",
              "flash-base": "Earlier build", "flash-buckets": "Mixed buckets",
              "flash-parallel": "Parallel attention", "vllm-wide": "Full · 51 sizes",
              "sglang-both": "Full + mixed", "sglang-mixed": "Mixed chunks"}
    for r in rows(OVERHEAD):
        family, suite, case, engine = (r[k] for k in ("model", "suite", "case", "engine"))
        paths = ["rotation", "second"] if suite == "pooled" else [suite]
        orders = "abc" if paths[0] in ("rotation", "second") else "ab"
        per_process = 3 if suite not in panels else 4
        results = [flags[f"{family}/{s}/{case}.{order}", i] for s in paths
                   for order in orders for i in range(per_process)]
        if len(results) != int(r["passes"]):
            raise ValueError(f"incomplete pass data for {family}/{suite}/{case}")
        data = dict(model=model(family), engine=engine, passes=len(results), flags=results, **scores(r))
        label = NAMES[engine]
        if suite in panels:
            timing_ms = gpu_time(r)
            if suite in ("pooled", "rotation", "second"):
                yield dict(**data, mode="tuned", label=label, panel=panels[suite])
            else:
                label += " · " + labels.get(case, case.split("-")[-1].title())
            yield dict(**data, **timing_ms, mode="activity", label=label, panel=panels[suite])
            continue
        study, _, value = suite.partition("-")
        rate = int(value) if study == "rate" else 220
        panel = {"rate": "64 clients", "limit": "Client limit", "slots": "SGLang graph slots"}[study]
        if study == "limit":
            label += f" · {value} clients"
        if study == "slots":
            label += f" · {case.split('-')[1]} slots"
        yield dict(**data, mode="arrivals", rate=rate, panel=panel, label=label,
                   queue=float(r["mean_dispatch_p95_ms"]), after=float(r["mean_post_dispatch_ttft_p95_ms"]))


def serving():
    flags = outcomes(SERVING)
    for r in rows(SERVING):
        family, suite = r["suite"].split("/")
        mode, _, n = suite.partition("-")
        if mode not in ("release", "scale", "rate", "wide", "load", "tune", "readback"):
            continue
        case = r["case"]
        engine, _, draft = case.partition("-")
        path = f"{r['suite']}/{case}"
        passes = int(r["passes"])
        orders = (".a", ".b") if mode in ("release", "readback") else ("",)
        results = [flags[path + order, i] for order in orders for i in range(passes // len(orders))]
        if len(results) != passes:
            raise ValueError(f"incomplete pass data for {path}")
        data = dict(model=model(family), passes=passes, flags=results, **scores(r))
        if mode == "readback":
            label = ("Copy stream" if case.startswith("copy") else "Compute stream")
            yield dict(**data, mode=mode, label=f"{label} · depth {case[-1]}", engine="flash")
            continue
        if mode == "release":
            yield dict(**data, mode=mode, label=NAMES[engine], engine=engine, clients=64)
            continue
        label = NAMES[engine]
        if draft:
            length = draft.removesuffix("s")
            tag = "AR" if length == "0" else f"K={length}"
            label += " · " + tag + (" short" if draft.endswith("s") else "")
        data.update(engine=engine, label=label)
        if mode in ("rate", "wide"):
            clients = 8 if family == "qwen3.5-0.8b" else 128 if mode == "wide" else 64
            yield dict(**data, mode="rate", clients=clients, rate=int(n),
                       queue=float(r["mean_dispatch_p95_ms"]))
        else:
            yield dict(**data, mode=mode, clients=int(n))


def lookahead():
    flags = outcomes(LOOKAHEAD)
    panels = {"polling": "Timed waits", "signals": "CUDA callback"}
    for r in rows(LOOKAHEAD):
        suite, clients, depth, us = (r[k] for k in ("suite", "clients", "depth", "poll_us"))
        tag = f"{suite}/{clients}/{depth}-{us}"
        results = [flags[f"{tag}.{order}", i] for order in "ab" for i in range(3)]
        if len(results) != int(r["repeats"]):
            raise ValueError(f"incomplete pass data for {tag}")
        wait = {"0": "Active", "10000": "Callback"}.get(us, us + " µs")
        label = "One frame" if depth == "1" else "Two frames"
        yield dict(model=model(r["model"]), mode="lookahead", clients=int(clients),
                   panel=panels[suite], label=f"{label} · {wait}", engine="flash",
                   depth=int(depth), us=int(us), passes=len(results), flags=results,
                   cores=float(r["cpu_cores"]), gap=float(r["mean_itl_p95_ms"]), **scores(r))


def hybrid_scores(row, flags, suite):
    passes = int(row["passes"])
    tag = f"qwen3.5-0.8b/{suite}/{row['case']}"
    results = [flags[f"{tag}.{order}", i] for order in "ab" for i in range(passes // 2)]
    hits = [s.count("+") for s in results]
    return dict(clients=int(row["clients"]), passes=passes, flags=results,
                low=min(hits), high=max(hits), good=float(row["correct_s"]),
                tokens=float(row["output_tokens_s"]), first=float(row["first_p95_ms"]),
                gap=float(row["gap_p95_ms"]))


def hybrid():
    for folder, panel in ((RECURRENT, "Recurrent update"), (PAIRED, "Paired attention")):
        grades = outcomes(folder)
        for r in rows(folder):
            case, engine, suite = r["case"], r["engine"], r["suite"]
            data = hybrid_scores(r, grades, suite)
            data.update(engine=engine, source=folder)
            rate = int(r["arrival_rate"])
            if rate:
                yield dict(**data, mode="hybridload", panel=panel, label=r["label"], rate=rate,
                           queue=float(r["dispatch_p95_ms"]), after=float(r["after_dispatch_p95_ms"]),
                           last=float(r["completion_p95_ms"]))
                continue
            data.update(mode="hybrid")
            if suite == "peers-64":
                yield dict(**data, label=r["label"], panel="Peer settings")
                continue
            if folder == PAIRED:
                if case in ("prior", "paired", "earlier", "delay"):
                    yield dict(**data, label=r["label"], panel=panel)
                if case == "paired" or engine != "flash":
                    yield dict(**data, label=r["label"], panel="Paired engines")
                continue
            if engine != "flash" or case == "delta":
                label = "Flash Exec · K=1" if case == "delta" else r["label"]
                yield dict(**data, label=label, panel="Engines")
            if case in ("base", "delta", "earlier", "delay"):
                yield dict(**data, label=r["label"], panel=panel)
            if case in ("delay", "late", "ahead"):
                label = "Early readback · delay 4" if case == "delay" else r["label"]
                yield dict(**data, label=label, panel="Readback timing")
            if case in ("delay", "short"):
                label = "Full · 248,320" if case == "delay" else "Short · 32,768"
                yield dict(**data, label=label, panel="Draft vocabulary")

    flags = {suite: outcomes(folder) for suite, folder in (
        ("engine", HYBRID), ("schedule", HYBRID + "/schedule"), ("ar", HYBRID + "/ar"))}
    panels = {"original": "Prompt convolution", "parallel": "Prompt convolution",
              "recheck": "Prompt graphs", "grouped": "Prompt graphs",
              "reference": "Decode fusion", "fused": "Decode fusion"}
    for r in rows(HYBRID):
        suite, case = r["suite"], r["case"]
        data = hybrid_scores(r, flags[suite], f"scale-{r['clients']}")
        data.update(mode="hybrid", source=HYBRID)
        if suite == "engine" and (case == "fused" or case not in panels):
            engine = "flash" if case == "fused" else case.partition("-")[0]
            label = "Flash Exec · K=1" if engine == "flash" else r["label"]
            yield dict(**data, panel="Earlier engines", label=label, engine=engine)
        if suite == "engine" and case not in panels:
            continue
        panel = panels[case] if suite == "engine" else (
            "MTP schedule" if suite == "schedule" else "Decode without MTP")
        yield dict(**data, panel=panel, label=r["label"], engine="flash")


def frames():
    root = ROOT / FRAMES
    subprocess.run([sys.executable, "-B", root / "frames.py", "--check"], check=True)
    flags = outcomes(FRAMES)
    cards = {"all": "Both cards", "a": "Card A", "b": "Card B"}
    panels = {
        "Frame depth": {"one": "1 frame", "early": "2 frames"},
        "Planning point": {"early": "Immediate", "late": "Six layers"},
        "Readback stream": {"early": "Copy stream", "early-same": "Compute stream"},
        "Operators": {"early": "Sender ops", "early-raw": "Raw ops"},
        "Operators · eager": {"early-eager": "Sender ops", "early-eager-raw": "Raw ops"},
        "Graph replay": {"early": "Replay", "early-eager": "Eager"},
    }
    with (root / "summary.csv").open() as f:
        for r in csv.DictReader(f):
            case, window, card = r["case"], r["window"], r["card"]
            policy, wait, *options = case.split("-")
            name = "-".join([policy, *options])
            tag = f"qwen3-0.6b/{case}/{window}"
            results = [flags[f"{tag}.{c}{block}", i] for c in ("ab" if card == "all" else card)
                       for block in range(1, 5) for i in range(3)]
            hits = [x.count("+") for x in results]
            origin = "Sender" if window == "sender" else "FIFO"
            wall = 0.064 * float(r["wall_us_token"])
            busy = wall * float(r["gpu_active_pct"]) / 100
            for panel, labels in panels.items():
                if name not in labels or (wait != "50" and panel != "Frame depth"
                                          and not (wait == "500" and panel == "Planning point")):
                    continue
                yield dict(mode="frames", source=FRAMES, model="Qwen3-0.6B", panel=panel,
                           device=cards[card], wait=wait+" µs" if int(wait) else "Active polling",
                           engine="flash" if window == "sender" else "baseline",
                           label=f"{origin} · {labels[name]}", passes=int(r["passes"]),
                           good=float(r["correct_s"]), tokens=float(r["tokens_s"]),
                           wall=wall, busy=busy, outside=wall-busy, cpu=float(r["cpu_us_token"]),
                           first=float(r["first_p95_ms"]), gap=float(r["gap_p95_ms"]),
                           last=float(r["finish_p95_ms"]), low=min(hits), high=max(hits),
                           flags=results)


def planning():
    with (ROOT / PLANNING / "outcomes.tsv").open() as f:
        data = {(r["report"], int(r["pass"])): r for r in csv.DictReader(f, delimiter="\t")}
    for r in rows(PLANNING):
        tag = f"{r['model']}/{r['suite']}/{r['case']}"
        samples = [data.pop((f"{tag}.{order}", i)) for order in "ab" for i in range(3)]
        flags = [s["strict"] for s in samples]
        hits = [s.count("+") for s in flags]
        timed = r["suite"].startswith("arrivals-")
        wait = r["poll_us"]
        yield {
            "mode": "planning",
            "model": model(r["model"]),
            "source": PLANNING,
            "load": r["suite"].split("-")[1] + " requests/s" if timed else "64 continuous clients",
            "wait": ("Active polling" if wait == "0" else wait + " µs") if wait else None,
            "engine": r["engine"],
            "label": r["label"],
            "passes": len(samples),
            "flags": flags,
            "clocks": [list(map(int, s["first_us"].split(","))) for s in samples],
            "dispatch": [list(map(int, s["dispatch_us"].split(","))) for s in samples] if timed else None,
            "low": min(hits),
            "high": max(hits),
            "good": float(r["correct_s"]),
            "tokens": float(r["output_tokens_s"]),
            "last": float(r["latency_p95_ms"]),
            "gap": float(r["itl_p95_ms"]),
            "cores": float(r["cpu_cores"]),
            "cpu": float(r["cpu_us_per_token"]),
        }
    if data:
        raise ValueError("unmatched planning passes")


def admission():
    grades = outcomes(ADMISSION)
    for r in rows(ADMISSION):
        suite = r["suite"]
        row = dict(engine="flash", label=r["label"], source=ADMISSION)
        if suite == "scale-64":
            yield dict(**row, **hybrid_scores(r, grades, suite), mode="hybrid",
                       panel="Prompt grouping")
            continue
        if suite.startswith("burst"):
            for phase, rate in (("light", 40), ("busy", 160)):
                clocks = {k: float(r[f"{phase}_{k}_p95_ms"])
                          for k in ("first", "dispatch", "after", "completion")}
                yield dict(**row, mode="admission", passes=int(r["passes"]),
                           load=f"{r['load']} · {rate}/s",
                           first=clocks["first"], queue=clocks["dispatch"],
                           after=clocks["after"], last=clocks["completion"])
        yield dict(**row, **hybrid_scores(r, grades, suite), mode="admission", load=r["load"],
                   queue=float(r["dispatch_p95_ms"]), after=float(r["after_dispatch_p95_ms"]),
                   last=float(r["completion_p95_ms"]))


def defaults():
    flags = outcomes(DEFAULTS)
    phases = {"first": ("First timed pass", (0,)), "repeat": ("Repeats", (1, 2)),
              "all": ("All passes", (0, 1, 2))}
    for row in rows(DEFAULTS):
        phase, indices = phases[row["phase"]]
        case = row["case"]
        tag = f"{row['model']}/scale-{row['clients']}/{case}"
        grades = [flags[f"{tag}.{order}", i] for order in "ab" for i in indices]
        engine, _, draft = case.partition("-")
        label = NAMES[engine] + {"": "", "0": " · AR", "1": " · MTP"}[draft]
        yield dict(mode="defaults", source=DEFAULTS, model=model(row["model"]), engine=engine,
                   label=label, clients=int(row["clients"]), phase=phase, passes=len(grades),
                   flags=grades, low=int(row["min_correct"]), high=int(row["max_correct"]),
                   good=float(row["correct_s"]), tokens=float(row["output_tokens_s"]),
                   first=float(row["first_p95_ms"]), gap=float(row["gap_p95_ms"]),
                   last=float(row["latency_p95_ms"]), cores=float(row["cpu_cores"]))


def observations():
    yield from defaults()
    yield from overhead()
    yield from planning()
    yield from frames()
    yield from hybrid()
    yield from admission()
    yield from host()
    yield from serving()
    yield from lookahead()
    decoders = {**NAMES, "baseline": "Flash Exec · baseline", "split": "Flash Exec · split policy"}
    for r in rows(SLICES):
        engine = r["engine"]
        yield dict(model=r["model"], mode="slices", source=SLICES, clients=int(r["clients"]),
                   passes=int(r["passes"]), shape=f"{r['inputs']} × {r['outputs']}",
                   engine="flash" if engine == "split" else engine, label=decoders[engine],
                   gap=float(r["mean_itl_p95_ms"]), **timing(r))
    for r in rows(FIXED):
        yield dict(model=r["model"], mode="fixed", clients=int(r["clients"]), passes=int(r["passes"]),
                   shape=f"{r['inputs']} × {r['outputs']}", label=NAMES[r["engine"]], engine=r["engine"],
                   **timing(r))
    for r in rows(OFFLINE):
        shape = {"providers": "Mixed · kernels", "mixed": "Mixed · 256"}.get(
            r["suite"], r["shape"].replace("x", " × "))
        yield dict(model=r["model"], mode="offline", passes=int(r["passes"]), shape=shape,
                   engine=r["case"] if r["case"] in ("vllm", "sglang", "nano", "mini") else "flash",
                   label=NAMES[r["case"]], tokens=float(r["output_tokens_s"]), batch=float(r["median_ms"]))
    for r in rows(WORKER):
        yield dict(model=model(r["model"]), mode="worker", clients=int(r["clients"]),
                   passes=int(r["repeats"]), engine="flash", cores=float(r["cpu_cores"]),
                   label="Active polling" if r["poll_us"] == "0" else r["poll_us"] + " µs wait",
                   **scores(r))
    for r in rows(JOINT):
        if r["study"] == "placement" and r["case"] in SCHEDULES:
            yield dict(mode="joint", inputs=int(r["inputs"]), schedule=SCHEDULES[r["case"]],
                       engine=r["placement"], label=PLACEMENTS[r["placement"]], passes=int(r["runs"]),
                       total=float(r["total_ms"]), start=float(r["host_first_ms"]),
                       gap=float(r["host_itl_p95_ms"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, default=Path("flash-exec-h100.html"))
    args = parser.parse_args()
    data = list(observations())
    # The script element is inert. Escape '<' so even a data string cannot close it.
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html.in").read_text()
    if template.count("@DATA@") != 1:
        raise ValueError("invalid HTML template")
    args.output.write_text(template.replace("@DATA@", payload), encoding="utf-8")
    print(f"{len(data)} configurations in {args.output}")


if __name__ == "__main__":
    main()
