"""Recheck the image and joint inference reports and write their medians."""
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median
import sys

REPORTS = Path(__file__).resolve().parent / "reports"
LIVE = ("text", "image", "serial", "manual_1", "when_all_1", "after_first")
PLACEMENTS = {"plain": 0, "0": 0, "h48": 48, "h56": 56}


def require(ok, context):
    if not ok:
        raise ValueError(f"inconsistent measurement in {context}")


def read(name, **settings):
    doc = json.loads((REPORTS / f"{name}.json").read_text())
    expected = dict(label=88, seed=33, steps=25, gpu="NVIDIA H100 80GB HBM3", **settings)
    require(all(doc[key] == value for key, value in expected.items()), name)
    return doc


def image_check(row, name):
    require(-1.00001 <= row["cosine"] <= 1.00001 and 0 <= row["rmse"] < float("inf"), name)


def summarize(study, inputs, placement, case, rows, images):
    def mid(key):
        return round(median(r[key] for r in rows), 4) if key in rows[0] else ""

    return dict(study=study, inputs=inputs, placement=placement, case=case, runs=len(rows),
                total_ms=mid("total_ms"), host_first_ms=mid("host_ttft_ms"), image_ms=mid("image_ms"),
                host_itl_p95_ms=mid("host_itl_p95_ms"), min_hits=min(r.get("hits", "") for r in rows),
                max_hits=max(r.get("hits", "") for r in rows), checked_images=len(images),
                min_cosine=min((round(r["cosine"], 6) for r in images), default=""),
                max_rmse=max((round(r["rmse"], 6) for r in images), default=""))


def diffusion():
    for delay in (0, 1000):
        name = f"dit-{delay}"
        d = read(name, model="facebook/DiT-XL-2-256", dtype="bfloat16", scheduler="DDIM",
                 cfg=4, warmup=3, repeat=16, observer_us=delay)
        base = {"direct_d1", "direct_d2", "sender_d1", "sender_d2"}
        cases = base | {"original_queued", "factored_queued", "sender_chunk"}
        if delay:
            cases.update(case + "_observer" for case in base)
        require(set(d["cases"]) == cases, name)
        for case, r in d["cases"].items():
            image_check(r, name)
            sec = r["seconds"]
            require(len(sec) == d["repeat"] and all(0 < x and isfinite(x) for x in sec)
                    and isclose(1000 * median(sec), r["median_ms"]), name)
            # Each image-only case checks the output of its first measured run.
            rows = [dict(total_ms=1000 * t) for t in sec]
            yield summarize(name, "", "plain", case, rows, [r])


def placement_cases(key):
    return ("live_gate", "live_join", "streams_after", "window_5", "fork_consumer",
            "live_serial" if key == "plain" else "loop_inline")


def joint(inputs, key, live):
    name = f"pair-{key}" if live else f"{inputs}-{key}"
    sms = int(key) if live else PLACEMENTS[key]
    d = read(name, input=inputs, output=128, batch=8, warmup=3 if live else 2,
             repeat=18 if live else 24, image_sms=sms, image_sdp="no_cudnn", full_prefill=not live)
    text, image = map(set, d["observed_sm_ids"])
    require(len(text | image) == 132 and len(text) == 132 - sms
            and len(image) == (sms or 132), name)
    if not live:
        order = [[p, case] for p in PLACEMENTS for case in placement_cases(p)]
        require(d["order"] == order and d["design"] == "williams" and d["placement"] == key
                and d["shared_full_green"] == (key == "0"), name)
    cases = LIVE if live else placement_cases(key)
    require(tuple(d["runs"]) == cases, name)
    for case, rows in d["runs"].items():
        require(len(rows) == d["repeat"], (name, case))
        for row in rows:
            total = row["total_ms"]
            require(0 < total and isfinite(total), name)
            if case != "text":
                require(0 < row["image_ms"] <= total + .5, name)
                image_check(row, name)
            if case != "image":
                if live:
                    row.update(host_ttft_ms=row["ttft_ms"], host_itl_p95_ms=row["itl_p95_ms"])
                require(0 < row["host_ttft_ms"] <= total and 0 < row["text_ms"] <= total + .5
                        and 0 <= row["host_itl_p95_ms"] <= total and 0 <= row["hits"] <= 8
                        and len(row["tokens_sha256"]) == 64, name)
        yield summarize("live" if live else "placement", inputs, key, case, rows,
                        [] if case == "text" else rows)


def summary():
    yield from diffusion()
    for sms in ("0", "56"):
        yield from joint(64, sms, True)
    for n in (64, 1024):
        for placement in PLACEMENTS:
            yield from joint(n, placement, False)


if __name__ == "__main__":
    results = list(summary())
    out = csv.DictWriter(sys.stdout, results[0].keys(), lineterminator="\n")
    out.writeheader()
    out.writerows(results)
