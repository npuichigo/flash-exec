"""Render the two responsive README charts from the measured launch blocks."""
import argparse
from html import escape
from math import ceil
from pathlib import Path

from summary import ROOT, rows


SERIES = (
    ("flash-2-50", "Flash Exec", "50 µs wait", "#70ffd1"),
    ("flash-2-0", "Flash Exec", "Active polling", "#39bea9"),
    ("vllm-on", "vLLM", "0.34.0", "#ffbc7a"),
    ("sglang-on", "SGLang", "1.0.0", "#92b7ff"),
)
WORK, RATE = "cpu_us_per_token", "correct_s"
INK, WHITE, MUTED = "#0a1926", "#f4fbff", "#b9cdd9"


def observed():
    pooled = {r["case"]: r for r in rows(False) if r["suite"] == "per-token" and r["card"] == "both"}
    launches = [r for r in rows(True) if r["suite"] == "per-token"]
    data = {}
    for key, *_ in SERIES:
        for metric in (WORK, RATE):
            values = [r[metric] for r in launches if r["case"] == key]
            if len(values) != 8 or pooled[key]["passes"] != 32:
                raise ValueError(f"incomplete launch data for {key}")
            data[key, metric] = (pooled[key][metric], min(values), max(values))
    return data


def chart(data, small):
    width, height = (416, 674) if small else (1104, 426)
    details = [f"{label} ({option}) used {data[key, WORK][0]:.1f} CPU µs per output token "
               f"and delivered {data[key, RATE][0]:.1f} correct answers/s." for key, label, option, _ in SERIES]
    factor = 2 if small else 1
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width*factor}" height="{height*factor}" '
           f'viewBox="0 0 {width} {height}" '
           'role="img" aria-labelledby="title desc">',
           '<title id="title">Host CPU work and throughput with overlap enabled</title>',
           f'<desc id="desc">Qwen3-0.6B on GSM8K, 64 clients and one H100 per run. {" ".join(details)}</desc>',
           f'<rect width="{width}" height="{height}" rx="16" fill="{INK}"/>',
           '<g font-family="Lato, Helvetica Neue, Arial, sans-serif" font-weight="600">']

    def text(x, y, content, size=17, color=WHITE, anchor="start", weight=600):
        out.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" fill="{color}">{escape(content)}</text>')

    def line(x1, y1, x2, y2, color, stroke=1):
        out.append(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{stroke}"/>')

    def key(x, y, low, high, color=WHITE):
        for stroke, pen in [(4, INK), (2, color)]:
            line(x + low, y, x + high, y, pen, stroke)
            for end in (low, high):
                line(x + end, y - 5, x + end, y + 5, pen, stroke)

    if small:
        text(18, 31, "Qwen3-0.6B", 21, weight=800)
        text(398, 31, "One H100  ·  64 clients", 16, MUTED, "end")
        line(18, 47, 398, 47, "#344958")
    else:
        text(30, 37, "Qwen3-0.6B", 24, weight=800)
        text(30, 64, "One H100  ·  64 clients", 18, MUTED)
        line(30, 85, 1074, 85, "#344958")

    for metric, left, title, units in [(WORK, 250, "Host CPU work ↓", "µs per output token"),
                                       (RATE, 685, "Throughput ↑", "correct answers per second")]:
        top = (50 if metric == WORK else 319) if small else 0
        x = 144 if small else left
        span = 187 if small else 301
        step = 48 if small else 62
        center = top + (78 if small else 124)
        bottom = center + 3 * step
        limit = max(data[k, metric][2] for k, *_ in SERIES)
        tick = ceil(limit / 20) * 5
        scale = span / (4 * tick)
        if small:
            text(18, top + 32, "CPU µs per output token ↓" if metric == WORK else
                 "Correct answers per second ↑", 20, weight=800)
        else:
            text(x, 37, title, 24, weight=800)
            text(x, 64, units, 18, MUTED)
        for i in range(5):
            pos = x + i * span / 4
            line(pos, center - 20, pos, bottom + 20, "#688291" if not i else "#293e4c")
            text(pos, bottom + 40, str(i * tick), 14 if small else 16, MUTED, "middle")
        for i, (case, name, note, color) in enumerate(SERIES):
            mid = center + i * step
            if small or metric == WORK:
                text(18 if small else 30, mid - 3, name, 17 if small else 21, weight=800)
                text(18 if small else 30, mid + (15 if small else 19), note, 14 if small else 17, MUTED)
            value, low, high = data[case, metric]
            h = 16 if small else 21
            out.append(f'<rect x="{x}" y="{mid - h/2:g}" width="{value * scale:.2f}" '
                       f'height="{h}" rx="3" fill="{color}"/>')
            key(x, mid, low * scale, high * scale)
            text(398 if small else x + span + 86, mid + 6, f"{value:.1f}", 18 if small else 22,
                 WHITE, "end", 800)

    if small:
        line(18, 605, 398, 605, "#344958")
        text(18, 631, "Bars pool 32 passes with overlap enabled.", 16, MUTED)
        key(19, 651, 0, 23)
        text(51, 657, "Range across eight launches per row", 16, MUTED)
    else:
        line(30, 369, 1074, 369, "#344958")
        text(30, 402, "Bars pool 32 GSM8K passes with overlap enabled.", 18, MUTED)
        key(644, 396, 0, 32)
        text(689, 402, "Range across eight launches per row", 18, MUTED)
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT.parents[1] / "docs")
    folder = parser.parse_args().out
    folder.mkdir(parents=True, exist_ok=True)
    data = observed()
    for mobile, filename in [(False, "host.svg"), (True, "host-small.svg")]:
        (folder / filename).write_text(chart(data, mobile), encoding="utf-8")
