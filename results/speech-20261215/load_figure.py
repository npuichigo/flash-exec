"""Render the concurrency comparison for wide and narrow README layouts."""

import argparse
from html import escape

from figure import ACTIVE, COST, FIRST, MUTED, PAPER, TEXT
from high_load import CLIENTS, aggregate, runs
from load_records import HERE
from load_report import read, statistics

SERIES = (
    ("cuda", "Flash Exec", ACTIVE, "circle"),
    ("vllm-first", "vLLM-Omni", FIRST, "square"),
    ("sglang-cute", "SGLang-Omni", COST, "diamond"),
)
LOADS = [4, 8, 12, 16, 24, 32]


def draw(small, data, loads, repeated):
    w, h = (490, 928) if small else (1104, 537)
    pad = 25 if small else 36
    title = "Qwen3-TTS under load"
    description = (
        "One H100. Flash Exec CUDA, vLLM-Omni fused with first audio priority and SGLang-Omni CuTeDSL. "
        "Left or top shows generated audio seconds per wall second. "
        "Right or bottom shows p95 time to gap-free playback in milliseconds."
    )
    svg = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">'
        ),
        f'<title id="title">{title}</title>',
        f'<desc id="desc">{description}</desc>',
        f'<rect width="{w}" height="{h}" rx="18" fill="{PAPER}"/>',
        '<g font-family="Lato, Helvetica Neue, Arial, sans-serif">',
    ]

    def label(x, y, value, color=TEXT, size=19, weight=600, align="start"):
        svg.append(
            f'<text x="{x:g}" y="{y:g}" text-anchor="{align}" fill="{color}" '
            f'font-size="{size}" font-weight="{weight}">{escape(str(value))}</text>'
        )

    def path(d, color, width=1):
        svg.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"/>')

    def symbol(x, y, shape, color):
        symbols = {
            "circle": '<circle r="5.4"/>',
            "square": '<rect x="-5" y="-5" width="10" height="10" rx="1"/>',
            "diamond": '<path d="M0 -7 7 0 0 7 -7 0Z"/>',
        }
        svg.append(
            f'<g transform="translate({x:g} {y:g})" fill="{color}" '
            f'stroke="{PAPER}" stroke-width="1.4">{symbols[shape]}</g>'
        )

    label(pad, 46, title, size=29 if small else 32, weight=800)
    subtitle = "0.6B  ·  One H100  ·  96 attempts per point"
    if repeated:
        subtitle = "0.6B  ·  One H100  ·  3 × 192 per point"
    if small:
        label(pad, 76, subtitle, MUTED, 18)
    else:
        label(w - pad, 44, subtitle, MUTED, 20, align="end")
    y = 112 if small else 87
    for i, (_, name, color, shape) in enumerate(SERIES):
        x = ([31, 171, 315] if small else [42, 293, 560])[i]
        symbol(x, y, shape, color)
        variant = ["CUDA", "priority", "CuTeDSL"][i]
        suffix = "" if small else " " + variant
        label(x + 16, y + 7, name + suffix, color, 18 if small else 21, 700)
        if small:
            label(x + 16, y + 29, variant, color, 16)

    def panel(left, top, width, key, heading, tick, hint):
        label(left, top, heading, size=22 if small else 23, weight=800)
        label(left + width, top, hint, MUTED, 17, align="end")
        x0, x1 = left + 44, left + width - 68
        y0, y1 = top + 29, top + (254 if small else 260)
        ymax = 4 * tick

        def x(c):
            return round(x0 + (x1 - x0) * (c - loads[0]) / (loads[-1] - loads[0]), 2)

        def y(value):
            if not 0 <= value <= ymax:
                raise ValueError(f"value outside axis: {value}")
            return round(y1 - value * (y1 - y0) / ymax, 2)

        for val in range(0, ymax + 1, tick):
            label(x0 - 12, y(val) + 6, val, MUTED, 16, align="end")
            path(f"M{x0} {y(val)}H{x1}", "#284153" if val else "#577486")
        for c in loads:
            label(x(c), y1 + 27, c, MUTED, 17, align="middle")
        for k, _, color, shape in reversed(SERIES):
            pts = [(x(c), y(data[k][c][key])) for c in loads]
            path("M" + " L".join(f"{px:g} {py:g}" for px, py in pts), color, 3)
            for px, py in pts:
                symbol(px, py, shape, color)
            value = data[k][loads[-1]][key]
            offset = 0
            if repeated and key == "audio_s_per_s":
                # Two series finish within a pixel. Keep the points at
                # their true locations and separate only the labels.
                offset = {"cuda": 13, "vllm-first": -13}.get(k, 0)
                if offset:
                    path(f"M{x1 + 4} {y(value)}l10 {offset}", color, 1.7)
            label(
                x1 + (18 if offset else 12),
                y(value) + 6 + offset,
                f"{value:.1f}",
                color,
                19,
                weight=800,
            )
        label((x0 + x1) / 2, y1 + 56, "Concurrent clients", MUTED, 17, align="middle")

    width = w - 2 * pad if small else 489
    top = 191 if small else 153
    panel(
        pad,
        top,
        width,
        "audio_s_per_s",
        "Audio seconds / second",
        140 if repeated else 90,
        "Higher is better",
    )
    panel(
        pad if small else w - pad - width,
        top + 355 if small else top,
        width,
        "p95_continuous_ms",
        "Gap-free start · p95 ms",
        100 if repeated else 60,
        "Lower is better",
    )
    total = sum(data["cuda"][c]["attempts" if repeated else "requests"] for c in loads)
    counts = [sum(data[k][c]["completed"] for c in loads) for k, *_ in SERIES]
    if small:
        path(f"M{pad} {h - 45}H{w - pad}", "#284153")
        label(pad, h - 17, f"Completed out of {total}", MUTED, 17)
        for i, (_, _, color, shape) in enumerate(SERIES):
            x = 239 + i * 84
            symbol(x, h - 23, shape, color)
            label(x + 13, h - 17, counts[i], color, 18, 700)
    else:
        path(f"M{pad} 487H{w - pad}", "#284153")
        label(pad, h - 18, f"Completed out of {total}", MUTED, 17)
        for i, (_, name, color, _) in enumerate(SERIES):
            label(273 + i * 271, h - 18, f"{name}   {counts[i]}", color, 18, 700)
    svg.extend(["</g>", "</svg>"])
    return "\n".join(svg) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    original = {k: {c: statistics(g) for c, g in read(k).items()} for k, *_ in SERIES}
    repeated = {
        k: dict(aggregate(list(runs(stack))))
        for k, stack in (("cuda", "flash"), ("vllm-first", "vllm"), ("sglang-cute", "sglang"))
    }
    for stem, data, loads in (("load", original, LOADS), ("batches", repeated, CLIENTS)):
        for small in (False, True):
            name = f"speech-{stem}{'-small' if small else ''}.svg"
            path = HERE.parents[1] / "docs" / name
            svg = draw(small, data, loads, stem == "batches")
            if args.check:
                if path.read_text() != svg:
                    raise SystemExit(f"out of date: {path}")
            else:
                path.write_text(svg)


if __name__ == "__main__":
    main()
