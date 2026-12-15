"""Render the nine Omni scheduling and stream combinations at 16 clients."""

import argparse
from html import escape

from figure import ACTIVE, COST, FIRST, MUTED, PAPER, TEXT
from streams import COUNTS, CUDA, DATA, HERE, POLICIES, aggregate, study

METRICS = (
    ("first", "First audio", "median seconds ↓", FIRST),
    ("tail", "Gap-free start", "p95 seconds ↓", ACTIVE),
    ("audio", "Throughput", "audio s/s ↑", COST),
)
NAMES = {"serial": "Serial", "text-first": "Text first", "overlap": "Overlap"}


def draw(small, rows, *, cuda=False):
    w, h = (490, 913) if small else (1104, 423)
    pad = 24 if small else 34
    title = "Qwen2.5-Omni-3B · 16 clients"
    subtitle = "One H100  ·  3 × 24 replies per cell"
    if cuda:
        subtitle = "CUDA decode  ·  H100  ·  3 × 24 per cell"
    svg = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">'
        ),
        f'<title id="title">{title}</title>',
        (
            '<desc id="desc">Each row changes the dependencies in a request. Columns '
            "set the number of CUDA streams. Brighter cells mark better values within "
            "each panel. A solid fill marks the best observed median.</desc>"
        ),
        f'<rect width="{w}" height="{h}" rx="18" fill="{PAPER}"/>',
        '<g font-family="Lato, Helvetica Neue, Arial, sans-serif">',
    ]

    def label(x, y, content, size=19, color=TEXT, weight=600, anchor="start"):
        svg.append(
            f'<text x="{x:g}" y="{y:g}" fill="{color}" text-anchor="{anchor}" '
            f'font-size="{size}" font-weight="{weight}">{escape(str(content))}</text>'
        )

    label(pad, 45, title, 29 if small else 32, weight=800)
    if small:
        label(pad, 75, subtitle, 19, MUTED)
    else:
        label(w - pad, 44, subtitle, 20, MUTED, anchor="end")
    pitch = 51 if small else 55
    cell = 101 if small else 94
    for i, (key, name, unit, color) in enumerate(METRICS):
        x = 164 if small else 184 + 305 * i
        y = 126 + i * 254 if small else 94
        center = x + (3 * cell - 6) / 2
        if small:
            label(pad, y, name, 24, color, 800)
            label(w - pad, y, unit, 19, MUTED, anchor="end")
            top = y + 38
        else:
            label(center, y, name, 24, color, 800, "middle")
            label(center, y + 26, unit, 18, MUTED, anchor="middle")
            top = y + 61
        if small or not i:
            label(pad, top, "Streams →", 18, MUTED)
        values = [r[key] for r in rows.values()]
        best = max(values) if key == "audio" else min(values)
        span = max(values) - min(values)
        for j, count in enumerate(COUNTS):
            left = x + cell * j
            cx = left + (cell - 6) / 2
            label(cx, top, count, 19, MUTED, 700, "middle")
            for k, policy in enumerate(POLICIES):
                cy = top + 12 + k * pitch
                if not j and (small or not i):
                    label(pad, cy + pitch / 2 + 4, NAMES[policy], 21, weight=700)
                value = rows[f"{policy}{count}"][key]
                intensity = 1 - abs(value - best) / span if span else 1
                opacity = 1 if value == best else 0.07 + 0.27 * intensity
                svg.append(
                    f'<rect x="{left}" y="{cy}" width="{cell - 6}" height="{pitch - 6}" '
                    f'rx="7" fill="{color}" opacity="{opacity:.3f}"/>'
                )
                label(
                    cx,
                    cy + pitch / 2 + 4,
                    f"{value:.2f}",
                    21,
                    PAPER if value == best else TEXT,
                    800 if value == best else 600,
                    "middle",
                )
    line = h - (63 if small else 68)
    svg.append(f'<path d="M{pad} {line}H{w - pad}" stroke="#395165"/>')
    if small:
        label(pad, h - 36, "1 · All share", 18, MUTED)
        label(172, h - 36, "2 · Thinker and Talker share", 18, MUTED)
        label(pad, h - 13, "3 · Each stage has its own CUDA stream", 18, MUTED)
    else:
        label(pad, h - 27, "CUDA streams", 19, weight=800)
        for x, text in zip(
            (199, 462, 816),
            ("1 · All stages share", "2 · Thinker and Talker share", "3 · One per stage"),
        ):
            label(x, h - 27, text, 19, MUTED)
    svg.extend(["</g>", "</svg>"])
    return "\n".join(svg) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--cuda", action="store_true", help="use the CUDA decode series")
    args = parser.parse_args()
    series = study(CUDA if args.cuda else DATA, cuda=args.cuda)
    rows = {case: aggregate(results, 16) for case, results in series.items()}
    for small in (False, True):
        name = (
            ("omni-decode" if args.cuda else "omni-streams")
            + ("-small" if small else "")
            + ".svg"
        )
        path = HERE.parents[1] / "docs" / name
        svg = draw(small, rows, cuda=args.cuda)
        if args.check:
            if path.read_text() != svg:
                raise SystemExit(f"out of date {path}")
        else:
            path.write_text(svg)


if __name__ == "__main__":
    main()
