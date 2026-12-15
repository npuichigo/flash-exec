"""Generate the two speech plots from the standalone TTS client runs."""

import argparse
from html import escape

from report import HERE, TTS, read, stats

PAPER = "#0b1c2a"
TEXT = "#f1f8fc"
MUTED = "#b1c8d7"
FIRST = "#83c5ff"
ACTIVE = "#62f1c5"
COST = "#ffd184"


def draw(small):
    w, h = (518, 752) if small else (1104, 492)
    pad = 24 if small else 34
    x0, x1 = (54, 468) if small else (321, 864)
    tick = 151 if small else 119
    top, pitch = (226, 90) if small else (161, 54)
    data = {name: read(HERE / "data", file) for file, name in TTS.items()}
    count = len(next(iter(data.values())))
    caption = f"Qwen3-TTS 0.6B  ·  H100  ·  {count} replies per row"
    title = "When does speech arrive?"
    lines = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">'
        ),
        f'<title id="title">{title}</title>',
        (
            '<desc id="desc">Median HTTP arrival of the first audio bytes and of the '
            "first 10 ms at or above −40 dBFS RMS. Wall times are per second of generated audio.</desc>"
        ),
        f'<rect width="{w}" height="{h}" rx="18" fill="{PAPER}"/>',
        '<g font-family="Lato, Helvetica Neue, Arial, sans-serif">',
    ]

    def label(x, y, value, color=TEXT, size=19, weight=600, align="start"):
        lines.append(
            f'<text x="{x:g}" y="{y}" text-anchor="{align}" fill="{color}" '
            f'font-weight="{weight}" font-size="{size}">{escape(value)}</text>'
        )

    def dot(x, y, color):
        lines.append(f'<circle cx="{x:g}" cy="{y}" r="6" fill="{color}"/>')

    def pos(ms):
        return round(x0 + (x1 - x0) * ms / 120, 1)

    label(pad, 42, title, size=28 if small else 30, weight=800)
    if small:
        label(pad, 72, caption, MUTED, 18)
    else:
        label(w - pad, 41, caption, MUTED, 19, align="end")
    legend = 103 if small else 77
    dot(pad + 6, legend, FIRST)
    label(pad + 21, legend + 6, "First PCM", FIRST, 18)
    dot(pad + 132, legend, ACTIVE)
    label(pad + 147, legend + 6, "First nonquiet block", ACTIVE, 18)
    label(w - pad, legend + 6, "Wall ms / audio s", COST, 17 if small else 18, align="end")
    for ms in range(0, 121, 30):
        x = pos(ms)
        label(x, tick, f"{ms} ms", MUTED, 16, align="middle")
        if not small:
            lines.append(f'<path d="M{x:g} {tick + 12}V{h - 58}" stroke="#263e50"/>')
    for i, (name, rows) in enumerate(data.items()):
        s = stats(rows)
        y = top + pitch * i
        baseline = y - 31 if small else y + 7
        label(pad, baseline, name, size=20, weight=700)
        label(w - pad, baseline, f"{s['cost']:.1f}", COST, 21, 800, "end")
        a, b = pos(s["first"]), pos(s["active"])
        lines.append(f'<path d="M{a:g} {y}H{b:g}" stroke="#42627a" stroke-width="5"/>')
        for x, key, color, dx, align in (
            (a, "first", FIRST, -14, "end"),
            (b, "active", ACTIVE, 14, "start"),
        ):
            dot(x, y, color)
            label(x + dx, y + 7, f"{s[key]:.1f}", color, 19, 800, align)
        if small and i != len(data) - 1:
            lines.append(f'<path d="M{pad} {y + 26}H{w - pad}" stroke="#263e50"/>')
    label(pad, h - 21, "Client medians  ·  One request at a time  ·  24 kHz", MUTED, 17)
    lines.extend(["</g>", "</svg>"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for small in (False, True):
        path = HERE.parents[1] / "docs" / ("speech-small.svg" if small else "speech.svg")
        svg = draw(small)
        if args.check:
            if path.read_text() != svg:
                raise SystemExit(f"stale {path.name}")
        else:
            path.write_text(svg)


if __name__ == "__main__":
    main()
