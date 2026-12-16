"""Draw the default streaming comparison directly from verified pass reports."""

import argparse
from html import escape

from explore import DEFAULTS, NAMES, ROOT, model, rows

ENGINES = {"flash": "#70ffd1", "vllm": "#ffbc7a", "sglang": "#92b7ff"}
WHITE, MUTED, LINE, BACK = "#f4f9fd", "#b6ced9", "#315064", "#0a1926"


def measurements():
    scores = {
        (r["model"], r["case"], r["phase"]): float(r["correct_s"])
        for r in rows(DEFAULTS)
        if r["clients"] == "64"
    }
    for family, suffix, method in (
        ("qwen3-0.6b", "", ""),
        ("qwen3-1.7b", "", ""),
        ("qwen3-4b", "", ""),
        ("qwen3.5-0.8b", "-0", "AR"),
        ("qwen3.5-0.8b", "-1", "MTP × 1"),
    ):
        yield (
            model(family),
            method,
            [
                (scores[family, e + suffix, "first"], scores[family, e + suffix, "repeat"])
                for e in ENGINES
            ],
        )


def render(data, small):
    width, pad, top, step = (480, 18, 137, 157) if small else (1104, 34, 145, 128)
    height = top + len(data) * step + 10
    left, end = (137, 298) if small else (345, 810)
    first_x, repeat_x = (369, 462) if small else (928, width - pad)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc"',
        f'     viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<title id="title">Correct GSM8K answers per second on one H100</title>',
        (
            '<desc id="desc">Each run keeps 64 clients active. Bars show the first timed pass after '
            "warmup. White markers show the two repeats. All bars start at zero. "
            "Only Qwen3.5 MTP uses a draft token.</desc>"
        ),
        f'<rect width="{width}" height="{height}" rx="18" fill="{BACK}"/>',
        (
            '<g font-family="Lato, Helvetica Neue, Arial, sans-serif" font-weight="600" '
            'style="font-variant-numeric:tabular-nums">'
        ),
    ]

    def label(x, y, value, size=20, color=WHITE, anchor="start", weight=600):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(value)}</text>'
        )

    label(
        pad, 37 if small else 48, "Correct answers per second", 26 if small else 34, weight=900
    )
    label(
        pad if small else repeat_x,
        67 if small else 46,
        "GSM8K  ·  64 clients  ·  1 H100  ·  BF16",
        19 if small else 22,
        MUTED,
        "start" if small else "end",
    )
    if small:
        label(pad, 94, "Bars show the first pass after warmup.", 17, MUTED)
        label(pad, 120, "White marks show repeats.", 17, MUTED)
    else:
        label(pad, 84, "Engine defaults", 20, WHITE, weight=800)
        label(
            210,
            84,
            "Bars show the first pass after warmup. White marks show repeats.",
            20,
            MUTED,
        )
        label(pad, top - 15, "Model", 18, MUTED)
        label(210, top - 15, "Engine", 18, MUTED)
        for i in range(5):
            label(left + (end - left) * i / 4, top - 15, str(35 * i), 17, MUTED, "middle")
    label(first_x, top - 15, "First", 17 if small else 18, MUTED, "end")
    label(repeat_x, top - 15, "Repeats", 17 if small else 18, MUTED, "end")

    def length(rate):
        if not 0 < rate <= 140:
            raise ValueError("update the horizontal scale")
        return (end - left) * rate / 140

    for i, (name, method, group) in enumerate(data):
        y = top + i * step
        svg.append(f'<path d="M{pad} {y}H{repeat_x}" stroke="{LINE}"/>')
        if small:
            label(pad, y + 29, name + ("  ·  " + method if method else ""), 21, weight=900)
        else:
            family, size = name.split("-")
            label(pad, y + 58, family, 24, weight=900)
            label(pad, y + 87, size + ("  ·  " + method if method else ""), 21, MUTED)
        for j, (engine, (first, repeat)) in enumerate(zip(ENGINES, group, strict=True)):
            baseline = y + (62 if small else 36) + 36 * j
            color = ENGINES[engine]
            label(
                pad if small else 210,
                baseline,
                NAMES[engine],
                19 if small else 21,
                color,
                weight=800,
            )
            svg.append(
                f'<rect x="{left}" y="{baseline - 16}" width="{end - left}" height="17" '
                f'rx="3" fill="#172e3e"/>'
            )
            svg.append(
                f'<rect x="{left}" y="{baseline - 16}" width="{length(first):.2f}" '
                f'height="17" rx="3" fill="{color}"/>'
            )
            x = left + length(repeat)
            svg.append(
                f'<rect x="{x - 3:.2f}" y="{baseline - 20}" width="6" height="25" '
                f'rx="2" fill="{WHITE}" stroke="{BACK}" stroke-width="2"/>'
            )
            label(
                first_x, baseline, f"{first:.1f}", 19 if small else 23, anchor="end", weight=800
            )
            label(repeat_x, baseline, f"{repeat:.1f}", 19 if small else 22, MUTED, "end")
    return "\n".join([*svg, "</g>", "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="fail if a checked-in figure is stale"
    )
    args = parser.parse_args()
    data = list(measurements())
    for small in (False, True):
        path = ROOT.parent / "docs" / ("qwen-small.svg" if small else "qwen.svg")
        figure = render(data, small)
        if args.check:
            if path.read_text(encoding="utf-8") != figure:
                raise SystemExit(f"Stale figure: {path}")
        else:
            path.write_text(figure, encoding="utf-8")


if __name__ == "__main__":
    main()
