"""Render the README comparison from the checked H100 reports."""
import argparse
from html import escape

from explore import NAMES, OVERHEAD, ROOT, SERVING, model, rows

ENGINES = {"flash": "#69ffd0", "vllm": "#92bbff", "sglang": "#ffbd80"}
WHITE, MUTED, LINE = "#f4fbff", "#b9cdd9", "#334d60"


def measurements():
    # Use all rotations from the graph study, including both physical cards.
    pooled = {(r["model"], r["engine"]): r for r in rows(OVERHEAD) if r["suite"] == "pooled"}
    for size in ("0.6b", "1.7b", "4b"):
        name = f"qwen3-{size}"
        yield model(name), [pooled[name, engine] for engine in ENGINES]

    # Keep all three engines in the same full-vocabulary draft-length sweep.
    sweep = [r for r in rows(SERVING) if r["suite"] == "qwen3.5-0.8b/tune-64"
             and r["policy"] == "continuous"]
    yield "Qwen3.5-0.8B · MTP", [
        max((r for r in sweep if r["case"].startswith(engine + "-")), key=lambda r: float(r["correct_s"]))
        for engine in ENGINES
    ]


def render(data, small):
    width, margin, top, step = (480, 18, 117, 157) if small else (1104, 32, 110, 129)
    height = top + len(data) * step + 6
    origin, end = (144, 298) if small else (345, 808)
    count_x = 382 if small else 910
    right = width - margin
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc"',
        f'     viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<title id="title">Qwen streaming throughput on one H100</title>',
        '<desc id="desc">Bars show output tokens per second on a shared scale starting at zero. '
        'The last column counts correct GSM8K answers per second.</desc>',
        f'<rect width="{width}" height="{height}" rx="18" fill="#0a1926"/>',
        '<g font-family="Lato, Helvetica Neue, Arial, sans-serif" font-weight="600" '
        'style="font-variant-numeric:tabular-nums">',
    ]

    def label(x, y, value, size=20, color=WHITE, anchor="start", weight=600):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{escape(value)}</text>')

    label(margin, 37 if small else 48, "Qwen streaming throughput", 26 if small else 31, weight=900)
    label(margin if small else right, 66 if small else 46, "GSM8K  ·  64 clients  ·  1 H100  ·  BF16",
          19 if small else 21, MUTED, "start" if small else "end")
    if small:
        label(margin, 101, "Engine", 17, MUTED)
        label(count_x, 101, "Output tokens/s", 17, MUTED, "end")
        label(right, 101, "Correct/s", 17, MUTED, "end")
    else:
        label(margin, 91, "Model", 19, MUTED)
        label(197, 91, "Engine", 19, MUTED)
        label(origin, 91, "Output tokens per second", 19, MUTED)
        label(right, 91, "Correct answers/s", 19, MUTED, "end")

    for i, (name, group) in enumerate(data):
        y = top + i * step
        svg.append(f'<path d="M{margin} {y}H{right}" stroke="{LINE}"/>')
        if small:
            label(margin, y + 29, name, 21, weight=900)
        else:
            family, size = name.split("-")
            label(margin, y + 58, family, 24, weight=900)
            label(margin, y + 87, size, 21, MUTED)
        for index, (engine, r) in enumerate(zip(ENGINES, group, strict=True)):
            baseline = y + (62 if small else 36) + 36 * index
            tokens = float(r["output_tokens_s"])
            good = float(r["correct_s"])
            length = tokens / 32000 * (end - origin)
            if not 0 < length <= end - origin:
                raise ValueError("update the shared bar scale")
            color = ENGINES[engine]
            label(margin if small else 197, baseline, NAMES[engine], 19 if small else 21, color, weight=800)
            svg.append(f'<rect x="{origin}" y="{baseline - 16}" width="{length:.2f}" '
                       f'height="17" rx="3" fill="{color}"/>')
            label(count_x, baseline, f"{tokens:,.0f}", 19 if small else 22, anchor="end", weight=800)
            label(right, baseline, f"{good:.2f}", 18 if small else 21, MUTED, "end")
    return "\n".join([*svg, "</g>", "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if a checked-in figure is stale")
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
