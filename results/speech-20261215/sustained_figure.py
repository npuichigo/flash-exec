"""Render throughput, playback delay and completion counts for the long TTS runs."""

import argparse
from html import escape

from figure import ACTIVE, COST, FIRST, MUTED, PAPER, TEXT
from sustained import DATA, PLAN, aggregate, load, passes

SERIES = (
    ("mixed", "Flash Exec", "Mixed", ACTIVE),
    ("flash", "Flash Exec", "Separate", ACTIVE),
    ("vllm", "vLLM-Omni", "Fused", FIRST),
    ("first", "vLLM-Omni", "First audio", FIRST),
    ("mps", "vLLM-Omni", "Two stages + MPS", FIRST),
    ("sglang", "SGLang-Omni", "CuTeDSL", COST),
)


def draw(data, small):
    w, h = (490, 1162) if small else (1104, 794)
    pad = 22 if small else 36
    title = "Qwen3-TTS · 0.6B"
    desc = (
        "Qwen3-TTS at 32 and 64 clients. Each row shows generated audio seconds "
        "per wall second, the p95 delay in milliseconds before gap-free playback "
        "and the number of complete HTTP responses. Longer throughput bars and "
        "shorter delay bars are better."
    )
    svg = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">'
        ),
        f'<title id="title">{title}</title>',
        f'<desc id="desc">{desc}</desc>',
        f'<rect width="{w}" height="{h}" rx="18" fill="{PAPER}"/>',
        '<g font-family="Lato, Helvetica Neue, Arial, sans-serif">',
    ]

    def label(x, y, value, size=19, color=TEXT, weight=600, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
            f'font-size="{size}" font-weight="{weight}">{escape(str(value))}</text>'
        )

    def rule(y):
        svg.append(f'<path d="M{pad} {y}H{w - pad}" stroke="#30495c"/>')

    def bar(x, y, length, value, limit, color):
        if not 0 <= value <= limit:
            raise ValueError("value outside bar scale")
        for width, fill in ((length, "#23394b"), (length * value / limit, color)):
            svg.append(
                f'<rect x="{x}" y="{y}" width="{width:.2f}" height="11" rx="4" fill="{fill}"/>'
            )

    label(pad, 45, title, 29 if small else 32, weight=800)
    subtitle = "One H100  ·  3 × 768 requests per row"
    if small:
        label(pad, 75, subtitle, 19, MUTED)
    else:
        label(w - pad, 44, subtitle, 21, MUTED, anchor="end")
    for j, clients in enumerate(PLAN["clients"]):
        top = 121 + 475 * j if small else 101 + 317 * j
        label(pad, top, f"{clients} clients", 23, weight=800)
        if small:
            label(w - pad, top, "Complete / 2,304", 17, MUTED, anchor="end")
            label(pad, top + 33, "Audio s/s ↑", 17, MUTED)
            label(253, top + 33, "Gap-free p95 · ms ↓", 17, MUTED)
            rule(top + 44)
        else:
            label(354, top, "Audio s/s ↑", 19, MUTED)
            label(647, top, "Gap-free p95 · ms ↓", 19, MUTED)
            label(w - pad, top, "Complete / 2,304", 18, MUTED, anchor="end")
            rule(top + 16)
        for idx, (key, name, profile, color) in enumerate(SERIES):
            s = data[key][clients]
            if s["attempts"] != 2304:
                raise ValueError(f"expected three 768-request passes for {key}")
            y = top + 74 + idx * 68 if small else top + 49 + idx * 41
            rate, delay = s["audio_s_per_s"], s["p95_continuous_ms"]
            label(pad, y, name, 19 if small else 20, color, 800)
            label(165 if small else 190, y, profile, 17 if small else 18, MUTED)
            label(w - pad, y, f"{s['completed']:,}", 19, anchor="end")
            if small:
                bar(pad, y + 16, 140, rate, 700, color)
                label(224, y + 28, f"{rate:.1f}", 18, anchor="end")
                bar(253, y + 16, 149, delay, 450, color)
                label(w - pad, y + 28, f"{delay:.1f}", 18, anchor="end")
            else:
                bar(354, y - 13, 182, rate, 700, color)
                label(605, y, f"{rate:.1f}", 20, anchor="end")
                bar(647, y - 13, 182, delay, 450, color)
                label(899, y, f"{delay:.1f}", 20, anchor="end")
    rule(h - (97 if small else 87))
    if small:
        label(pad, h - 68, "Rates and delays are medians of three runs.", 17, MUTED)
        label(pad, h - 44, "Flash Exec reports frame limits as errors.", 17, MUTED)
        label(pad, h - 20, "Peers include full-length replies at the cap.", 17, MUTED)
    else:
        label(
            pad,
            h - 52,
            "Rates and delays are medians of three runs. Counts include all three runs.",
            19,
            MUTED,
        )
        label(
            pad,
            h - 22,
            "Flash Exec reports frame limits as errors. Peers include full-length replies at the cap.",
            19,
            MUTED,
        )
    svg.extend(["</g>", "</svg>"])
    return "\n".join(svg) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = {k: dict(aggregate([load(DATA, k, i) for i in passes(k)])) for k, *_ in SERIES}
    for small in (False, True):
        name = f"sustained-tts{'-small' if small else ''}.svg"
        path = DATA.parents[2] / "docs" / name
        svg = draw(data, small)
        if args.check:
            if path.read_text() != svg:
                raise SystemExit(f"out of date {path}")
        else:
            path.write_text(svg)


if __name__ == "__main__":
    main()
