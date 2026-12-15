"""Draw the three schedules at the same time scale for the Omni guide."""

import argparse
import json

from report import HERE, summarize

TEXT, SPEECH, WAVE, AUDIO = "#83c5ff", "#62f1c5", "#c2a8ff", "#ffd184"
WHITE, MUTED = "#f1f8fc", "#b1c8d7"


def figure(rows, compact):
    w, h, left, margin = (518, 618, 25, 25) if compact else (1104, 488, 211, 35)
    right = w - margin
    data = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"'
            ' role="img" aria-labelledby="title desc">'
        ),
        '<title id="title">Three ways to schedule Qwen2.5-Omni on one H100</title>',
        (
            '<desc id="desc">Each bar spans a stage, including waits. Starting the waveform decoder'
            " early accounts for most of the reduction in time to first audio.</desc>"
        ),
        f'<rect width="{w}" height="{h}" rx="18" fill="#0b1c2a"/>',
        '<g font-family="Lato, Helvetica Neue, Arial, sans-serif">',
    ]
    add = data.append

    def label(x, y, text, size, color=WHITE, weight=600, align="start"):
        add(
            f'<text x="{x:g}" y="{y}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{align}">{text}</text>'
        )

    def line(x, top, bottom, color):
        add(f'<path d="M{x:g} {top}V{bottom}" stroke="{color}"/>')

    def time(ms):
        return round(left + (right - left) * ms / 3600, 1)

    label(margin, 40, "When can playback begin?", 28 if compact else 30, WHITE, 800)
    label(
        margin if compact else right,
        70 if compact else 39,
        "Qwen2.5-Omni-3B  ·  H100  ·  Blue image + speech",
        18,
        MUTED,
        600,
        "start" if compact else "end",
    )
    legend_y = 108 if compact else 79
    legend = (("Thinker", TEXT), ("Talker", SPEECH), ("Token2Wav", WAVE), ("First audio", AUDIO))
    for x, (name, color) in zip((26, 134, 228, 373) if compact else (36, 184, 318, 506), legend):
        add(f'<circle cx="{x + 5}" cy="{legend_y - 6}" r="5" fill="{color}"/>')
        label(x + 18, legend_y, name, 18, color)
    axis = 146 if compact else 122
    for tick in range(0, 3600, 1000 if compact else 500):
        x = time(tick)
        label(x, axis, f"{tick / 1000:g} s", 16, MUTED, 600, "middle")
        if not compact:
            line(x, axis + 11, h - 58, "#263e50")

    for index, row in enumerate(rows):
        y = (195 + index * 132) if compact else (145 + index * 101)
        if compact:
            for tick in range(0, 3600, 1000):
                line(time(tick), y - 4, y + 57, "#2b4355")
        label(margin, y - 14 if compact else y + 15, row["schedule"].capitalize(), 21, WHITE, 800)
        label(
            165 if compact else margin,
            y - 14 if compact else y + 42,
            f"Text {row['text_done_ms']:.0f} ms",
            17,
            MUTED,
        )
        label(
            right if compact else margin,
            y - 14 if compact else y + 66,
            f"Done {row['done_ms']:,.0f} ms",
            17,
            MUTED,
            600,
            "end" if compact else "start",
        )
        spans = (
            (0, row["text_done_ms"], TEXT),
            (row["talk_start_ms"], row["codes_done_ms"], SPEECH),
            (row["render_start_ms"], row["done_ms"], WAVE),
        )
        for lane, (a, b, color) in enumerate(spans):
            add(
                f'<rect x="{time(a)}" y="{y + lane * 20}" width="{time(b) - time(a):.1f}" '
                f'height="13" rx="4" fill="{color}"/>'
            )
        x = time(row["first_audio_ms"])
        line(x, y + 40, y + 77, AUDIO)
        add(
            f'<circle cx="{x}" cy="{y + 46}" r="6" stroke="#0b1c2a" stroke-width="2" fill="{AUDIO}"/>'
        )
        label(x + 10, y + 81, f"{row['first_audio_ms']:,.0f} ms", 20, AUDIO, 800)
    label(
        margin,
        h - 21,
        "Warm replay  ·  Median stage spans include waits"
        if compact
        else "Warm replay   ·   Six runs per schedule   ·   Median stage spans include waits   ·   Audio is ready at the first chunk",
        17,
        MUTED,
    )
    return "\n".join([*data, "</g>", "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = json.loads((HERE / "measurements.json").read_text())
    rows = [row for row in summarize(report) if row["case"] == "blue"]
    for small, name in [(False, "omni.svg"), (True, "omni-small.svg")]:
        target = HERE.parents[1] / "docs" / name
        svg = figure(rows, small)
        if args.check:
            if svg != target.read_text():
                raise SystemExit(f"stale figure {name}")
        else:
            target.write_text(svg)


if __name__ == "__main__":
    main()
