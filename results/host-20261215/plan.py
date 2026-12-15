"""Print the launch order for the matched Qwen3-0.6B study."""
import csv
import sys


ORDERS = ("abdc", "bcad", "cdba", "dacb")


def cases():
    # The four orders balance position and immediate predecessors. The
    # longer wait is a separate within-engine control after each rotation.
    series = ("per-token", "two-cores", "interval-8")
    variants = {"a": ("flash", 0), "b": ("flash", 50), "c": ("vllm", None),
                "d": ("sglang", None), "e": ("flash", 500)}
    for shift, card in enumerate("ab"):
        for index in range(4):
            order = ORDERS[(index + 2 * shift) % 4]
            start = (index + shift) % len(series)
            position = 0
            for suite in series[start:] + series[:start]:
                primary = suite == "per-token"
                for key in order + ("e" if primary else ""):
                    engine, wait = variants[key]
                    first = (index + shift + "abcde".index(key)) % 2 == 0
                    for enabled in ((first, not first) if primary else (True,)):
                        position += 1
                        if engine == "flash":
                            case = f"flash-{1 + enabled}-{wait}"
                        else:
                            case = engine + ("-on" if enabled else "-off")
                        yield dict(card=card, block=index + 1, position=position, suite=suite,
                                   cores=2 if suite == "two-cores" else 16,
                                   interval=8 if suite == "interval-8" else 1,
                                   engine=engine, case=case, overlap=enabled,
                                   poll_us=wait, path=f"qwen3-0.6b/{suite}/{case}.{card}{index+1}")

    # A second phase only changes the implementation of the frame window
    # and its depth. Each of its four rounds starts a new block on each card.
    for shift, card in enumerate("ab"):
        for index in range(4):
            for position, key in enumerate(ORDERS[(index + 2 * shift) % 4], 1):
                window = "sender" if key in "ac" else "fifo"
                depth = 1 if key in "ab" else 2
                case = f"{window}-{depth}"
                yield dict(card=card, block=index + 1, position=position, suite="window",
                           cores=16, interval=1, engine="flash", case=case, overlap=depth == 2,
                           poll_us=50, path=f"qwen3-0.6b/window/{case}.{card}{index+1}")


if __name__ == "__main__":
    writer = csv.DictWriter(sys.stdout, next(cases()).keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(cases())
