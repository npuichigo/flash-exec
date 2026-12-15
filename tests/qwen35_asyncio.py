"""Real Qwen3.5-0.8B validation. No Python model or tokenizer dependencies."""
import asyncio
from pathlib import Path
import sys
import tempfile
import struct

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from flash_stream import FlashStream, Qwen35

EOS = 248046
# France, Germany, Italy, Japan, Spain, Poland, Austria and Portugal.
COUNTRIES = [9338, 9564, 14898, 6124, 17163, 26707, 33741, 32208]
CITIES = [[57590], [91149], [49, 617], [51076, 15560], [218787], [95546, 654],
          [34369, 14517], [43, 284, 5782]]


def prompt(index):
    return [248045, 846, 198, 3710, 369, 279, 6511, 314, COUNTRIES[index],
            30, 17308, 1132, 440, 279, 3177, 803, 13, EOS, 198, 248045, 74455,
            198, 248068, 271, 248069, 271]


def rejects(action, exception):
    try:
        action()
    except exception:
        return
    raise AssertionError("accepted invalid arguments")


async def main(lib, path):
    for n in (-1, 0, 7, 9, 248328):
        rejects(lambda: Qwen35(draft_vocab=n), ValueError)
    rejects(lambda: FlashStream(lib, path, 2, qwen35=Qwen35(), temperature=0.7), ValueError)
    with tempfile.NamedTemporaryFile() as f:
        for data in (b"x", struct.pack("<4sIII", b"FX35", 1, 24, 248320)):
            f.seek(0)
            f.write(data)
            f.flush()
            rejects(lambda: FlashStream(lib, f.name, 2, qwen35=Qwen35()), RuntimeError)
    for rows, depth, opts in (
            (256, 2, Qwen35()),
            (9, 2, Qwen35(draft_vocab=32768)),
            (8, 1, Qwen35(graphs=False)),
            (256, 2, Qwen35(check_before_launch=False)),
            (256, 2, Qwen35(early_readback=False)),
            (8, 2, Qwen35(mtp=False))):
        with FlashStream(lib, path, 8, 64, rows, depth, stream_interval=3, qwen35=opts,
                         poll_us=50 if rows == 9 else 0,
                         prefill_delay_steps=4 if rows == 9 else 0) as stream:
            async def ask(i):
                chunks = [part async for part in stream.generate(prompt(i), 24, stop_ids=[EOS, 248044])]
                if [x for part in chunks for x in part] != CITIES[i] + [EOS]:
                    raise AssertionError((i, opts, chunks))
                if len(chunks[0]) != 1 or max(map(len, chunks)) > 3:
                    raise AssertionError("unexpected streaming interval")

            await asyncio.gather(*(ask(i) for i in range(8)))
            ongoing = stream.generate(prompt(0), 39)
            if await anext(ongoing) != CITIES[0]:
                raise AssertionError("missing first token")
            await ongoing.aclose()
            # Force cancellation and reuse of all slots under continuous admission.
            await asyncio.gather(*(ask(i % 8) for i in range(19)))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
