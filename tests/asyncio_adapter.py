"""Exercise the installed-style Python adapter against the real Qwen3-0.6B library."""
import asyncio
import itertools
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from flash_stream import FlashStream


async def main(library, weights):
    france = [785, 6722, 315, 9625, 374]
    germany = [785, 6722, 315, 9856, 374]
    with FlashStream(library, weights, 2, context=32, rows=16, stream_interval=2) as engine:
        async def collect(prompt, stops=()):
            return [part async for part in engine.generate(prompt, 2, stop_ids=stops)]

        # Force the ID counter to wrap while two streams share a batch.
        engine.ids = itertools.count(2**31 - 1)
        answers = await asyncio.gather(collect(france, [12095]), collect(germany))
        if answers != [[[12095]], [[19846], [13]]]:
            raise AssertionError(answers)

        for malformed in ([2**32 + 785], [-1]):
            try:
                await collect(malformed)
            except ValueError:
                pass
            else:
                raise AssertionError("token ID must fit the C interface")

        request = engine.generate(france, 12)
        if await anext(request) != [12095]:
            raise AssertionError("missing first token")
        await request.aclose()
        if await collect(france) != [[12095], [13]]:
            raise AssertionError("slot was not reusable after cancellation")

    engine.close()
    try:
        await collect(france)
    except RuntimeError as exc:
        if str(exc) != "engine closed":
            raise
    else:
        raise AssertionError("generation after close")

    # A loop without fd support must release the native engine on setup failure.
    loop = asyncio.get_running_loop()
    with patch.object(loop, "add_reader", side_effect=NotImplementedError):
        try:
            FlashStream(library, weights, 1, context=32, rows=8)
        except NotImplementedError:
            pass
        else:
            raise AssertionError("unreported event loop registration failure")


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
