"""Exercise the installed-style Python adapter against the real Qwen3-0.6B library."""
import asyncio
import ctypes as ct
import itertools
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from flash_stream import FlashStream, _Config, configure


async def main(library, weights):
    france = [785, 6722, 315, 9625, 374]
    germany = [785, 6722, 315, 9856, 374]
    for invalid in (-1, 2**31, 1.5):
        try:
            FlashStream(library, weights, 2, poll_us=invalid)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError("invalid polling interval")

    lib = configure(library)
    fd = ct.c_int(-1)
    error = ct.create_string_buffer(256)
    config = _Config(2, 32, 16, 2, -1, 0., 1., 0)
    for size, reason in [(1, b"configuration"), (ct.sizeof(config), b"negative device poll")]:
        session = lib.flash_stream_open_config(b"unused", ct.byref(config), size, ct.byref(fd),
                                               error, len(error))
        if session or fd.value != -1 or reason not in error.value:
            raise AssertionError((size, error.value))

    with FlashStream(library, weights, 2, context=32, rows=16, stream_interval=2, poll_us=50) as engine:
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
