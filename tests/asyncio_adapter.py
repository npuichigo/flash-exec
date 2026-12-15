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
        for field in ("poll_us", "prefill_delay_steps", "prefill_delay_min_decode"):
            try:
                FlashStream(library, weights, 2, **{field: invalid})
            except (ValueError, TypeError):
                pass
            else:
                raise AssertionError(f"invalid {field}")

    lib = configure(library)
    fd = ct.c_int(-1)
    error = ct.create_string_buffer(256)
    config = _Config(2, 32, 16, 2, -1, 0., 1., 0)
    for size, reason in [(1, b"configuration"),
                         (_Config.prefill_delay_steps.offset, b"negative device poll"),
                         (_Config.prefill_delay_min_decode.offset, b"negative device poll"),
                         (ct.sizeof(config) - 1, b"configuration"),
                         (ct.sizeof(config), b"negative device poll")]:
        session = lib.flash_stream_open_config(b"unused", ct.byref(config), size, ct.byref(fd),
                                               error, len(error))
        if session or fd.value != -1 or reason not in error.value:
            raise AssertionError((size, error.value))

    with FlashStream(library, weights, 2, context=32, rows=16, stream_interval=2,
                     poll_us=50, prefill_delay_steps=2, prefill_delay_min_decode=1) as engine:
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

        # Withhold notifications so the first native operation still owns
        # its ID after the Python task is cancelled. Force another wrap.
        loop = asyncio.get_running_loop()
        loop.remove_reader(engine.fd)
        submitted = asyncio.Event()
        start = engine._start_ready

        def submit():
            start()
            submitted.set()

        with patch.object(engine, "_start_ready", submit):
            engine.ids = itertools.count(42)
            abandoned = asyncio.create_task(collect(france))
            await submitted.wait()
            submitted.clear()
            abandoned.cancel()
            try:
                await abandoned
            except asyncio.CancelledError:
                pass
            else:
                raise AssertionError("expected task cancellation")
            engine.ids = itertools.count(42)
            pending = asyncio.create_task(collect(germany))
            await submitted.wait()
        loop.add_reader(engine.fd, engine._receive)
        if await pending != [[19846], [13]]:
            raise AssertionError("old completion reached a new reader")

        # Once the terminal notice has arrived, reusing the ID is safe even
        # if the first Python generator still has buffered replies.
        engine.ids = itertools.count(17)
        slow = engine.generate(france, 1)
        if await anext(slow) != [12095]:
            raise AssertionError("missing buffered reply")
        while 17 in engine.clients:
            await asyncio.sleep(0)
        engine.ids = itertools.count(17)
        pending = asyncio.create_task(collect(germany))
        await asyncio.sleep(0)
        await slow.aclose()
        if await pending != [[19846], [13]]:
            raise AssertionError("closing an old reader cancelled a reused ID")

        # No terminal event follows a rejection before engine submission.
        try:
            await collect([])
        except RuntimeError:
            pass
        else:
            raise AssertionError("accepted an empty prompt")
        if engine.clients:
            raise AssertionError("leaked a completed or rejected request ID")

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
