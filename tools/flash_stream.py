"""Linux asyncio adapter for the native request senders (one event loop per engine)."""
import asyncio
import ctypes as ct
import itertools
import math
import operator
import os
from dataclasses import dataclass


def _integer(value, label, maximum=2**31 - 1):
    value = operator.index(value)
    if not 0 <= value <= maximum:
        raise ValueError(f"{label} outside [0, {maximum}]")
    return value


def _tokens(values):
    # ctypes truncates out-of-range integers. Reject them before crossing the ABI.
    return (ct.c_int * len(values))(*(_integer(value, "token ID") for value in values))


@dataclass(frozen=True)
class Qwen35:
    """Greedy Qwen3.5-0.8B. Only the optional draft head can use fewer vocabulary rows."""

    mtp: bool = True
    draft_vocab: int = 248320
    graphs: bool = True
    early_readback: bool = True
    check_before_launch: bool = True

    def __post_init__(self):
        for key in ("mtp", "graphs", "early_readback", "check_before_launch"):
            if not isinstance(getattr(self, key), bool):
                raise TypeError(f"{key} must be a bool")
        vocab = _integer(self.draft_vocab, "draft_vocab", 248320)
        if vocab < 8 or vocab % 8:
            raise ValueError("draft_vocab must be a multiple of 8 in [8, 248320]")


class _Config(ct.Structure):
    """Match Config in src/adapters/stream.cpp. Pass the size on every open."""

    _fields_ = [("slots", ct.c_int), ("context", ct.c_int), ("rows", ct.c_int),
                ("depth", ct.c_int), ("poll_us", ct.c_int), ("temperature", ct.c_float),
                ("top_p", ct.c_float), ("seed", ct.c_uint), ("qwen35", ct.c_int),
                ("draft_vocab", ct.c_int), ("graphs", ct.c_int), ("early_readback", ct.c_int),
                ("check_before_launch", ct.c_int), ("prefill_delay_steps", ct.c_int),
                ("prefill_delay_min_decode", ct.c_int)]


def configure(path):
    lib = ct.CDLL(os.path.abspath(os.fspath(path)))
    p, i, s, n = ct.c_void_p, ct.c_int, ct.c_char_p, ct.c_size_t
    for name, inputs, result in (
            ("open", [s, i, i, i, i, p, s, n], p),
            ("close", [p], None), ("group", [p, i], None), ("stop", [p, i], None),
            ("start", [p, i, p, i, i, s, n], i), ("take", [p, p, i], i)):
        fn = getattr(lib, "flash_stream_" + name)
        fn.argtypes, fn.restype = inputs, result
    if hasattr(lib, "flash_stream_start_until"):
        fn = lib.flash_stream_start_until
        fn.argtypes, fn.restype = [p, i, p, i, i, p, i, s, n], i
    if hasattr(lib, "flash_stream_start_chunked"):
        fn = lib.flash_stream_start_chunked
        fn.argtypes, fn.restype = [p, i, p, i, i, p, i, i, s, n], i
    if hasattr(lib, "flash_stream_open_config"):
        fn = lib.flash_stream_open_config
        fn.argtypes, fn.restype = [s, ct.POINTER(_Config), n, p, s, n], p
    if hasattr(lib, "flash_stream_open_top20"):
        fn = lib.flash_stream_open_top20
        fn.argtypes = [s, i, i, i, i, ct.c_float, ct.c_float, ct.c_uint, p, s, n]
        fn.restype = p
    if hasattr(lib, "flash_stream_open_qwen35"):
        fn = lib.flash_stream_open_qwen35
        fn.argtypes = [s, i, i, i, i, i, i, i, i, p, s, n]
        fn.restype = p
    return lib


def _open(lib, path, config, status):
    if hasattr(lib, "flash_stream_open_config"):
        # Use the shortest ABI prefix that expresses the requested settings.
        size = _Config.prefill_delay_steps.offset
        if config.prefill_delay_steps:
            size = _Config.prefill_delay_min_decode.offset
        if config.prefill_delay_min_decode:
            size = ct.sizeof(config)
        return lib.flash_stream_open_config(path, ct.byref(config), size, *status)
    if config.prefill_delay_min_decode:
        raise RuntimeError("rebuild the stream library to enable prefill_delay_min_decode")
    if config.prefill_delay_steps:
        raise RuntimeError("rebuild the stream library to enable prefill_delay_steps")
    # The previous shared libraries support active polling only.
    if config.poll_us:
        raise RuntimeError("rebuild the stream library to enable poll_us")
    setup = (path, config.slots, config.context, config.rows, config.depth)
    if config.qwen35:
        if not hasattr(lib, "flash_stream_open_qwen35"):
            raise RuntimeError("use a CUDA build with FLASH_EXEC_BUILD_QWEN35=ON")
        return lib.flash_stream_open_qwen35(*setup, config.draft_vocab, config.graphs,
                                            config.early_readback, config.check_before_launch, *status)
    if config.temperature:
        if not hasattr(lib, "flash_stream_open_top20"):
            raise RuntimeError("rebuild the stream library to enable sampling")
        return lib.flash_stream_open_top20(*setup, config.temperature, config.top_p, config.seed, *status)
    return lib.flash_stream_open(*setup, *status)


DEFAULT_POLL_US = 50  # Mirrors flash::Limits::default_poll_us.


class FlashStream:
    """One native engine owned by the current asyncio loop. Close it with a with block.

    poll_us is an interruptible wait between unsuccessful native device polls.
    Zero keeps the worker active. The event loop always receives fd notifications.
    prefill_delay_steps lets new prompts wait for up to this many decode launches.
    prefill_delay_min_decode skips this delay below the given decode batch size.
    """

    def __init__(self, library, weights, slots, context=2048, rows=4096, depth=2, *,
                 stream_interval=1, temperature=0., top_p=1., top_k=20, min_p=0., seed=0,
                 qwen35=None, poll_us=DEFAULT_POLL_US, prefill_delay_steps=0, prefill_delay_min_decode=0):
        self.session = None
        slots = _integer(slots, "slots", 1024)
        context = _integer(context, "context", 40960)
        rows = _integer(rows, "rows", 16384)
        depth = _integer(depth, "depth", 2)
        poll_us = _integer(poll_us, "poll_us")
        prefill_delay_steps = _integer(prefill_delay_steps, "prefill_delay_steps")
        prefill_delay_min_decode = _integer(prefill_delay_min_decode, "prefill_delay_min_decode")
        seed = _integer(seed, "seed", 2**32 - 1)
        stream_interval = _integer(stream_interval, "stream interval", 40960)
        weights = os.fsencode(weights)
        if b"\0" in weights:
            raise ValueError("invalid checkpoint path")
        if not slots or not context or rows < slots or not depth:
            raise ValueError("need context > 0, rows >= slots > 0 and depth 1 or 2")
        if (not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1
                or top_k != 20 or min_p != 0):
            raise ValueError("expected nonnegative temperature, 0 < top_p <= 1, top_k=20, min_p=0 and uint32 seed")
        if not 1 <= stream_interval <= 40960:
            raise ValueError("invalid stream interval")
        self.stream_interval = stream_interval
        self.loop = asyncio.get_running_loop()
        self.lib = configure(library)
        if stream_interval > 1 and not hasattr(self.lib, "flash_stream_start_chunked"):
            raise RuntimeError("rebuild the stream library to enable grouped delivery")
        self.error = ct.create_string_buffer(512)
        fd = ct.c_int()
        self.clients = {}
        self.requests = []
        self.ids = itertools.count()
        self.buffer = (ct.c_int * 8192)()
        config = _Config(slots, context, rows, depth, poll_us, temperature, top_p, seed)
        config.prefill_delay_steps = prefill_delay_steps
        config.prefill_delay_min_decode = prefill_delay_min_decode
        status = (ct.byref(fd), self.error, len(self.error))
        if qwen35 is not None:
            if not isinstance(qwen35, Qwen35):
                raise TypeError("qwen35 must be a Qwen35 configuration")
            if temperature or top_p != 1:
                raise ValueError("Qwen3.5 supports greedy decoding only")
            if context > 8188:
                raise ValueError("Qwen3.5 supports contexts up to 8188 tokens")
            config.qwen35 = 1
            config.draft_vocab = qwen35.draft_vocab if qwen35.mtp else 0
            config.graphs = qwen35.graphs
            config.early_readback = qwen35.early_readback
            config.check_before_launch = qwen35.check_before_launch
        self.session = _open(self.lib, weights, config, status)
        if not self.session:
            raise RuntimeError(self.error.value.decode())
        self.fd = fd.value
        try:
            self.loop.add_reader(self.fd, self._receive)
        except BaseException:
            self.lib.flash_stream_close(self.session)
            self.session = None
            raise

    def __enter__(self):
        if not self.session:
            raise RuntimeError("engine closed")
        return self

    def __exit__(self, *_):
        self.close()

    def _receive(self):
        if not self.session:
            return
        n = self.lib.flash_stream_take(self.session, self.buffer, len(self.buffer) // 2)
        if n < 0:
            self.close()
            return
        for i in range(0, 2*n, 2):
            key, token = self.buffer[i], self.buffer[i+1]
            # The native side releases an ID only when take() drains its
            # terminal notification. Until then a cancelled ID stays reserved.
            client = self.clients.pop(key, None) if token < 0 else self.clients.get(key)
            if client is not None:
                client.put_nowait(token)

    def _start_ready(self):
        # Only requests available in this event-loop turn share an admission.
        if not self.session:
            return
        self.lib.flash_stream_group(self.session, 1)
        try:
            for key, ids, outputs, stops in self.requests:
                client = self.clients.get(key)
                if client is None:
                    self.clients.pop(key, None)  # cancelled before submission
                    continue
                if self.stream_interval > 1:
                    status = self.lib.flash_stream_start_chunked(
                        self.session, key, ids, len(ids), outputs, stops, len(stops) if stops else 0,
                        self.stream_interval, self.error, len(self.error))
                elif stops is None:
                    status = self.lib.flash_stream_start(self.session, key, ids, len(ids), outputs,
                                                         self.error, len(self.error))
                else:
                    status = self.lib.flash_stream_start_until(self.session, key, ids, len(ids), outputs,
                                                               stops, len(stops), self.error, len(self.error))
                if status:
                    self.clients.pop(key)  # rejected, no native notification
                    client.put_nowait(RuntimeError(self.error.value.decode()))
        finally:
            self.lib.flash_stream_group(self.session, 0)
            self.requests.clear()

    async def generate(self, prompt, outputs, *, stop_ids=()):
        if not self.session:
            raise RuntimeError("engine closed")
        if self.loop is not asyncio.get_running_loop():
            raise RuntimeError("generate must run on the loop that opened the engine")
        outputs = _integer(outputs, "outputs")
        ids = _tokens(prompt)
        if stop_ids and not hasattr(self.lib, "flash_stream_start_until"):
            raise RuntimeError("rebuild the stream library to enable stop IDs")
        stops = _tokens(stop_ids) if stop_ids else None
        key = next(self.ids) % (2**31)
        while key in self.clients:
            key = next(self.ids) % (2**31)
        self.clients[key] = client = asyncio.Queue()
        if not self.requests:
            self.loop.call_soon(self._start_ready)
        self.requests.append((key, ids, outputs, stops))
        part = []
        target = 1
        try:
            while True:
                token = await client.get()
                if isinstance(token, Exception):
                    raise token
                if token < 0:
                    if token == -1:
                        if part:
                            yield part
                        return
                    if token == -2:
                        raise asyncio.CancelledError
                    raise RuntimeError("native generation failed")
                if self.stream_interval == 1:
                    yield [token]
                    continue
                part.append(token)
                if len(part) == target:
                    yield part
                    part = []
                    target = self.stream_interval
        finally:
            # A slow reader can outlive its native operation and ID. Never
            # cancel a new owner of that ID or route old notices to it.
            if self.session and self.clients.get(key) is client:
                self.clients[key] = None
                self.lib.flash_stream_stop(self.session, key)

    def close(self):
        if self.session:
            session, self.session = self.session, None
            try:
                if not self.loop.is_closed():
                    self.loop.remove_reader(self.fd)
            finally:
                self.lib.flash_stream_close(session)
                self.requests.clear()
                for client in self.clients.values():
                    if client is not None:
                        client.put_nowait(RuntimeError("engine closed"))
                self.clients.clear()
