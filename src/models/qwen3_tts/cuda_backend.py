"""Own CUDA graph captures, caches and device weights without importing PyTorch."""

import ctypes as ct
from contextlib import contextmanager
from pathlib import Path
from weakref import finalize

import numpy as np

from .batching import Graph
from .runtime import Generator, Wave
from .weights import Tensor, checkpoint


def _library():
    lib = ct.CDLL(str(Path(__file__).with_name("_pipeline.so")))
    if not hasattr(lib, "tts_open"):
        raise RuntimeError("rebuild flash_tts with -DFLASH_EXEC_BACKEND=cuda")
    ptr = ct.c_void_p
    integer = ct.c_int
    error = [ct.c_char_p, ct.c_size_t]
    lib.tts_open.argtypes = [
        integer,
        ct.POINTER(Tensor),
        integer,
        ct.POINTER(ptr),
        *error,
    ]
    lib.tts_capture.argtypes = [
        ptr,
        integer,
        integer,
        integer,
        integer,
        integer,
        ct.POINTER(ptr),
        ct.POINTER(Generator),
        ct.POINTER(Wave),
        *error,
    ]
    lib.tts_capture_batch.argtypes = [
        ptr,
        integer,
        integer,
        integer,
        integer,
        integer,
        integer,
        ct.POINTER(ptr),
        ct.POINTER(Graph),
        integer,
        ct.POINTER(ptr),
        *error,
    ]
    lib.tts_prepare.argtypes = [ptr, integer, ptr, ptr, integer, ptr, *error]
    lib.tts_device.argtypes = [integer, ct.POINTER(integer), *error]
    for fn in (lib.tts_close, lib.tts_destroy):
        fn.argtypes = [ptr]
        fn.restype = None
    return lib


def _call(fn, *args):
    error = ct.create_string_buffer(1024)
    if fn(*args, error, len(error)):
        raise RuntimeError(error.value.decode(errors="replace"))


class CudaModel:
    def __init__(self, path, device):
        self.device = device
        self.lib = _library()
        self.handle = ct.c_void_p()
        with checkpoint(path) as tensors:
            _call(self.lib.tts_open, device, tensors, len(tensors), ct.byref(self.handle))
        finalize(self, self.lib.tts_close, self.handle)

    def capture(self, capacity, limit, first, chunk, sample):
        return Graphs(self, capacity, limit, first, chunk, sample)

    def capture_batch(self, slots, *, capacity, limit, first, chunk, sample, mix_prompts=False):
        return BatchGraphs(self, slots, capacity, limit, first, chunk, sample, mix_prompts)


def _destroy(model, handle):
    # Holding this reference keeps the shared model alive until the last
    # session has released all graph executables that point into its weights.
    model.lib.tts_destroy(handle)


class Graphs:
    def __init__(self, model, capacity, limit, first, chunk, sample):
        self.model = model
        self.handle = ct.c_void_p()
        self.talker = Generator()
        self.waves = (Wave * (1 if first == chunk else 2))()
        _call(
            model.lib.tts_capture,
            model.handle,
            capacity,
            limit,
            first,
            chunk,
            int(sample),
            ct.byref(self.handle),
            ct.byref(self.talker),
            self.waves,
        )
        finalize(self, _destroy, model, self.handle)

    @contextmanager
    def activate(self):
        previous = ct.c_int()
        _call(self.model.lib.tts_device, self.model.device, ct.byref(previous))
        try:
            yield
        finally:
            if previous.value != self.model.device:
                _call(self.model.lib.tts_device, previous.value, None)

    def prepare(self, words, codes, draws, *, slot=0):
        text = np.asarray(words, dtype=np.int32)
        control = np.asarray(codes, dtype=np.int32)
        _call(
            self.model.lib.tts_prepare,
            self.handle,
            slot,
            text.ctypes.data,
            control.ctypes.data,
            len(text),
            draws.ctypes.data,
        )


class BatchGraphs(Graphs):
    history = 0

    def __init__(self, model, slots, capacity, limit, first, chunk, sample, mix_prompts):
        self.mixed = ct.c_void_p()
        self.model = model
        self.handle = ct.c_void_p()
        self.graphs = (Graph * (slots * (3 if first == chunk else 4)))()
        _call(
            model.lib.tts_capture_batch,
            model.handle,
            capacity,
            limit,
            first,
            chunk,
            int(sample),
            slots,
            ct.byref(self.handle),
            self.graphs,
            len(self.graphs),
            ct.byref(self.mixed) if mix_prompts else None,
        )
        finalize(self, _destroy, model, self.handle)
