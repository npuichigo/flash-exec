"""Load optional CUDA operations without touching the runtime on import."""

import ctypes as ct
from pathlib import Path


def operation(name, pointers, sizes):
    library = ct.CDLL(str(Path(__file__).with_name("_pipeline.so")))
    try:
        operation = getattr(library, "flash_omni_" + name)
    except AttributeError as exc:
        raise RuntimeError(
            f"CUDA operation {name} needs FLASH_EXEC_BACKEND=cuda or hopper and CUDA 12.8 or newer"
        ) from exc
    operation.argtypes = [ct.c_void_p] * pointers + sizes + [ct.c_void_p]
    operation.restype = ct.c_int
    return operation
