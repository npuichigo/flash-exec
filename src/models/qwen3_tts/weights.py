"""Borrow checkpoint tensor views only for the synchronous native upload."""

import ctypes as ct
import json
import math
import mmap
import sys
from contextlib import ExitStack, contextmanager


class Tensor(ct.Structure):
    _fields_ = [
        ("name", ct.c_char_p),
        ("data", ct.c_void_p),
        ("bytes", ct.c_size_t),
        ("element_size", ct.c_int),
        ("rank", ct.c_int),
        ("shape", ct.c_int64 * 4),
    ]


def _views(mapping, prefix, dtype):
    size = int.from_bytes(mapping[:8], "little")
    offset = 8 + size
    if not 0 < size <= 100_000_000 or offset > len(mapping):
        raise ValueError("invalid safetensors header")
    address = ct.addressof(ct.c_char.from_buffer(mapping))
    for name, entry in json.loads(mapping[8:offset]).items():
        if not name.startswith(prefix):
            continue
        start, end = entry["data_offsets"]
        shape = entry["shape"]
        width = {"BF16": 2, "F32": 4}[dtype]
        if (
            "\0" in name
            or entry["dtype"] != dtype
            or type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(mapping) - offset
            or len(shape) > 4
            or any(type(d) is not int or not 0 < d < 2**32 for d in shape)
            or end - start != math.prod(shape) * width
            or (offset + start) % width
        ):
            raise ValueError(f"invalid tensor {name}")
        yield Tensor(
            name.encode(),
            address + offset + start,
            end - start,
            width,
            len(shape),
            (ct.c_int64 * 4)(*shape),
        )


@contextmanager
def checkpoint(path):
    if sys.byteorder != "little":
        raise RuntimeError("little-endian host required")
    with ExitStack() as stack:
        tensors = []
        for folder, prefix, dtype in (
            (path, "talker.", "BF16"),
            (path / "speech_tokenizer", "decoder.", "F32"),
        ):
            source = stack.enter_context((folder / "model.safetensors").open("rb"))
            mapping = stack.enter_context(
                mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY)
            )
            tensors.extend(_views(mapping, prefix, dtype))
        yield (Tensor * len(tensors))(*tensors)
