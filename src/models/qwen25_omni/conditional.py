"""Own the executable that connects three captured graphs on the GPU."""

import ctypes as ct
import weakref
from pathlib import Path


class Conditional:
    def __init__(self, stage, parts):
        lib = ct.CDLL(str(Path(__file__).with_name("_pipeline.so")))
        if not hasattr(lib, "flash_omni_conditional"):
            raise RuntimeError(
                "conditional diffusion needs FLASH_EXEC_BACKEND=cuda and CUDA 12.8 or newer"
            )
        create = lib.flash_omni_conditional
        create.argtypes = [ct.c_void_p] * 5 + [
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_int,
            ct.c_char_p,
            ct.c_size_t,
        ]
        create.restype = ct.c_void_p
        destroy = lib.flash_omni_destroy
        destroy.argtypes = [ct.c_void_p]
        destroy.restype = None
        # Keep the three private PyTorch graph pools alive between launches.
        self.parts = parts
        error = ct.create_string_buffer(512)
        self.handle = create(
            *(part.raw_cuda_graph() for part in parts),
            stage.index.data_ptr(),
            stage.control.data_ptr(),
            stage.steps,
            stage.device_pcm.data_ptr(),
            stage.pcm.data_ptr(),
            stage.pcm.numel(),
            error,
            len(error),
        )
        if not self.handle:
            raise RuntimeError(error.value.decode())
        weakref.finalize(self, destroy, self.handle)

    def raw_cuda_graph_exec(self):
        return self.handle
