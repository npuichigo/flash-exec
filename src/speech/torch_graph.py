"""Capture padded graph widths for a shared native stage queue."""

import torch

from .batching import Graph


def upstream(slots, source):
    """Padding reads the reserved row, never another stream's scratch writes."""
    return slots.clamp_max(source.size(0) // 2)


class Replay:
    """Own all pinned and device storage borrowed by one graph descriptor."""

    def __init__(self, stage, key, lanes, fn, *, samples=0, position=0):
        stream = torch.cuda.current_stream()
        self.control = torch.empty(lanes, 3, dtype=torch.long, pin_memory=True)
        self.control[:, 0] = position
        self.control[:, 1] = position + 1
        self.control[:, 2] = torch.arange(lanes)
        self.routes = self.control.to(stream.device)
        self.output = torch.empty(
            (lanes, samples) if samples else (lanes,),
            dtype=torch.float32 if samples else torch.long,
            pin_memory=True,
        )

        def run():
            self.routes.copy_(self.control, non_blocking=True)
            values = fn(*self.routes.unbind(1))
            self.output.copy_(values.reshape_as(self.output), non_blocking=True)

        for _ in range(2):
            run()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            run()
        self.handle = Graph(
            stream.cuda_stream,
            self.graph.raw_cuda_graph_exec(),
            self.control.data_ptr(),
            self.output.data_ptr(),
            stage,
            key,
            lanes,
            samples,
        )
