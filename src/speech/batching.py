"""Thread-safe submission to the native multi-stage speech scheduler."""

import ctypes as ct
from collections import deque
from concurrent.futures import Future
from pathlib import Path
from threading import Condition, Thread, current_thread, local

import numpy as np


class Sequence(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ("begin", "end", "stop")] + [
        ("steps", ct.c_int)
    ]


class Graph(ct.Structure):
    _fields_ = (
        [(name, ct.c_void_p) for name in ("stream", "replay", "control", "output")]
        + [(name, ct.c_int) for name in ("stage", "key", "lanes", "samples")]
        + [("sequence", ct.POINTER(Sequence))]
    )


class _Admission(ct.Structure):
    _fields_ = [("budget", ct.c_int), ("schedule", ct.c_int)]


class _Stats(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in ("steps", "shared", "peak")]


_Deliver = ct.CFUNCTYPE(ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_float), ct.c_int)
_Finish = ct.CFUNCTYPE(None, ct.c_int, ct.c_void_p, ct.POINTER(_Stats), ct.c_char_p)
_Trace = ct.CFUNCTYPE(None, ct.c_int, ct.c_int, ct.POINTER(ct.c_int64), ct.c_int, ct.c_int)


class _Client(ct.Structure):
    _fields_ = [
        ("deliver", _Deliver),
        ("finish", _Finish),
        ("trace", _Trace),
    ]


def _library():
    lib = ct.CDLL(str(Path(__file__).with_name("_pipeline.so")))
    lib.speech_create.argtypes = []
    lib.speech_create.restype = ct.c_void_p
    lib.speech_publish.argtypes = [
        ct.c_void_p,
        ct.c_uint64,
        ct.c_uint64,
        ct.POINTER(_Admission),
        ct.c_int,
    ]
    lib.speech_publish.restype = None
    lib.speech_destroy.argtypes = [ct.c_void_p]
    lib.speech_destroy.restype = None
    lib.speech_run.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ct.POINTER(Graph),
        ct.c_int,
        ct.POINTER(_Client),
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
    ]
    lib.speech_run.restype = ct.c_int
    return lib


def widths(slots):
    """Round live rows up to a captured width. The last bucket fits exactly."""
    n = 1
    while n < slots:
        yield n
        n *= 2
    yield slots


def _shared_prefix(count, stages):
    # With two streams for three stages, keep the long renderer on its
    # own stream. Always retain the input stream for the first decoder.
    if type(count) is not int or not 1 <= count <= stages:
        raise ValueError(f"replay_streams must be an integer from 1 to {stages}")
    return stages - count + 1


def bind_replays(count, *stages):
    """Bind private launch descriptors, borrowing the same graphs and buffers."""
    shared = _shared_prefix(count, len(stages))
    if shared == 1:
        return stages
    result = list(stages)
    for i in range(1, shared):
        # A stage has one decoder descriptor or an array of window sizes.
        view = type(stages[i]).from_buffer_copy(stages[i])
        for graph in view if isinstance(view, ct.Array) else (view,):
            graph.stream = stages[0].stream
        result[i] = view
    return tuple(result)


class Request:
    """Cancellation of a running request completes after its last device work drains."""

    def __init__(self, service, inputs, admission, on_audio, on_text):
        self._service = service
        self._inputs = inputs
        self._admission = admission
        self._audio = on_audio
        self._text = on_text
        self._future = Future()
        self._published = 0
        self._stop = False
        self._error = None

    def cancel(self):
        """Request cancellation without waiting. Other rows can continue."""
        return self._service.cancel(self)

    def done(self):
        return self._future.done()

    def result(self, timeout=None):
        """Return per-request timings and batch counters, or raise the request error."""
        if not self.done() and self._service.in_callback():
            raise RuntimeError("cannot wait for a request inside a speech callback")
        return self._future.result(timeout)


class _Service:
    """The Python queue owns inputs and callbacks. All step scheduling is in C++."""

    def __init__(self, slots, pending, backend, trace, limit, stages, times, options):
        self.slots = slots
        self.pending = pending
        self.backend = backend
        self.limit = limit
        self.stages = stages
        self.times = times
        self.options = options
        self.trace = trace
        self.changed = Condition()
        self.aborted = False
        self.waiting = deque()
        self.active = [None] * slots
        self.closing = False
        self.failure = None
        self.lib = _library()
        self.handle = None
        self.thread = Thread(target=self._drive, name="flash-speech")
        self._worker = local()

    def in_callback(self):
        return current_thread() is self.thread or getattr(self._worker, "delivering", False)

    def start(self):
        with self.changed:
            if self.handle or self.closing:
                raise RuntimeError("speech service has already been started")
            self.handle = self.lib.speech_create()
            if not self.handle:
                raise MemoryError("could not create speech inbox")
            try:
                self.thread.start()
            except BaseException:
                self.lib.speech_destroy(self.handle)
                self.handle = None
                raise

    def submit(self, inputs, budget, schedule, on_audio, on_text):
        if not callable(on_audio) or (on_text is not None and not callable(on_text)):
            raise TypeError("speech callbacks must be callable")
        if not isinstance(budget, int) or not 2 <= budget <= self.limit:
            raise ValueError(f"speech_budget must be an integer from 2 to {self.limit}")
        with self.changed:
            if self.closing or not self.handle:
                raise RuntimeError(
                    "enter an open speech service before submitting"
                ) from self.failure
            if (
                len(self.waiting) + sum(r is not None for r in self.active)
                >= self.slots + self.pending
            ):
                raise BufferError("speech queue is full")
            request = Request(self, inputs, _Admission(budget, schedule), on_audio, on_text)
            self.waiting.append(request)
            self.changed.notify()
            return request

    def cancel(self, request):
        with self.changed:
            if request.done() or request._stop:
                return False
            request._stop = True
            if request in self.waiting:
                self.waiting.remove(request)
                request._future.cancel()
            elif request._published:
                self.lib.speech_publish(self.handle, 0, request._published, None, False)
            # If preparation has started, publish its stop with admission.
            self.changed.notify()
            return True

    def close(self, cancel):
        if self.in_callback():
            raise RuntimeError("cannot close a speech service inside its callback")
        with self.changed:
            self.closing = True
            if cancel:
                while self.waiting:
                    self.waiting.popleft()._future.cancel()
                stop = 0
                for request in self.active:
                    if request is not None:
                        request._stop = True
                        stop |= request._published
                if stop:
                    self.lib.speech_publish(self.handle, 0, stop, None, False)
            self.changed.notify()
        if self.thread.ident is not None:
            self.thread.join()
        if self.failure:
            raise RuntimeError("speech service failed") from self.failure

    def _reserve(self):
        # Reserve only free slots. Preparing their inputs can overlap
        # replays of other rows without holding the admission lock.
        with self.changed:
            while not self.aborted:
                if not self.waiting and self.closing:
                    break
                if self.waiting and None in self.active:
                    group = []
                    for slot, request in enumerate(self.active):
                        if request is None and self.waiting:
                            self.active[slot] = self.waiting.popleft()
                            group.append((slot, self.active[slot]))
                    return group
                self.changed.wait()
            return []

    def _prepare(self, group):
        prepare_many = getattr(self.backend, "prepare_many", None)
        if prepare_many is not None and len(group) > 1:
            try:
                prepare_many([(slot, r._inputs) for slot, r in group])
                return group
            except (ValueError, TypeError, IndexError):
                pass  # Isolate malformed inputs by retrying each prompt.
        prepared = []
        for slot, request in group:
            try:
                self.backend.prepare(*request._inputs, slot=slot)
                prepared.append((slot, request))
            except (ValueError, TypeError, IndexError, OverflowError) as exc:
                self._resolve(slot, error=exc)
        return prepared

    def _feed(self):
        try:
            arrivals = (_Admission * self.slots)()
            with self.backend.activate():
                while group := self._reserve():
                    prepared = self._prepare(group)
                    with self.changed:
                        if self.aborted:
                            break
                        ready = stop = 0
                        for slot, request in prepared:
                            request._inputs = None
                            request._published = 1 << slot
                            ready |= request._published
                            arrivals[slot] = request._admission
                            if request._stop:
                                stop |= request._published
                        if ready:
                            self.lib.speech_publish(self.handle, ready, stop, arrivals, False)
                            self.changed.notify_all()
                    del prepared, group
        except BaseException as exc:  # noqa: BLE001 - fail the service on a device error
            with self.changed:
                self.failure = exc
                self.closing = True
        finally:
            with self.changed:
                self.lib.speech_publish(self.handle, 0, 0, None, True)

    def _deliver(self, slot, token, ptr, count):
        request = self.active[slot]
        if request._stop or request._error is not None:
            return 1
        self._worker.delivering = True
        try:
            if count:
                request._audio(np.ctypeslib.as_array(ptr, shape=(count,)).copy())
            else:
                request._text(token)
            return 0
        except BaseException as exc:  # noqa: BLE001 - crossing a C callback
            request._error = exc
            return 1
        finally:
            self._worker.delivering = False

    def _resolve(self, slot, result=None, error=None):
        with self.changed:
            request = self.active[slot]
            self.active[slot] = None
            self.changed.notify()
            if request._stop:
                request._future.cancel()
            elif error is not None:
                request._future.set_exception(error)
            else:
                request._future.set_result(result)

    def _finish(self, slot, ptr, stats, error):
        try:
            if error is not None:
                exc = self.active[slot]._error
                if exc is None:
                    exc = RuntimeError(error.decode(errors="replace"))
                self._resolve(slot, error=exc)
                return
            times = self.times.from_address(ptr)
            result = {name: getattr(times, name) for name, _ in times._fields_}
            result["slot"] = slot
            result["batches"] = {
                stage: {name: getattr(stats[i], name) for name, _ in _Stats._fields_}
                for i, stage in enumerate(self.stages)
            }
            self._resolve(slot, result)
        except BaseException as exc:  # noqa: BLE001 - crossing a C callback
            self._resolve(slot, error=exc)

    def _trace(self, stage, key, routes, rows, lanes):
        if self.trace is None:
            return
        try:
            selected = tuple(
                (routes[i * 3 + 2], routes[i * 3], routes[i * 3 + 1]) for i in range(rows)
            )
            self.trace(self.stages[stage], key, selected, lanes)
        except BaseException as exc:  # noqa: BLE001 - drain before re-raising
            with self.changed:
                self.failure = exc
                self.closing = True
                self.trace = None
                self.changed.notify()

    def _drive(self):
        feeder = Thread(target=self._feed, name="flash-prepare")
        try:
            client = _Client(
                _Deliver(self._deliver),
                _Finish(self._finish),
                _Trace(self._trace) if self.trace else _Trace(),
            )
            message = ct.create_string_buffer(1024)
            backend = self.backend
            with backend.activate():
                feeder.start()
                failed = self.lib.speech_run(
                    self.handle,
                    self.slots,
                    backend.graphs,
                    len(backend.graphs),
                    client,
                    ct.byref(self.options),
                    message,
                    len(message),
                )
            if failed:
                raise RuntimeError(message.value.decode(errors="replace"))
        except BaseException as exc:  # noqa: BLE001 - propagate to every live or pending request
            with self.changed:
                self.failure = exc
                self.closing = True
                self.aborted = True
                self.changed.notify()
        finally:
            # Keep all borrowed pointers and the native inbox live while
            # a preparation or CUDA submission is finishing on the feeder.
            if feeder.ident is not None:
                feeder.join()
            with self.changed:
                if self.failure:
                    for request in (*self.active, *self.waiting):
                        if request is not None:
                            request._future.set_exception(self.failure)
                    self.waiting.clear()
                    self.active.clear()
                self.lib.speech_destroy(self.handle)
                self.handle = None
                # Completed request handles can outlive an entire service.
                # They must not pin graph pools or model weights.
                self.backend = None
                self.trace = None


class Batcher:
    """Use as a context manager. Normal exit drains requests. An exception cancels them."""

    def __init__(
        self, max_batch, max_pending, trace, capture, limit, stages, times, replay_streams
    ):
        if not isinstance(max_batch, int) or not 1 <= max_batch <= 64:
            raise ValueError("max_batch must be an integer from 1 to 64")
        if not isinstance(max_pending, int) or max_pending < 0:
            raise ValueError("max_pending must be a nonnegative integer")
        if trace is not None and not callable(trace):
            raise TypeError("trace must be callable")
        shared = _shared_prefix(replay_streams, len(stages))
        backend, options = capture(max_batch)
        # Each batcher owns a private table. Change only the launch
        # stream, before any requests can use the captured graphs.
        if shared > 1:
            first = next(g.stream for g in backend.graphs if g.stage == 0)
            for g in backend.graphs:
                if g.stage < shared:
                    g.stream = first
        self._service = _Service(
            max_batch, max_pending, backend, trace, limit, stages, times, options
        )

    def __enter__(self):
        self._service.start()
        return self

    def __exit__(self, kind, value, traceback):
        self.close(cancel=kind is not None)

    def close(self, *, cancel=False):
        """Stop admission and wait for accepted requests, optionally cancelling them."""
        self._service.close(cancel)
