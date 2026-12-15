"""Thread-safe submission to the native multi-stage speech scheduler."""

import ctypes as ct
from collections import deque
from concurrent.futures import Future
from pathlib import Path
from threading import Lock, Thread, current_thread, local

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


class _Stats(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in ("steps", "shared", "peak")]


_Admit = ct.CFUNCTYPE(ct.c_int, ct.c_int)
_Deliver = ct.CFUNCTYPE(ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_float), ct.c_int)
_Finish = ct.CFUNCTYPE(None, ct.c_int, ct.c_void_p, ct.POINTER(_Stats), ct.c_char_p)
_Trace = ct.CFUNCTYPE(None, ct.c_int, ct.c_int, ct.POINTER(ct.c_int64), ct.c_int, ct.c_int)


class _Client(ct.Structure):
    _fields_ = [
        ("admit", _Admit),
        ("cancelled", _Admit),
        ("deliver", _Deliver),
        ("finish", _Finish),
        ("trace", _Trace),
    ]


def _library():
    lib = ct.CDLL(str(Path(__file__).with_name("_pipeline.so")))
    lib.speech_create.argtypes = []
    lib.speech_create.restype = ct.c_void_p
    for f in (lib.speech_notify, lib.speech_destroy):
        f.argtypes = [ct.c_void_p]
        f.restype = None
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


class Request:
    """Cancellation of a running request completes after its last device work drains."""

    def __init__(self, service, inputs, budget, on_audio, on_text):
        self._service = service
        self._inputs = inputs
        self._budget = budget
        self._audio = on_audio
        self._text = on_text
        self._future = Future()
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
        self.lock = Lock()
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
        with self.lock:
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

    def submit(self, inputs, budget, on_audio, on_text):
        if not callable(on_audio) or (on_text is not None and not callable(on_text)):
            raise TypeError("speech callbacks must be callable")
        if not isinstance(budget, int) or not 2 <= budget <= self.limit:
            raise ValueError(f"speech_budget must be an integer from 2 to {self.limit}")
        with self.lock:
            if self.closing or not self.handle:
                raise RuntimeError(
                    "enter an open speech service before submitting"
                ) from self.failure
            if (
                len(self.waiting) + sum(r is not None for r in self.active)
                >= self.slots + self.pending
            ):
                raise BufferError("speech queue is full")
            request = Request(self, inputs, budget, on_audio, on_text)
            self.waiting.append(request)
            self.lib.speech_notify(self.handle)
            return request

    def cancel(self, request):
        with self.lock:
            if request.done() or request._stop:
                return False
            request._stop = True
            if request in self.waiting:
                self.waiting.remove(request)
                request._future.cancel()
            else:
                self.lib.speech_notify(self.handle)
            return True

    def close(self, cancel):
        if self.in_callback():
            raise RuntimeError("cannot close a speech service inside its callback")
        with self.lock:
            self.closing = True
            if cancel:
                while self.waiting:
                    self.waiting.popleft()._future.cancel()
                for request in self.active:
                    if request is not None:
                        request._stop = True
            if self.handle:
                self.lib.speech_notify(self.handle)
        if self.thread.ident is not None:
            self.thread.join()
        if self.failure:
            raise RuntimeError("speech service failed") from self.failure

    def _admit(self, slot):
        prepare_many = getattr(self.backend, "prepare_many", None)
        while True:
            with self.lock:
                # A previous admission can prepare the ready prompts for
                # several consecutive visits from the native scheduler.
                if self.active[slot] is not None:
                    return self.active[slot]._budget
                if not self.waiting:
                    return -1 if self.closing else 0
                request = self.active[slot] = self.waiting.popleft()
                group = [(slot, request)]
                if prepare_many is not None:
                    for i in range(slot + 1, self.slots):
                        if not self.waiting:
                            break
                        if self.active[i] is None:
                            self.active[i] = self.waiting.popleft()
                            group.append((i, self.active[i]))
            if len(group) > 1:
                try:
                    prepare_many([(i, r._inputs) for i, r in group])
                except Exception:  # noqa: BLE001 - isolate malformed prompts below
                    # Retry only the first prompt by itself. Keep arrival
                    # order and the original admission bound on the rest.
                    with self.lock:
                        for i, r in reversed(group[1:]):
                            self.active[i] = None
                            if r._stop:
                                r._future.cancel()
                            else:
                                self.waiting.appendleft(r)
                else:
                    for _, r in group:
                        r._inputs = None
                    return request._budget
            try:
                self.backend.prepare(*request._inputs, slot=slot)
                request._inputs = None
                return request._budget
            except BaseException as exc:  # noqa: BLE001 - return to the submitting client
                self._resolve(slot, error=exc)

    def _cancelled(self, slot):
        return int(self.active[slot]._stop)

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
        with self.lock:
            request = self.active[slot]
            self.active[slot] = None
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
            with self.lock:
                self.failure = exc
                self.closing = True
                self.trace = None
                self.lib.speech_notify(self.handle)

    def _drive(self):
        try:
            client = _Client(
                _Admit(self._admit),
                _Admit(self._cancelled),
                _Deliver(self._deliver),
                _Finish(self._finish),
                _Trace(self._trace) if self.trace else _Trace(),
            )
            message = ct.create_string_buffer(1024)
            backend = self.backend
            with backend.activate():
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
            with self.lock:
                self.failure = exc
                self.closing = True
                for request in (*self.active, *self.waiting):
                    if request is not None:
                        request._future.set_exception(exc)
                self.waiting.clear()
                self.active.clear()
        finally:
            with self.lock:
                self.lib.speech_destroy(self.handle)
                self.handle = None
                # Completed request handles can outlive an entire service.
                # They must not pin graph pools or model weights.
                self.backend = None
                self.trace = None


class Batcher:
    """Use as a context manager. Normal exit drains requests. An exception cancels them."""

    def __init__(self, max_batch, max_pending, trace, capture, limit, stages, times):
        if not isinstance(max_batch, int) or not 1 <= max_batch <= 64:
            raise ValueError("max_batch must be an integer from 1 to 64")
        if not isinstance(max_pending, int) or max_pending < 0:
            raise ValueError("max_pending must be a nonnegative integer")
        if trace is not None and not callable(trace):
            raise TypeError("trace must be callable")
        backend, options = capture(max_batch)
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
