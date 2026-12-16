# One tick of the speech scheduler

A listener has 12 ms of audio left. A second is waiting to hear
the first word. A third has a full chunk ready and plenty of audio
buffered. Which requests should share the next GPU launch?

These are illustrative inputs to a [host test](../tests/speech.cpp).
Both choices use the same CUDA graphs. Each request owns a slot,
two coroutines and one connected operation.

<picture>
  <source media="(max-width: 640px)" srcset="tick-small.svg">
  <img src="tick.svg" alt="Four speech slots in one tick. FIFO sends C's 16 frames. A 20 ms reserve lets A and B share a one-frame codec batch. Both policies advance A and B on the Talker and deliver D's audio on a CPU worker.">
</picture>

## What becomes ready?

In [Qwen3-TTS](tts.md#continuous-batching), `speak()` generates speech
codes and `play()` renders them as audio. Both return `stdexec::task<void>`.
Each task **is a sender**. The [streaming request](../src/models/qwen3_tts/pipeline.hpp)
is one larger sender.

```cpp
auto stream() {
    return ex::when_all(until_finished(ready_, speak()), play());
}
```

`until_finished` signals end of input even when generation fails.
A coroutine waiting for 16 more frames must wake up if only three
remain. While it waits, the Talker can advance with other requests.

A tick starts with arrivals, cancellations and completions.
[One thread](../src/speech/serve.hpp) owns the active slots. It resumes
only the requests that have something to do. A resumed coroutine can
submit another row and suspend again at `co_await`. The [slot table](../src/speech/plan.hpp)
now says which operations are ready at each stage.

## Which rows run together?

In the figure the first delivery uses one frame. Later chunks normally
use 16. One frame holds 1,920 samples, or 80 ms at 24 kHz. A has used
68 ms and has nine new frames available.

* **FIFO.** A waits for seven more frames. C made the oldest codec
  offer, so it selects a 16-frame graph. B needs a one-frame graph
  and stays ready for the next launch.
* **With a 20 ms reserve.** A's playback coroutine can offer a
  one-frame refill. The [ranking rule](../src/models/qwen3_tts/playback.hpp)
  prioritizes that refill. B can now share its graph. C stays ready.

In both cases the Talker generates frame 11 for A and frame 2 for B.
The codec only reads completed frames. The [backend](../src/speech/device.hpp)
can put these batches on different CUDA streams or enqueue both on
one. `when_all` describes the dependencies. The backend binds the
streams.

[Enable the reserve](tts.md#schedule-around-playback) with
`model.batcher(first=1, chunk=16, playback_reserve_ms=20)`. Omit
`playback_reserve_ms` for FIFO. The usual refill size is four frames.
The longer chunk makes the scheduling choice easier to see.

## How does a callback get back to the tick?

D has already generated every code. Its final codec graph finishes
while other requests are active. Follow that last chunk.

<picture>
  <source media="(max-width: 640px)" srcset="handoff-small.svg">
  <img src="handoff.svg" alt="D awaits a CUDA event, resumes playback, sends audio on a CPU worker and returns to the owner through continues_on. The owner frees the slot after both branches finish.">
</picture>

The [delivery code](../src/speech/delivery.hpp) leases a worker for the
callback. Its central expression is short.

```cpp
auto deliver = ex::schedule(cpu)
             | ex::then(call)
             | ex::continues_on(owner);
```

Here `owner` is a **stdexec scheduler**. Its schedule sender posts the
connected operation into an inbox and wakes the thread. Draining that
inbox resumes the continuation for D. The worker lease is returned
on success, error or stop. On success the [TTS request](../src/models/qwen3_tts/batch.cpp)
uses the callback's return time to update its playback clock.

The **batch planner** has a different job. It ranks ready rows and
selects compatible graph shapes. Switching policies changes that
decision and the refill condition inside `play()`. The [slot owner](../src/speech/active.hpp)
still keeps D alive until the joined request completes, including
the callback. A stopped request also drains outstanding work before
another listener takes its slot.

[Qwen2.5-Omni](omni.md#continuous-batching) uses the same progress
loop with three stages. The [text engine](design.md) owns a separate
loop for token budgets, KV storage and in-flight decode frames.
