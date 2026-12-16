# One tick of the speech scheduler

A listener has 12 ms of audio left. A second is waiting to hear
the first word. A third has a full chunk ready and plenty of audio
buffered. Which requests should share the next GPU launch?

The [batching test](../tests/speech.cpp#L238-L269) checks the choices
for A, B and C with simulated GPU drivers. D shows the return path exercised by
the [delivery test](../tests/speech.cpp#L356-L417). The playback times
are illustrative. Each request owns a slot, two coroutines and one connected
operation.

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
  <img src="handoff.svg" alt="A CUDA host function wakes the owner. D resumes playback, sends audio on a CPU worker and returns to the owner through continues_on. The owner frees the slot after both branches finish.">
</picture>

Two different callbacks run during this delivery.

**The CUDA host function wakes the owner.** The [speech driver](../src/cuda/completion.hpp#L34-L68)
uses [`cuLaunchHostFunc`](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-driver-api/group__CUDA__EXEC.html)
to enqueue a notification after the GPU work. It marks the replay
complete and signals a condition variable. The [owner](../src/speech/device.hpp#L12-L36)
can sleep between ticks. On waking, it retires the completed batch
and resumes the slots that were waiting for it.

**The listener's callback sends the audio.** When `play()` reaches
`co_await sink(pcm)`, the [delivery code](../src/speech/delivery.hpp)
leases a CPU worker. The sender brings the result back to the owner.

```cpp
auto deliver = ex::schedule(cpu)
             | ex::then(call)
             | ex::continues_on(owner);
```

Here `owner` is a **stdexec scheduler**. Its `schedule()` returns a
sender. The [connected operation](../src/speech/delivery.hpp#L61-L82)
is itself the inbox entry. These two methods run on different threads.

```cpp
// Worker returning the callback result
void start() noexcept {
    owner->post(this);
}

// Owner draining the inbox
void resume() noexcept override {
    ex::set_value(std::move(receiver));
}
```

The [inbox](../src/speech/delivery.hpp#L28-L49) takes the list under
a lock, then drops the lock before resuming any receiver. It saves the
slot and next pointer first because completion can end the operation's
lifetime. The worker lease is returned on success, error or stop.
On success the [TTS request](../src/models/qwen3_tts/batch.cpp)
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

After the [CPU build](guide.md#try-the-scheduler-on-cpu), run the
batching, delivery and end-of-speech checks without a GPU.

```sh
ctest --test-dir build/cpu -R '^(speech|tts)$' --output-on-failure
```
