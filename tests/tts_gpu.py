"""Checkpoint smoke tests. The output is streamed, cancelled and reused."""

import sys
from concurrent.futures import CancelledError
from threading import Event

import numpy as np
from qwen3_tts import Model


def expect(error, fragment, fn):
    try:
        fn()
    except error as exc:
        assert fragment in str(exc), str(exc)
    else:
        raise AssertionError(f"expected {error.__name__}")


def continuous(model, streams, mix_prompts=False, reserve=None):
    # Park the first codec launch on the trace hook to group the next
    # arrivals deterministically. Actual audio callbacks run off the tick.
    audible, resume = Event(), Event()
    trace, first, last = [], [], []

    def disconnect(_):
        raise ConnectionError("disconnected")

    def observe(stage, key, rows, lanes):
        trace.append((stage, key, rows, lanes))
        if stage == "codec" and not audible.is_set():
            audible.set()
            assert resume.wait(10)

    text = "The capital of France is Paris."
    long_text = "On Saturday morning we took the train to the coast. The sky was clear."
    with model.batcher(
        3,
        trace=observe,
        max_pending=2,
        replay_streams=streams,
        mix_prompts=mix_prompts,
        playback_reserve_ms=reserve,
    ) as service:
        assert len({g.stream for g in service._service.backend.graphs}) == streams
        a = service.submit(long_text, first.append)
        assert audible.wait(30)
        try:
            ready = service._service.changed
            with ready:
                b = service.submit(text, lambda _: b.cancel(), voice="Vivian")
                c = service.submit(text, disconnect)
                d = service.submit(text, last.append, voice="Serena", seed=7)
                queued = service.submit(text, print)
                expect(BufferError, "queue is full", lambda: service.submit(text, print))
                assert queued.cancel() and queued.done()
                expect(CancelledError, "", queued.result)
                partial = []
                short = service.submit(text, partial.append, speech_budget=3)
                assert ready.wait_for(lambda: c._published, timeout=8)
        finally:
            resume.set()
        expect(CancelledError, "", lambda: b.result(30))
        expect(ConnectionError, "disconnected", lambda: c.result(30))
        limited = short.result(30)
        assert limited["truncated"] is True and limited["frames"] == 3
        assert sum(map(len, partial)) == 3 * 1920
        x, y = a.result(30), d.result(30)
        assert x["slot"] == 0 and y["slot"] in (1, 2)
        assert x["batches"]["talker"]["peak"] == 3
        assert y["batches"]["talker"]["shared"] > 0
        assert any(
            stage == "talker" and key == 1 and len({row[1] for row in rows}) > 1
            for stage, key, rows, _ in trace
        )
        mixed = [rows for stage, key, rows, _ in trace if stage == "talker" and key == 2]
        assert bool(mixed) == mix_prompts
        for rows in mixed:
            assert any(i == 0 for _, i, _ in rows) and any(i > 0 for _, i, _ in rows)
            assert len({end for _, _, end in rows}) == len(rows)
        assert any(stage == "codec" and len(rows) >= 2 for stage, _, rows, _ in trace)
        for chunks, info in [(first, x), (last, y)]:
            pcm = np.concatenate(chunks)
            assert len(pcm) == info["frames"] * 1920
            assert len(chunks) == info["chunks"] > 1 and np.isfinite(pcm).all()
            assert np.sqrt(np.mean(pcm * pcm)) > 0.002
        assert not a.cancel()
        # A slow listener cannot block the next request's GPU work or
        # delivery. Its slot must remain leased until the callback exits.
        blocked, unblock = Event(), Event()

        def slow(_):
            blocked.set()
            expect(RuntimeError, "inside", service.close)
            assert unblock.wait(15)

        slow_request = service.submit(text, slow)
        assert blocked.wait(10)
        try:
            fast = service.submit(text, lambda _: None)
            assert fast.result(10)["frames"] > 1
            assert slow_request.cancel() and not slow_request.done()
        finally:
            unblock.set()
        expect(CancelledError, "", lambda: slow_request.result(10))
        expect(TypeError, "overlap", lambda: service.submit(text, print, overlap="false"))
        # One listener streams, another asks to buffer the codes until EOS.
        # The Talker can still batch their decode rows.
        buffered, live = [], []
        archive = service.submit(long_text, buffered.append, overlap=False)
        stream = service.submit(text, live.append)
        delayed, early = archive.result(30), stream.result(30)
        assert delayed["first_audio"] >= delayed["codes_done"]
        assert early["first_audio"] < early["codes_done"]
        for pieces, result in ((buffered, delayed), (live, early)):
            assert result["batches"]["talker"]["shared"] > 0
            assert sum(map(len, pieces)) == result["frames"] * 1920
        tail = service.submit(text, lambda _: None)
    assert tail.result()["frames"] > 1
    expect(RuntimeError, "open speech service", lambda: service.submit(text, print))


def main():
    native = len(sys.argv) > 2 and sys.argv[2] == "cuda"
    model = Model(sys.argv[1], backend="cuda" if native else "torch")
    text = "The capital of France is Paris."
    session = model.capture(capacity=64, limit=128)

    def play(overlap, streams=2):
        pieces = []
        times = session.run(text, pieces.append, overlap=overlap, replay_streams=streams)
        assert times["truncated"] is False
        assert len(pieces) == times["chunks"] > 1
        assert len(pieces[0]) == 1920
        assert all(len(x) == 4 * 1920 for x in pieces[1:-1])
        assert 0 < len(pieces[-1]) <= 4 * 1920
        y = np.concatenate(pieces)
        assert y.dtype == np.float32 and np.isfinite(y).all()
        assert len(y) == 1920 * times["frames"]
        assert 1 < len(y) / 24000 < 9 and np.sqrt(np.mean(y * y)) > 0.002
        assert times["prefill"] <= times["first_frame"] <= times["first_audio"] <= times["done"]
        assert (times["first_audio"] < times["codes_done"]) == overlap
        return y

    first = play(True)
    shared = play(True, streams=1)
    assert len(shared) == len(first) and np.corrcoef(shared, first)[0, 1] > 0.99
    for invalid in (0, 3, 1.5, True):
        expect(ValueError, "replay_streams", lambda n=invalid: play(True, streams=n))
        expect(
            ValueError, "replay_streams", lambda n=invalid: model.batcher(2, replay_streams=n)
        )
    expect(ValueError, "capacity", lambda: session.run("hello " * 120, print))
    expect(ValueError, "voice", lambda: session.run(text, print, voice="missing"))
    expect(ValueError, "language", lambda: session.run(text, print, language="missing"))
    expect(ValueError, "empty", lambda: session.run(" ", print))

    def stop(chunk):
        assert len(chunk) == 1920
        expect(RuntimeError, "already in use", lambda: session.run(text, print))
        raise ConnectionError("closed")

    expect(ConnectionError, "closed", lambda: session.run(text, stop))
    replay = play(False)
    assert abs(len(first) - len(replay)) <= 1920
    codes = model.capture(capacity=64, limit=2, first=4)
    for overlap in (True, False):
        partial = []
        limited = codes.run(text, partial.append, overlap=overlap)
        assert limited["truncated"] is True and limited["frames"] == 2
        assert len(partial) == 1 and len(partial[0]) == 2 * 1920
        assert np.isfinite(partial[0]).all()
    other = []
    session.run("Good morning. How are you?", other.append, voice="Vivian", seed=7)
    assert len(other) > 1 and np.isfinite(np.concatenate(other)).all()
    if native:
        # Greedy selection also feeds the fifteen residual embeddings
        # into the next main step, without consuming any random draws.
        greedy = model.capture(capacity=64, limit=128, sample=False)
        pieces = []
        stats = greedy.run(text, pieces.append)
        pcm = np.concatenate(pieces)
        assert len(pcm) == stats["frames"] * 1920 and len(pieces) > 1
        assert np.isfinite(pcm).all() and np.sqrt(np.mean(pcm * pcm)) > 0.002

        # Cross the attention ring boundary. Reusing history must also work
        # with a long first chunk, a short tail and another request.
        sentence = "On Saturday morning we took the train to the coast. The sky was clear, the water was cold, and we walked along the beach until it was time for lunch."
        a = model.capture(first=8, chunk=3)
        b = model.capture(first=1, chunk=16)
        for text in [sentence, "The capital of France is Paris."]:
            chunks, other = [], []
            a.run(text, chunks.append)
            b.run(text, other.append)
            assert len(chunks[0]) == 8 * 1920 and len(other[0]) == 1920
            x, y = np.concatenate(chunks), np.concatenate(other)
            assert len(x) == len(y)
            assert np.corrcoef(x, y)[0, 1] > 0.98
        # A reserve larger than the first 80 ms should trigger an
        # extra short refill. Compare the history after that transition
        # with a fixed-width run and reuse the same slot for new audio.
        with model.batcher(1, chunk=16, playback_reserve_ms=100) as live:
            for prompt in [sentence, text]:
                reference, audio = [], []
                b.run(prompt, reference.append)
                info = live.submit(prompt, audio.append).result(30)
                assert [len(p) for p in audio[:2]] == [1920, 1920]
                assert sum(map(len, audio)) == info["frames"] * 1920
                x, y = np.concatenate(reference), np.concatenate(audio)
                assert len(x) == len(y) and np.corrcoef(x, y)[0, 1] > 0.98
        assert "torch" not in sys.modules
    continuous(model, streams=1)
    continuous(model, streams=2)
    for value in (True, 4.25, "20", -1, 2**31):
        expect(
            ValueError if type(value) is int else TypeError,
            "playback_reserve_ms",
            lambda v=value: model.batcher(3, playback_reserve_ms=v),
        )
    continuous(model, streams=2, reserve=20)
    expect(TypeError, "mix_prompts", lambda: model.batcher(3, mix_prompts=1))
    if not native:
        expect(ValueError, "native CUDA", lambda: model.batcher(3, mix_prompts=True))
    if native:
        continuous(model, streams=1, mix_prompts=True)
        continuous(model, streams=2, mix_prompts=True)
        continuous(model, streams=1, mix_prompts=True, reserve=20)
        assert "torch" not in sys.modules
    print("Qwen3-TTS streaming, batching, cancellation, limits and reuse passed")


if __name__ == "__main__":
    main()
