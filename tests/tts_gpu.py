"""Checkpoint smoke tests. The output is streamed, cancelled and reused."""

import sys

import numpy as np
from qwen3_tts import Model


def expect(error, fragment, fn):
    try:
        fn()
    except error as exc:
        assert fragment in str(exc), str(exc)
    else:
        raise AssertionError(f"expected {error.__name__}")


def main():
    native = len(sys.argv) > 2 and sys.argv[2] == "cuda"
    model = Model(sys.argv[1], backend="cuda" if native else "torch")
    text = "The capital of France is Paris."
    session = model.capture(capacity=64, limit=128)

    def play(overlap):
        pieces = []
        times = session.run(text, pieces.append, overlap=overlap)
        assert len(pieces) == times["chunks"] > 1
        assert len(pieces[0]) == 1920
        assert all(len(x) == 4 * 1920 for x in pieces[1:-1])
        assert 0 < len(pieces[-1]) <= 4 * 1920
        y = np.concatenate(pieces)
        assert y.dtype == np.float32 and np.isfinite(y).all()
        assert len(y) == 1920 * times["frames"]
        assert 1 < len(y) / 24000 < 9 and np.sqrt(np.mean(y * y)) > 0.002
        assert (
            times["prefill"]
            <= times["first_frame"]
            <= times["first_audio"]
            <= times["done"]
        )
        assert (times["first_audio"] < times["codes_done"]) == overlap
        return y

    first = play(True)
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
    expect(RuntimeError, "frame limit", lambda: codes.run(text, lambda _: None))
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
        assert "torch" not in sys.modules
    print("Qwen3-TTS streaming, EOS, limit, disconnect and session reuse passed")


if __name__ == "__main__":
    main()
