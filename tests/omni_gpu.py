"""Checkpoint test for the installed Qwen2.5-Omni graph pipeline on one GPU."""

import sys
from concurrent.futures import CancelledError
from threading import Event

import numpy as np
import torch
from PIL import Image
from qwen25_omni import Model
from qwen25_omni.projection import expand_rows, expansion_kernel, prepare_projections
from qwen25_omni.vocoder import prepare_vocoder
from qwen25_omni.waveform import Waveform
from scipy.signal import resample_poly


@torch.inference_mode()
def check_conditioning(session):
    """Check the split input projection and RK4 table against the checkpoint."""
    dit = session.model.token2wav.code2wav_dit_model
    speaker = session.model.speaker_map["Chelsie"]
    for width, window in session.windows.items():
        x = window.noise[:width].reshape_as(window.state)
        codes = window.indices[None]
        window.velocity.begin(codes)
        for i, j in ((0, 1), (window.steps - 1, 3)):
            a, b = window.time[i : i + 1], window.time[i + 1 : i + 2]
            expected = dit(
                hidden_states=x,
                condition_vector=speaker["ref_mel"].to(x),
                speaker_embedding=speaker["cond"].to(x).unsqueeze(1).expand(1, x.size(1), -1),
                quantized_code=codes,
                time_step=a + (b - a) * (j / 3),
                apply_cfg=True,
            )
            cond, plain = expected.chunk(2)
            reference = cond + 0.5 * (cond - plain)
            actual = window.velocity(window.index.new_tensor([i * 4 + j]), x)
            relative = (actual - reference).norm() / reference.norm()
            assert relative.item() < 0.01, relative.item()
    torch.cuda.synchronize(session.device)


@torch.inference_mode()
def check_projections(model):
    """Compare the DiT projection before and after packing its weights."""
    kernel = expansion_kernel()
    generator = torch.Generator(device=model.device).manual_seed(17)
    for width in (1024, 2048):
        # Deliberately misalign the first element of a contiguous view.
        x = torch.randn(15 * width + 1, generator=generator, device=model.device)
        x = x[1:].view(3, 5, width)
        parts = expand_rows(x, kernel).view(3, 5, 3, width).float()
        low, middle, high = parts.unbind(2)
        torch.testing.assert_close(low + middle + high, x, atol=0, rtol=0)

    dit = model.module.token2wav.code2wav_dit_model
    first = dit.transformer_blocks[0]
    expected = first.ff.ff[3](x)

    # Two utterances, each with conditional and unconditional rows. Each
    # final region has two valid frames next to a different batch row.
    codes = torch.randint(1024, (2, 25), device=model.device, generator=generator)
    speaker = model.module.speaker_map["Chelsie"]

    def velocity():
        window = Waveform(model.module.token2wav, codes, speaker, 25, 42, lanes=2)
        window.host_range[:, 1] = 25
        window.begin()
        return torch.stack(
            [window.velocity(window.index.new_tensor([i]), window.state) for i in (1, 35)]
        )

    baseline = velocity()
    # A loader that preserves extra weight bits must keep using FP32.
    element = first.attn.to_q.weight[0, 0]
    saved = element.clone()
    try:
        element.fill_(1.0001)
        prepare_projections(dit)
    except ValueError as exc:
        assert "exactly representable" in str(exc)
    else:
        raise AssertionError("accepted a weight with extra precision")
    finally:
        element.copy_(saved)
    prepare_projections(dit)
    actual = first.ff.ff[3](x)
    assert actual.dtype == torch.float32
    assert (actual - expected).norm() / expected.norm() < 1e-4
    relative = (velocity() - baseline).norm() / baseline.norm()
    assert relative.item() < 1e-4, relative.item()


@torch.inference_mode()
def check_vocoder(model):
    """Compare the FP32 path to the checkpoint on a partial final CUDA tile."""
    net = model.module.token2wav.code2wav_bigvgan_model
    rng = torch.Generator(device=model.device).manual_seed(42)
    original = net.resblocks[0].activations[0], net.activation_post
    inputs = [
        torch.randn(2, layer.act.alpha.numel(), 514, device=model.device, generator=rng)[
            ..., ::2
        ]
        for layer in original
    ]
    expected = [layer(x) for layer, x in zip(original, inputs)]
    prepare_vocoder(net)
    fused = net.resblocks[0].activations[0], net.activation_post
    for layer, x, ref in zip(fused, inputs, expected):
        actual = layer(x)
        assert actual.shape == ref.shape and actual.dtype == ref.dtype
        relative = (actual - ref).norm() / ref.norm()
        assert relative.item() < 1e-4, relative.item()


def check_budget(session):
    """Stop just after the renderer has acquired its first window."""
    for limit in (1, 1025, 2.5):
        try:
            session.run(None, None, speech_budget=limit)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted invalid speech budget")
    wave = session.windows[48]
    with torch.inference_mode():
        wave.pcm.fill_(float("nan"))
        wave.index.zero_()
    torch.cuda.synchronize(session.device)
    chunks = []
    try:
        session.run(lambda _: None, chunks.append, speech_budget=50)
    except RuntimeError as error:
        if "speech limit" not in str(error):
            raise
    else:
        raise AssertionError("lost speech budget error")
    assert not chunks
    if wave.start is None and not wave.conditional:
        assert wave.index.item() == wave.steps
    else:
        assert 1 <= wave.index.item() < wave.steps
        assert wave.pcm.isnan().all()


def continuous(model, red, blue, heard, diffusion, *, decode_attention="sdpa"):
    """Stagger arrivals, stop part of a shared window and refill during speech."""
    started, release = Event(), Event()
    trace, cancelled, limited = [], [], []
    ids, chunks = [[] for _ in range(3)], [[] for _ in range(3)]

    def observe(stage, key, rows, lanes):
        trace.append((stage, key, rows, lanes))
        if stage == "thinker" and key == 1 and rows[0][1] == 3 and not started.is_set():
            started.set()
            assert release.wait(15)
        # Stop a single row after launch. The others still need their PCM.
        if (
            stage == "waveform"
            and len(rows) > 1
            and 1 in {r[0] for r in rows}
            and not stop.done()
        ):
            stop.cancel()

    def disconnect(_):
        raise ConnectionError("client disconnected")

    def failed(job, error, message):
        try:
            job.result(60)
        except error as exc:
            assert message in str(exc)
        else:
            raise AssertionError(f"expected {error.__name__}")

    # Cover both window widths for the step path. A single width keeps
    # the unrolled whole-window graph small enough for the checkpoint test.
    streams = {"step": 3, "window": 1, "conditional": 2}[diffusion]
    if diffusion == "step":
        for options, error in (
            ({"decode_attention": "unknown"}, "decode_attention"),
            ({"waveform_batch_budget": 95}, "waveform_batch_budget"),
            ({"waveform_max_batch": 0}, "waveform_max_batch"),
            ({"waveform_max_batch": True}, "waveform_max_batch"),
            ({"waveform_max_batch": 1.5}, "waveform_max_batch"),
            ({"waveform_batch_budget": 192.5}, "waveform_batch_budget"),
            ({"wider_windows": [192], "waveform_batch_budget": 128}, "waveform_batch_budget"),
            ({"wider_windows": [96]}, "wider_windows"),
            ({"wider_windows": [192, 144]}, "wider_windows"),
        ):
            try:
                with model.batcher(4, **options):
                    raise AssertionError("invalid batch options accepted")
            except ValueError as exc:
                assert error in str(exc)
    with model.batcher(
        4,
        replay_streams=streams,
        decode_attention=decode_attention,
        capacity=384,
        window=96 if diffusion == "step" else 48,
        waveform_max_batch=3 if diffusion == "step" else None,
        waveform_batch_budget=192 if diffusion == "step" else None,
        wider_windows=(144, 192) if diffusion == "step" else (),
        diffusion=diffusion,
        trace=observe,
    ) as service:
        assert len({g.stream for g in service._service.backend.graphs}) == streams
        if diffusion == "step":
            waves = {(g.key, g.lanes) for g in service._service.backend.graphs if g.stage == 2}
            assert waves == {(48, 1), (48, 2), (48, 3), (96, 1), (96, 2), (144, 1), (192, 1)}
        altered = red.copy()
        del altered["pixel_values"]
        try:
            service.submit(altered, print, print)
        except ValueError:
            pass
        else:
            raise AssertionError("admitted a prompt missing its image")
        a = service.submit(red, ids[0].append, chunks[0].append)
        assert started.wait(30)
        try:
            # Ensure one mixed-media admission before releasing the
            # trace hook, even if the encoder is cold or the CPU is busy.
            ready = service._service.changed
            with ready:
                stop = service.submit(blue, lambda _: None, cancelled.append)
                b = service.submit(heard, ids[1].append, chunks[1].append)
                short = service.submit(red, lambda _: None, limited.append, speech_budget=50)
                broken = service.submit(blue, disconnect, print)
                c = service.submit(blue, ids[2].append, chunks[2].append)
                assert ready.wait_for(lambda: short._published, timeout=12)
        finally:
            release.set()
        failed(stop, CancelledError, "")
        failed(short, RuntimeError, "speech limit")
        failed(broken, ConnectionError, "client disconnected")
        assert not cancelled and not limited
        for i, (job, color) in enumerate(((a, "red"), (b, "red"), (c, "blue"))):
            times = job.result(60)
            assert color in model.decode(ids[i]).lower()
            pcm = np.concatenate(chunks[i])
            assert len(ids[i]) == times["text_tokens"]
            assert len(chunks[i]) == times["chunks"] > 0
            # A one-word answer can fit entirely in the first 48 codes.
            # A nonterminal first window holds back 12 codes for lookahead
            # and two more for the 40 ms crossfade.
            if times["speech_codes"] <= 48:
                assert len(chunks[i]) == 1
            else:
                assert len(chunks[i]) > 1 and len(chunks[i][0]) == (48 - 12 - 2) * 480
            assert len(pcm) == times["speech_codes"] * 480
            assert np.isfinite(pcm).all() and 0.001 < np.abs(pcm).max() <= 1
        assert any(len(parts) > 1 for parts in chunks)
        # Either a stopped row or a short successful answer can free the
        # slot first. Verify actual prompt replays in the reused slot.
        assert a.result()["slot"] == 0
        reused = c.result()["slot"]
        assert (
            sum(
                slot == reused
                for stage, key, rows, _ in trace
                if stage == "thinker" and key == 0
                for slot, _, _ in rows
            )
            >= 2
        )
        for name in ("thinker", "talker"):
            assert any(
                stage == name and key == 1 and len({r[1] for r in rows}) > 1
                for stage, key, rows, _ in trace
            ), (name, [rows for stage, _, rows, _ in trace if stage == name][:12])
        assert any(len(rows) == 3 and lanes == 4 for _, _, rows, lanes in trace)

        # A short answer may finish before the two stopped rows share
        # their first window. Admit a fresh pair together so this check
        # always exercises shared delivery to two successful listeners.
        pair = [[], []]
        with ready:
            listeners = [service.submit(red, lambda _: None, parts.append) for parts in pair]
        for listener, parts in zip(listeners, pair, strict=True):
            times = listener.result(60)
            assert times["batches"]["waveform"]["shared"] > 0
            assert sum(map(len, parts)) == times["speech_codes"] * 480

        # Now all rows of the window have stopped. Only an unrolled
        # graph has to execute through its last diffusion step.
        solo = service.submit(red, lambda _: None, limited.append, speech_budget=50)
        failed(solo, RuntimeError, "speech limit")
        assert not limited
        waves = service._service.backend.captures
        wave = next(w for w in waves if w.handle.stage == 2 and w.handle.lanes == 1)
        if diffusion == "window":
            assert wave.index.item() == wave.steps
        else:
            assert 1 <= wave.index.item() < wave.steps
        if diffusion == "step":
            blocked_input(service, red, blue)
            mixed_schedules(service, red, blue)
            # After EOS the serial policy has the entire answer available.
            # A wide replay must use real codes and preserve the sample count.
            start = len(trace)
            question = model.prompt("What is the capital of France?")
            words, audio = [], []
            reply = service.submit(question, words.append, audio.append, schedule="serial")
            result = reply.result(60)
            assert "paris" in model.decode(words).lower()
            assert sum(map(len, audio)) == result["speech_codes"] * 480
            widths = []
            for stage, key, rows, _ in trace[start:]:
                if stage == "waveform":
                    widths.append(key)
                    if key > 96:
                        assert all(end - begin == key for _, begin, end in rows)
            assert widths[0] == 48 and max(widths) > 96
            assert all(
                lanes <= 3 and key * lanes <= 192
                for stage, key, _, lanes in trace
                if stage == "waveform"
            )
    print("Continuous batching passed", diffusion)


def mixed_schedules(service, red, blue):
    try:
        service.submit(red, print, print, schedule="unknown")
    except ValueError as exc:
        assert "text-first" in str(exc)
    else:
        raise AssertionError("admitted an unknown schedule")

    pieces = [[], [], []]
    jobs = [
        service.submit(prompt, lambda _: None, output.append, schedule=schedule)
        for prompt, output, schedule in zip(
            (red, blue, red), pieces, ("overlap", "text-first", "serial"), strict=True
        )
    ]
    live, text, buffered = results = [job.result(60) for job in jobs]
    assert live["talk_start"] < live["text_done"]
    assert text["text_done"] <= text["talk_start"]
    assert text["render_start"] < text["codes_done"]
    assert buffered["text_done"] <= buffered["talk_start"]
    assert buffered["codes_done"] <= buffered["render_start"]
    for chunks, result in zip(pieces, results, strict=True):
        assert sum(map(len, chunks)) == result["speech_codes"] * 480
        assert result["batches"]["talker"]["shared"] > 0


def blocked_input(service, red, blue):
    """Live replay and completion must not depend on the next prompt's preparation."""
    backend = service._service.backend
    prepare = backend.prepare_many
    started, blocked, release = Event(), Event(), Event()
    lost = []

    def hold(group):
        if group[0][0] == 1:
            blocked.set()
            assert release.wait(30)
        prepare(group)

    backend.prepare_many = hold
    try:
        first = service.submit(red, lambda _: started.set(), lambda _: None)
        assert started.wait(15)
        second = service.submit(blue, lost.append, lost.append)
        assert blocked.wait(15)
        assert second.cancel() and not second.done()
        assert first.result(15)["chunks"] > 0
    finally:
        release.set()
        backend.prepare_many = prepare
    try:
        second.result(15)
    except CancelledError:
        assert not lost
    else:
        raise AssertionError("a cancellation during media preparation was lost")


def main():
    if "conditional" in sys.argv[2:]:
        expansion_kernel()
    model = Model(sys.argv[1])

    def picture(color):
        return model.prompt(
            "What color is this image? Reply in one short sentence.",
            image=Image.new("RGB", (224, 224), color),
        )

    red = picture("red")
    session = model.capture(red, capacity=384)
    check_conditioning(session)
    blue = picture("blue")

    class Disconnected(Exception):
        pass

    def abort(_):
        raise Disconnected()

    for on_token, on_audio in ((abort, lambda _: None), (lambda _: None, abort)):
        try:
            session.run(on_token, on_audio)
        except Disconnected:
            pass
        else:
            raise AssertionError("lost callback error")

    def check(session, inputs, expected, schedule, streams=3):
        session.prepare(inputs)
        ids, audio = [], []
        times = session.run(ids.append, audio.append, schedule=schedule, replay_streams=streams)
        reply = model.decode(ids)
        print(reply, flush=True)
        if expected not in reply.lower():
            raise AssertionError(f"missing {expected} in reply")
        pcm = np.concatenate(audio)
        assert len(ids) == times["text_tokens"] and len(audio) == times["chunks"]
        assert len(pcm) == times["speech_codes"] * 480
        assert np.isfinite(pcm).all() and 0.001 < np.abs(pcm).max() <= 1
        assert times["first_text"] <= times["talk_start"] <= times["first_code"]
        assert (
            times["first_code"]
            <= times["render_start"]
            <= times["first_audio"]
            <= times["done"]
        )
        if schedule == "overlap" and len(ids) > 1:
            assert times["talk_start"] <= times["text_done"]
        else:
            assert times["text_done"] <= times["talk_start"]
        if schedule == "serial":
            assert times["codes_done"] <= times["render_start"]
        elif len(audio) > 1:
            assert times["render_start"] <= times["codes_done"]
        return pcm

    check_budget(session)
    reply = check(session, red, "red", "overlap")
    for streams in (1, 2):
        other = check(session, red, "red", "overlap", streams)
        assert np.corrcoef(reply, other)[0, 1] > 0.99
    assert (
        len(
            {session._graphs[0].stream, session._graphs[1].stream, session._graphs[2][0].stream}
        )
        == 3
    )
    # Feed generated speech back to the audio encoder. There is no color
    # hint or image on this turn. Change prompt length without recapture.
    heard = model.prompt(
        "What color did the speaker mention? Reply with the color.",
        audio=resample_poly(reply, 2, 3),
    )
    check(session, heard, "red", "overlap")
    check(session, blue, "blue", "overlap")
    check(session, red, "red", "text-first")
    check(session, red, "red", "serial")
    for diffusion in sys.argv[2:] or ["window"]:
        other = model.capture(red, capacity=384, diffusion=diffusion)
        check_budget(other)
        recovered = check(other, red, "red", "overlap")
        assert np.corrcoef(reply, recovered)[0, 1] > 0.99
        del other
    # A short decode budget is independent of the renderer's window size.
    short = model.capture(red, code_limit=2, first_window=48, window=48)
    try:
        short.run(lambda _: None, lambda _: None)
    except RuntimeError as error:
        if "speech limit" not in str(error):
            raise
    else:
        raise AssertionError("missing speech limit error")
    del short, session
    for diffusion in ("step", *(sys.argv[2:] or ["window"])):
        continuous(model, red, blue, heard, diffusion)
    if "conditional" in sys.argv[2:]:
        check_projections(model)
        check_vocoder(model)
        session = model.capture(red, capacity=384, diffusion="conditional")
        check_conditioning(session)
        check_budget(session)
        recovered = check(session, red, "red", "overlap")
        assert np.corrcoef(reply, recovered)[0, 1] > 0.99
        del session
        continuous(model, red, blue, heard, "step", decode_attention="cuda")
    print("Omni stream, audio round trip, callback errors and session reuse passed")


if __name__ == "__main__":
    main()
