"""Checkpoint test for the installed Qwen2.5-Omni graph pipeline on one GPU."""

import sys

import numpy as np
import torch
from PIL import Image
from qwen25_omni import Model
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
                speaker_embedding=speaker["cond"]
                .to(x)
                .unsqueeze(1)
                .expand(1, x.size(1), -1),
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


def main():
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

    def check(inputs, expected, schedule):
        session.prepare(inputs)
        ids, audio = [], []
        times = session.run(ids.append, audio.append, schedule=schedule)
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

    reply = check(red, "red", "overlap")
    # Feed generated speech back to the audio encoder. There is no color
    # hint or image on this turn. Change prompt length without recapture.
    heard = model.prompt(
        "What color did the speaker mention? Reply with the color.",
        audio=resample_poly(reply, 2, 3),
    )
    check(heard, "red", "overlap")
    check(blue, "blue", "overlap")
    check(red, "red", "text-first")
    check(red, "red", "serial")
    # A short decode budget is independent of the renderer's window size.
    short = model.capture(red, code_limit=2, first_window=48, window=48)
    try:
        short.run(lambda _: None, lambda _: None)
    except RuntimeError as error:
        if "speech limit" not in str(error):
            raise
    else:
        raise AssertionError("missing speech limit error")
    print("Omni stream, audio round trip, callback errors and session reuse passed")


if __name__ == "__main__":
    main()
