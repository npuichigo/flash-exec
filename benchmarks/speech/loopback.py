"""Serve the two fixed workloads on a dedicated session or a shared batcher."""

import argparse
import base64
import csv
import io
import json
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path

from metrics import RATE

from workloads import SYSTEM


class ConcurrentServer(ThreadingHTTPServer):
    request_queue_size = 128


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    schedules = ("overlap", "serial")
    disable_nagle_algorithm = True
    timeout = 180

    def do_GET(self):
        if self.path != "/v1/models":
            self.send_error(404)
            return
        data = json.dumps({"data": [{"id": self.server.checkpoint}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path != self.route:
            self.send_error(404)
            return
        self.started = False
        try:
            self.schedule = self.headers.get("X-Flash-Exec-Schedule")
            if self.schedule is not None and self.schedule not in self.schedules:
                raise ValueError("unknown schedule")
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get("Transfer-Encoding") or not 0 < length <= 1048576:
                raise ValueError("expected a bounded request with Content-Length")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict) or not body.get("stream"):
                raise ValueError("a streaming request is required")
            stats = self.generate(body)
            self.finish_stream(stats)
            print(json.dumps(stats), flush=True)
        except BufferError:
            self.close_connection = True
            if not self.started:
                self.send_error(503, "speech admission full")
        except (KeyError, ValueError, TypeError, RuntimeError, OSError) as exc:
            self.close_connection = True
            self.log_error("%s", exc)
            if not self.started:
                self.send_error(400, "invalid benchmark request or generation failed")

    def begin(self, kind):
        self.started = True
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Transfer-Encoding", "chunked")
        if kind == "audio/pcm":
            self.send_header("Trailer", "X-Flash-Exec-Finish-Reason")
        if self.schedule is not None:
            self.send_header("X-Flash-Exec-Schedule", self.schedule)
        self.end_headers()

    def write_chunk(self, data):
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")

    def finish_stream(self, stats):
        self.wfile.write(b"0\r\n\r\n")


class Speech(Handler):
    route = "/v1/audio/speech"

    def finish_stream(self, stats):
        # The reason is known only after the last audio callback.
        reason = b"length" if stats["truncated"] else b"eos"
        self.wfile.write(b"0\r\nX-Flash-Exec-Finish-Reason: " + reason + b"\r\n\r\n")

    def send(self, chunk):
        import numpy as np

        if not self.started:
            self.begin("audio/pcm")
        self.write_chunk((np.clip(chunk, -1, 1) * 32767).astype("<i2").tobytes())

    def generate(self, body):
        mode = self.schedule or "overlap"
        if (
            body["task_type"] != "CustomVoice"
            or body["response_format"] != "pcm"
            or body["max_new_tokens"] != 256
        ):
            raise ValueError("expected the streaming CustomVoice workload")
        options = {
            "voice": body["voice"],
            "language": body["language"],
            "seed": body.get("seed"),
        }
        if self.server.service is not None:
            timing = self.server.service.submit(
                body["input"], self.send, overlap=mode == "overlap", **options
            ).result()
        else:
            timing = self.server.session.run(
                body["input"],
                self.send,
                **options,
                overlap=mode == "overlap",
                replay_streams=self.server.replay_streams,
            )
        return {
            "schedule": mode,
            "replay_streams": self.server.replay_streams,
            "mix_prompts": self.server.mix_prompts,
            "chunk": self.server.chunk,
            "playback_reserve_ms": self.server.playback_reserve_ms,
            **timing,
        }


def media(url, mime):
    prefix = f"data:{mime};base64,"
    if not url.startswith(prefix):
        raise ValueError("expected an inline data URL")
    return io.BytesIO(base64.b64decode(url[len(prefix) :], validate=True))


def prepare(model, body):
    import soundfile as sf
    from PIL import Image

    system, user = body["messages"]
    if system["content"][0]["text"] != SYSTEM or body["modalities"] != ["text", "audio"]:
        raise ValueError("expected the Omni benchmark workload")
    args = {}
    for item in user["content"]:
        kind = item["type"]
        if kind == "text":
            args["text"] = item["text"]
        elif kind == "image_url":
            with Image.open(media(item[kind]["url"], "image/png"), formats=["PNG"]) as image:
                if image.size != (224, 224):
                    raise ValueError("expected a 224 px square")
                args["image"] = image.convert("RGB")
        elif kind == "audio_url":
            with sf.SoundFile(media(item[kind]["url"], "audio/wav")) as wav:
                if wav.samplerate != 16000 or wav.channels != 1 or len(wav) > 16000 * 30:
                    raise ValueError("expected a short 16 kHz mono question")
                args["audio"] = wav.read(dtype="float32")
        else:
            raise ValueError("unexpected message content")
    return model.prompt(**args)


class Omni(Handler):
    route = "/v1/chat/completions"
    schedules = (*Handler.schedules, "text-first")

    def dispatch(self, modality, content):
        if not self.started:
            self.begin("text/event-stream")
        obj = {"modality": modality, "choices": [{"delta": {"content": content}}]}
        self.write_chunk(b"data: " + json.dumps(obj).encode() + b"\n\n")

    def send(self, pcm):
        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, pcm, RATE, format="WAV", subtype="PCM_16")
        self.dispatch("audio", base64.b64encode(buf.getvalue()).decode())

    def generate(self, body):
        model = self.server.model
        mode = self.schedule or "overlap"
        inputs = prepare(model, body)

        def token(value):
            self.dispatch("text", model.decode([value]))

        if self.server.service is None:
            self.server.session.prepare(inputs)
            self.begin("text/event-stream")
            timing = self.server.session.run(
                token, self.send, schedule=mode, replay_streams=self.server.replay_streams
            )
        else:
            timing = self.server.service.submit(
                inputs, token, self.send, schedule=mode
            ).result()
        self.write_chunk(b"data: [DONE]\n\n")
        return {
            "schedule": mode,
            "replay_streams": self.server.replay_streams,
            "decode_attention": self.server.decode_attention,
            "first_window": self.server.first_window,
            "window": self.server.window,
            "diffusion": self.server.diffusion,
            "waveform_max_batch": self.server.waveform_max_batch,
            **timing,
        }


def waveform_trace(file):
    """Record one row per replay on the owning thread, including warmups."""
    output = csv.writer(file, lineterminator="\n")
    output.writerow(("width", "rows", "lanes"))

    def record(stage, width, rows, lanes):
        if stage == "waveform":
            output.writerow((width, len(rows), lanes))

    return record


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="model", required=True)
    t = sub.add_parser("tts")
    t.add_argument(
        "--chunk", type=int, default=4, help="TTS frames per refill after first audio"
    )
    t.add_argument(
        "--playback-reserve-ms",
        type=int,
        help="prioritize listeners with this much audio left (batch service only)",
    )
    o = sub.add_parser("omni")
    o.add_argument(
        "--waveform-max-batch",
        type=int,
        help="maximum requests per Token2Wav replay (default is the live slot count)",
    )
    o.add_argument(
        "--waveform-batch-budget",
        type=int,
        help="maximum speech codes per Token2Wav replay, including padding",
    )
    o.add_argument(
        "--wider-windows",
        nargs="+",
        type=int,
        default=(),
        help="additional Token2Wav widths for an available backlog, in increasing order",
    )
    o.add_argument(
        "--waveform-log",
        type=Path,
        help="write width, active rows and total lanes to a new CSV file",
    )
    o.add_argument(
        "--first-window", type=int, default=48, help="codes in the first audio window"
    )
    o.add_argument("--window", type=int, default=96, help="base width for subsequent windows")
    o.add_argument(
        "--diffusion",
        choices=("step", "conditional", "window"),
        default="step",
        help="replay one RK4 step at a time, a conditional loop or a whole unrolled window",
    )
    o.add_argument("--decode-attention", choices=["sdpa", "cuda"], default="sdpa")
    o.add_argument("--dit-projection", choices=["fp32", "split-bf16"], default="fp32")
    o.add_argument("--vocoder-activation", choices=["torch", "cuda"], default="torch")
    t.add_argument("--backend", choices=["cuda", "torch"], required=True)
    for command, port, stages in ((t, 19634, 2), (o, 19635, 3)):
        command.add_argument(
            "--replay-streams",
            type=int,
            default=stages,
            choices=range(1, stages + 1),
            help="CUDA replay streams (default is one per stage)",
        )
        command.add_argument("--snapshot", type=Path, required=True)
        command.add_argument("--port", type=int, default=port)
        command.add_argument(
            "--max-batch", type=int, help="enable continuous batching with N slots"
        )
    t.add_argument(
        "--mix-prompts",
        action="store_true",
        help="share native Talker steps between new prompts and live frames",
    )
    args = parser.parse_args(argv)
    if args.model == "tts":
        if not 1 <= args.chunk <= 64:
            parser.error("--chunk must be between 1 and 64")
        if args.playback_reserve_ms is not None and (
            not args.max_batch or not 0 <= args.playback_reserve_ms <= 2**31 - 1
        ):
            parser.error("--playback-reserve-ms requires a nonnegative int32 and --max-batch")
    if (
        args.model == "tts"
        and args.mix_prompts
        and (args.backend != "cuda" or not args.max_batch)
    ):
        parser.error("--mix-prompts requires --backend cuda and --max-batch")
    if args.max_batch is not None and not 1 <= args.max_batch <= 64:
        parser.error("--max-batch must be between 1 and 64")
    if args.model == "omni":
        if args.decode_attention == "cuda" and not args.max_batch:
            parser.error("--decode-attention cuda requires --max-batch")
        if not args.max_batch and (
            args.waveform_max_batch is not None
            or args.waveform_batch_budget is not None
            or args.wider_windows
            or args.waveform_log
        ):
            parser.error("waveform batching options require --max-batch")
        if args.waveform_max_batch is not None and not 1 <= args.waveform_max_batch <= 64:
            parser.error("--waveform-max-batch must be between 1 and 64")
        if not 8 <= args.first_window <= args.window <= 32768:
            parser.error("require 8 <= --first-window <= --window <= 32768")
        width = args.window
        for larger in args.wider_windows:
            if not width < larger <= 32768:
                parser.error("--wider-windows must increase from --window up to 32768")
            width = larger
        if args.waveform_batch_budget is not None and args.waveform_batch_budget < width:
            parser.error("--waveform-batch-budget must fit the largest window")

    return args


def main():
    args = parse_args()
    server_type = ConcurrentServer if args.max_batch else HTTPServer
    with ExitStack() as stack:
        server = stack.enter_context(
            server_type(("127.0.0.1", args.port), Speech if args.model == "tts" else Omni)
        )
        if args.model == "tts":
            from qwen3_tts import CHECKPOINT, Model

            server.model = Model(args.snapshot, backend=args.backend)
            server.mix_prompts = args.mix_prompts
            server.chunk = args.chunk
            server.playback_reserve_ms = args.playback_reserve_ms
            options = {"capacity": 96, "limit": 256, "first": 1, "chunk": args.chunk}
            if args.playback_reserve_ms is not None:
                options["playback_reserve_ms"] = args.playback_reserve_ms
            if args.mix_prompts:
                options["mix_prompts"] = True
        else:
            from qwen25_omni import CHECKPOINT, Model

            server.model = Model(
                args.snapshot,
                dit_projection=args.dit_projection,
                vocoder_activation=args.vocoder_activation,
            )
            server.decode_attention = args.decode_attention
            server.first_window = args.first_window
            server.window = args.window
            server.diffusion = args.diffusion
            server.waveform_max_batch = args.waveform_max_batch
            options = {
                "capacity": 256,
                "first_window": args.first_window,
                "window": args.window,
                "diffusion": args.diffusion,
            }
            if args.max_batch:
                options["decode_attention"] = args.decode_attention
                if args.waveform_max_batch is not None:
                    options["waveform_max_batch"] = args.waveform_max_batch
                options["waveform_batch_budget"] = args.waveform_batch_budget
                options["wider_windows"] = args.wider_windows
                if args.waveform_log:
                    output = stack.enter_context(args.waveform_log.open("x", newline=""))
                    options["trace"] = waveform_trace(output)
        server.replay_streams = args.replay_streams
        server.service = None
        if args.max_batch:
            options["replay_streams"] = args.replay_streams
            server.service = stack.enter_context(
                server.model.batcher(args.max_batch, **options)
            )
        else:
            initial = () if args.model == "tts" else (server.model.prompt("Hello"),)
            server.session = server.model.capture(*initial, **options)
        server.checkpoint = CHECKPOINT
        print(f"Ready on loopback port {args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
