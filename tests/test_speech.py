"""Check the speech benchmark clocks and protocol without a GPU or a server."""

import io
import json
import struct
import sys
import unittest
from http.client import HTTPResponse
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "speech"))

from client import tts_trials
from continuous import run_level, summarize, warm_up, workload
from loopback import Speech, parse_args
from metrics import BLOCK, measure

from workloads import events, mentions, reply_errors, tts

QUIET = bytes(BLOCK * 2)
LOUD = struct.pack("<h", -328) * BLOCK


class ServerOptions(unittest.TestCase):
    def test_tts_chunked_end(self):
        for truncated, reason in [(True, b"length"), (False, b"eos")]:
            handler = Speech.__new__(Speech)
            handler.wfile = io.BytesIO()
            handler.request_version = "HTTP/1.1"
            handler.schedule = None
            handler.log_request = Mock()
            handler.begin("audio/pcm")
            handler.write_chunk(LOUD)
            handler.write_chunk(QUIET)
            handler.finish_stream({"truncated": truncated})
            wire = handler.wfile.getvalue()
            trailer = b"X-Flash-Exec-Finish-Reason"
            self.assertIn(b"Trailer: " + trailer + b"\r\n", wire)
            self.assertTrue(wire.endswith(b"0\r\n" + trailer + b": " + reason + b"\r\n\r\n"))
            sock = Mock()
            sock.makefile.return_value = io.BytesIO(wire)
            response = HTTPResponse(sock)
            response.begin()
            self.assertEqual(response.read(), LOUD + QUIET)

    def test_tts_playback(self):
        cmd = ["tts", "--snapshot", "model", "--backend", "cuda"]
        self.assertIsNone(parse_args(cmd).playback_reserve_ms)
        self.assertEqual(parse_args(cmd).chunk, 4)
        args = parse_args(
            cmd + ["--max-batch", "8", "--chunk", "16", "--playback-reserve-ms", "20"]
        )
        self.assertEqual((args.chunk, args.playback_reserve_ms), (16, 20))
        for opts in (
            "--playback-reserve-ms 20",
            "--max-batch 8 --playback-reserve-ms -1",
            "--max-batch 8 --playback-reserve-ms 2147483648",
            "--chunk 0",
            "--chunk 65",
        ):
            with (
                self.subTest(opts=opts),
                patch("sys.stderr", io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_args(cmd + opts.split())

    def omni(self, *args):
        return parse_args(["omni", "--snapshot", "model", *args])

    def test_waveform_defaults(self):
        opts = self.omni()
        self.assertEqual((opts.first_window, opts.window, opts.diffusion), (48, 96, "step"))
        self.assertEqual(opts.decode_attention, "sdpa")
        self.assertIsNone(opts.waveform_max_batch)

    def test_window_shapes_and_replay(self):
        for mode in ("step", "conditional", "window"):
            opts = self.omni(
                "--max-batch",
                "16",
                "--decode-attention",
                "cuda",
                "--first-window",
                "24",
                "--window",
                "48",
                "--diffusion",
                mode,
                "--waveform-max-batch",
                "3",
                "--waveform-batch-budget",
                "192",
                "--wider-windows",
                "96",
                "192",
            )
            self.assertEqual((opts.first_window, opts.window, opts.diffusion), (24, 48, mode))
            self.assertEqual(opts.waveform_max_batch, 3)
            self.assertEqual(opts.wider_windows, [96, 192])
            self.assertEqual(opts.decode_attention, "cuda")
        opts = self.omni("--first-window", "48", "--window", "48", "--diffusion", "window")
        self.assertIsNone(opts.max_batch)

    def test_bad_waveform_options(self):
        for args in (
            "--first-window 7",
            "--first-window 49 --window 48",
            "--window 32769",
            "--diffusion invalid",
            "--waveform-max-batch 1",
            "--max-batch 4 --waveform-max-batch 0",
            "--max-batch 4 --waveform-max-batch 65",
            "--decode-attention cuda",
            "--wider-windows 144",
            "--max-batch 4 --window 144 --wider-windows 144",
            "--max-batch 4 --window 144 --waveform-batch-budget 96",
            "--max-batch 4 --wider-windows 192 --waveform-batch-budget 144",
        ):
            with (
                self.subTest(args=args),
                patch("sys.stderr", io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.omni(*args.split())


class TimingTests(unittest.TestCase):
    def test_concurrent_interval(self):
        def row(i, start, latency):
            return {
                "id": i,
                "clients": 2,
                "start_ms": start,
                "seconds": 1.5,
                "first_ms": latency,
                "continuous_ms": latency,
                "active_ms": latency + 10,
                "wall_ms": 500,
            }

        a, b = row(1, 100, 30), row(2, 350, 50)
        result = summarize([b, a])
        self.assertEqual(result["wall_s"], 0.75)
        self.assertEqual(result["audio_s_per_s"], 4)
        self.assertEqual(result["median_first_ms"], 40)
        self.assertEqual(result["p95_first_ms"], 50)
        failed = {"clients": 2, "id": 3, "start_ms": 850, "wall_ms": 250, "error": "timeout"}
        result = summarize([a, b, failed])
        self.assertNotIn("at_frame_limit", result)
        limited = summarize([{**a, "at_frame_limit": True}, {**b, "at_frame_limit": False}, failed])
        self.assertEqual(limited["at_frame_limit"], 1)
        self.assertEqual(result["failed"], 1)
        self.assertEqual(result["requests_s"], 2)
        self.assertEqual(result["audio_s_per_s"], 3)
        self.assertEqual(result["median_first_ms"], 40)
        self.assertNotIn("p95_first_ms", summarize([failed]))
        for invalid in ([], [a, a], [a, {**b, "clients": 1}]):
            with self.assertRaises(ValueError):
                summarize(invalid)

    def test_refill_without_round_barrier(self):
        # The second connection must be able to finish another request
        # even though the first connection has not finished its first.
        refill = Event()

        def generate(connection, i, epoch):
            if i == 0:
                self.assertTrue(refill.wait(3))
            if i == 2:
                refill.set()
            return {"index": i, "epoch": epoch}, LOUD

        with patch("continuous.HTTPConnection") as connect:
            runs = run_level(generate, 0, 2, 3, 0)
        self.assertEqual(connect.call_count, 2)
        self.assertEqual([row["client"] for row, _ in runs], [0, 1, 1])
        self.assertEqual(len({row["epoch"] for row, _ in runs}), 1)

    def test_disconnected_request_is_recorded_once(self):
        def generate(connection, i, epoch):
            if i == 1:
                raise ConnectionError("disconnected")
            return {}, LOUD

        with patch("continuous.HTTPConnection"):
            runs = run_level(generate, 0, 1, 3, 0)
        self.assertEqual([r["index"] for r, _ in runs], [0, 1, 2])
        self.assertEqual(runs[1][0]["error"], "ConnectionError")
        self.assertEqual([pcm for _, pcm in runs], [LOUD, None, LOUD])

    def test_warmup_keeps_partial_failures_separate(self):
        def generate(connection, i, epoch):
            if i == 1:
                raise ConnectionError("disconnected")
            return {}, LOUD

        log = io.StringIO()
        with patch("continuous.HTTPConnection"):
            self.assertEqual(warm_up(generate, 0, 1, 0, log), 1)
        rows = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual([row["index"] for row in rows], [0, 1, 2])
        self.assertEqual(rows[1]["error"], "ConnectionError")

    def test_warmup_aborts_broken_level_after_recording_all_clients(self):
        log = io.StringIO()
        with (
            patch("continuous.HTTPConnection"),
            self.assertRaisesRegex(RuntimeError, "all warmups failed at 4 clients"),
        ):
            warm_up(Mock(side_effect=ConnectionError), 0, 4, 0, log)
        rows = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual(sorted(row["client"] for row in rows), list(range(4)))
        self.assertTrue(all(row["error"] == "ConnectionError" for row in rows))

    def test_gap_and_leading_silence_are_independent(self):
        # The first 80 ms of audio arrive at t=7 but cover only up to t=87.
        # The next read arrives at t=104, so starting at t=24 avoids a gap.
        row = measure(QUIET * 8 + LOUD, [(7, 3840), (104, 480)], 106)
        self.assertEqual(row["first_ms"], 7)
        self.assertEqual(row["continuous_ms"], 24)
        self.assertEqual(row["lead_ms"], 80)
        self.assertEqual(row["active_ms"], 104)
        self.assertEqual(row["seconds"], 0.09)
        self.assertAlmostEqual(row["rtf"], 106 / 90)

    def test_split_sample(self):
        row = measure(LOUD, [(1, 1), (2, 478), (4, 1)], 5)
        self.assertEqual(row["continuous_ms"], 2)
        self.assertEqual(row["active_ms"], 4)

    def test_invalid(self):
        with self.assertRaisesRegex(ValueError, "nonquiet"):
            measure(QUIET, [(1, 480)], 2)
        for pcm, arrivals in (
            (LOUD[:-1], [(1, 479)]),
            (LOUD, [(1, 400)]),
            (LOUD, [(2, 240), (1, 240)]),
            (LOUD, [(5, 480)]),
        ):
            with self.assertRaises(ValueError):
                measure(pcm, arrivals, 3)

    def test_sse(self):
        chunks = [
            {"modality": "text", "choices": [{"delta": {"content": "blue"}}]},
            {"choices": [{"delta": {"audio": {"data": "YQ=="}}}]},
            {"modality": "audio", "choices": [{"delta": {"content": "Yg=="}}]},
        ]
        lines = [b"data: " + json.dumps(chunk).encode() + b"\n" for chunk in chunks]
        self.assertEqual(
            list(events([*lines, b"data: [DONE]\n"])),
            [("text", "blue"), ("audio", "YQ=="), ("audio", "Yg==")],
        )
        with self.assertRaisesRegex(ValueError, "end of stream"):
            list(events(lines))

    def test_alternating_pairs(self):
        args = SimpleNamespace(paired=True, repeat=2, vllm=False)
        with patch("client.tts", return_value=({}, LOUD)) as submit:
            rows = [row for row, _ in tts_trials(None, args)]
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        self.assertEqual(
            [row["schedule"] for row in rows if row["prompt"] == 0],
            ["overlap", "serial", "serial", "overlap"],
        )
        self.assertEqual(
            [call.args[2] for call in submit.call_args_list], [41] * 6 + [42] * 6 + [43] * 6
        )

    def test_repeated_recording_must_answer_the_same_prompt(self):
        reply = {"id": "a", "prompt": 0, "sha256": "digest"}
        same = {**reply, "id": "b"}
        self.assertEqual(reply_errors([reply, same, {"error": "timeout"}]), [])
        other = {**reply, "id": "c", "prompt": 1}
        self.assertIn("a and c", reply_errors([reply, same, other])[0])

    def test_correct_text_does_not_guarantee_correct_speech(self):
        self.assertTrue(mentions("Red!", "red"))
        self.assertFalse(mentions("The picture is blurred.", "red"))
        reply = {"id": "c08-0001", "prompt": "red", "text": "Red.", "sha256": "digest"}
        self.assertEqual(reply_errors([reply]), [])
        self.assertEqual(reply_errors([{**reply, "transcript": "It is red."}]), [])
        missed = reply_errors([{**reply, "transcript": "It is blue."}])
        self.assertIn("missing spoken answer in 1", missed[0])

    def test_unacknowledged_schedule(self):
        response = SimpleNamespace(getheader=lambda _: None)
        with (
            patch("workloads.post", return_value=(0, response)),
            self.assertRaisesRegex(RuntimeError, "benchmark adapter"),
        ):
            tts(None, 0, 42, "serial", False)

    def test_load_client_omits_seed_unless_requested(self):
        for explicit in (False, True):
            generate = workload(
                SimpleNamespace(model="tts", vllm=True, seeded=explicit, schedule=None)
            )
            response = Mock()
            response.read1.side_effect = [LOUD, b""]
            with patch("workloads.post", return_value=(0, response)) as post:
                row, _ = generate(None, 5, 0)
            body = post.call_args.args[2]
            self.assertEqual(row["request"], body)
            self.assertEqual(row["prompt"], 2)
            self.assertEqual(row["start_ms"], 0)
            if explicit:
                self.assertEqual(body["seed"], 43)
            else:
                self.assertNotIn("seed", body)

    def test_load_client_records_acknowledged_schedule(self):
        args = SimpleNamespace(model="tts", vllm=False, seeded=True, schedule="serial")
        response = Mock()
        response.read1.side_effect = [LOUD, b""]
        response.getheader.return_value = "serial"
        with patch("workloads.post", return_value=(0, response)) as post:
            row, _ = workload(args)(None, 5, 0)
        self.assertEqual(post.call_args.args[3], {"X-Flash-Exec-Schedule": "serial"})
        self.assertEqual(row["schedule"], "serial")

    def test_tts_tracks_limit_by_length(self):
        for frames in (255, 256):
            response = Mock()
            response.read1.side_effect = [struct.pack("<h", -328) * (frames * 1920), b""]
            response.getheader.return_value = "X-Flash-Exec-Finish-Reason"
            with patch("workloads.post", return_value=(0, response)):
                row, _ = tts(None, 0, 42, None, False)
            self.assertIs(row["at_frame_limit"], frames == 256)


if __name__ == "__main__":
    unittest.main()
