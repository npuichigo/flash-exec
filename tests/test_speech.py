"""Check the speech benchmark clocks and protocol without a GPU or a server."""

import json
import struct
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "speech"))

from client import tts_trials
from metrics import BLOCK, measure

from workloads import events, tts

QUIET = bytes(BLOCK * 2)
LOUD = struct.pack("<h", -328) * BLOCK


class TimingTests(unittest.TestCase):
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

    def test_unacknowledged_schedule(self):
        response = SimpleNamespace(getheader=lambda _: None)
        with (
            patch("workloads.post", return_value=(0, response)),
            self.assertRaisesRegex(RuntimeError, "benchmark adapter"),
        ):
            tts(None, 0, 42, "serial", False)


if __name__ == "__main__":
    unittest.main()
