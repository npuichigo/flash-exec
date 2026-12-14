"""CPU-only checks for the offline length sweep."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from bench import cases, measure, mixed_workload


class SweepTests(unittest.TestCase):
    def test_rejects_invalid_sizes_before_tokenization(self):
        for shape in ("64x0", "0x1", "2000000000x2", "a", "2x2x2"):
            args = SimpleNamespace(mixed=False, batch=1, context=2048, shapes=shape)
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                list(cases(args, None))

    def test_shapes_are_unique(self):
        args = SimpleNamespace(mixed=False, batch=1, context=2048, shapes="64x1,64x01")
        with patch("bench.workload", return_value=([[0] * 64], ["Paris"])):
            with self.assertRaisesRegex(ValueError, "duplicate shape"):
                list(cases(args, None))

    def test_mixed_draw_order(self):
        prompts, lengths = mixed_workload()
        self.assertEqual((len(prompts), len(lengths)), (256, 256))
        self.assertEqual(sum(map(len, prompts)), 142827)
        self.assertEqual(sum(lengths), 133966)
        self.assertTrue(all(100 <= n <= 1024 for n in [*map(len, prompts), *lengths]))

    def test_output_rate_excludes_warmup_and_prompt_tokens(self):
        args = SimpleNamespace(warmup=1, repeat=3)
        prompts, lengths = [[1], [2, 3]], [2, 4]

        def generate(inputs, sizes):
            self.assertEqual((inputs, sizes), (prompts, lengths))
            return [[1] * size for size in sizes]

        with patch("bench.time.perf_counter", side_effect=[0, 9, 9, 10, 10, 13, 13, 15]):
            row = measure(args, None, generate, prompts, lengths, [])
        self.assertEqual(row["seconds"], [1, 3, 2])
        self.assertEqual(row["median_batch_ms"], 2000)
        self.assertEqual(row["output_tokens_s"], 3)

    def test_wrong_lengths_fail_even_with_equal_total(self):
        args = SimpleNamespace(warmup=1, repeat=1)
        with self.assertRaisesRegex(ValueError, "output lengths"):
            measure(args, None, lambda *_: [[1, 2], [3]], [[0], [0]], [1, 2], [])


if __name__ == "__main__":
    unittest.main()
