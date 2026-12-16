"""CPU checks for the correctness and timing of the natural-stop benchmark."""
import asyncio
from contextlib import redirect_stderr
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from math_sweep import (INVALID, arrival_times, final_text, gpu_activity, mean_rate, measure,
                        metrics, number, pack, read_trace, saved_arrivals, trace_bytes, unpack)
from stream_sweep import (engine_options, model_options, new_tokens, overlap_settings, parse_options,
                          parser, resolved_settings, text_frames)
from grade_replay import leases, records
from compare_serving import compare, summarize
from host_cpu import _counters, host_cpu
import compare_prefixes as prefixes


class PrefixTests(unittest.TestCase):
    def test_first_disagreement(self):
        prompts = [[11], [12], [13]]
        a = np.array([[2, 3, 4], [5, 6, 7], [1, 1, 1]])
        b = np.array([[2, 3, 4], [5, 8, 2], [2, 1, 1]])
        self.assertEqual(list(prefixes.decisions(prompts, a, b)),
                         [(1, 1, [12, 5], 6, 8), (2, 0, [13], 1, 2)])
        self.assertEqual(list(prefixes.decisions(prompts, a, a)), [])
        b[1, 1] = -1
        with self.assertRaises(ValueError):
            list(prefixes.decisions(prompts, a, b))
        with self.assertRaises(ValueError):
            list(prefixes.decisions(prompts, a, b[:2]))

    def test_ties(self):
        stats = prefixes.statistics([0, 0.125, 0.25], [0, 4, 5])
        self.assertEqual(stats["at_maximum"], 1)
        self.assertEqual(stats["in_top_five"], 2)
        self.assertEqual(stats["mean_gap"], 0.125)

    def test_rejects_invalid_token_archives(self):
        from hashlib import sha256
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            ids = np.asarray([[1, 2, -1]], dtype=np.int32)
            record = dict(requests=1, completion_sha256=sha256(ids.tobytes()).hexdigest())
            report = dict(data_sha256=prefixes.DATA_SHA256, runs=[record], max_tokens=3,
                          temperature=0, stop_ids=[2])
            path.write_text(json.dumps(report))
            np.savez(path.with_suffix(".npz"), ids0=ids)
            np.testing.assert_array_equal(prefixes.read(path, 0)[1], ids)
            with self.assertRaises(ValueError):
                prefixes.read(path, 1)
            for key, value in (("temperature", 1), ("stop_ids", [1]), ("stop_ids", [3]),
                               ("max_tokens", 4), ("runs", [dict(record, completion_sha256="wrong")])):
                path.write_text(json.dumps(dict(report, **{key: value})))
                with self.assertRaises(ValueError):
                    prefixes.read(path, 0)


class ScoreTests(unittest.TestCase):
    def test_independent_trace(self):
        arrivals = arrival_times(101, 10, 41)
        self.assertEqual(arrivals[0], 0)
        self.assertEqual(arrivals[-1], 10_000_000)
        self.assertTrue((np.diff(arrivals) >= 0).all())
        self.assertEqual(trace_bytes(arrivals), trace_bytes(arrival_times(101, 10, 41)))
        np.testing.assert_array_equal(arrivals, np.fromstring(trace_bytes(arrivals), sep=" "))
        for count, rate in ((1, 5), (2, 0)):
            with self.assertRaises(ValueError):
                arrival_times(count, rate, 41)

    def test_custom_trace(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "requests.us"
            path.write_bytes(b"0\r\n0\r\n5000000")
            arrivals = read_trace(path, 3)
            self.assertEqual(arrivals.tolist(), [0, 0, 5_000_000])
            self.assertEqual(mean_rate(arrivals), .4)
            report = dict(arrival_source="trace", arrival_rate=.4,
                          arrival_sha256=sha256(trace_bytes(arrivals)).hexdigest())
            np.testing.assert_array_equal(saved_arrivals(report, 3, path), arrivals)
            path.write_text("0\n1\n5000000\n")
            with self.assertRaisesRegex(ValueError, "trace changed"):
                saved_arrivals(report, 3, path)
            path.write_text("0\n0\n0\n")
            self.assertIsNone(mean_rate(read_trace(path, 3)))
            with self.assertRaisesRegex(ValueError, "rate changed"):
                saved_arrivals(report, 3, path)
            for raw in ("", "0\n1", "0\n1\n2\n3", "1\n2\n3", "0\n2\n1", "0\n-1\n2",
                        "0\n\n2", "0\n2.5\n3", "0\n1\n2147483648"):
                path.write_text(raw)
                with self.subTest(raw=raw), self.assertRaises(ValueError):
                    read_trace(path, 3)

    def test_late_dispatch_included_in_latency(self):
        us = np.array([[0, 1000, 2000], [10000, 11000, 12000]])
        def trial(arrivals):
            return metrics(.012, np.array([[51], [51]]), us, np.ones((2, 2)),
                           np.ones(2), [51], arrivals)
        self.assertEqual(trial(None)["ttft_p95_ms"], 1)
        timed = trial(np.array([0, 2000]))
        self.assertAlmostEqual(timed["ttft_p50_ms"], 5)
        self.assertNotIn("refill_ttft_p50_ms", timed)
        self.assertAlmostEqual(timed["dispatch_p95_ms"], 7.6)
        self.assertAlmostEqual(timed["post_dispatch_ttft_p95_ms"], 1)
        self.assertAlmostEqual(timed["ttft_p95_ms"], 8.6)
        self.assertAlmostEqual(timed["latency_p95_ms"], 9.6)
        with self.assertRaises(ValueError):
            trial(np.array([0, 11000]))

    def test_first_batch_and_refill_clocks(self):
        us = np.array([[0, 9000, 9000], [0, 8000, 8000],
                       [8000, 11000, 11000], [9000, 10000, 10000]])

        def trial(clients, trace=None):
            return metrics(.012, np.full((4, 1), 51), us, np.ones((4, 2)),
                           np.ones(4), [51], trace, refill_from=clients)

        run = trial(2)
        self.assertEqual(run["ttft_p50_ms"], 5.5)
        self.assertAlmostEqual(run["ttft_p95_ms"], 8.85)
        self.assertEqual(run["refill_ttft_p50_ms"], 2)
        self.assertAlmostEqual(run["refill_ttft_p90_ms"], 2.8)
        self.assertAlmostEqual(run["refill_ttft_p95_ms"], 2.9)
        self.assertAlmostEqual(run["refill_ttft_p99_ms"], 2.98)
        for count in (None, 4, 5):
            self.assertNotIn("refill_ttft_p50_ms", trial(count))
        for count in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                trial(count)
        with self.assertRaises(ValueError):
            trial(2, np.zeros(4))

        report = {"engine": "flash", "clients": 2, "max_tokens": 1,
                  "policies": ["waves", "continuous"], "runs": [trial(None), run]}
        waves, continuous = summarize(report)
        self.assertEqual(waves["mean_ttft_p50_ms"], 5.5)
        self.assertNotIn("mean_refill_ttft_p50_ms", waves)
        self.assertEqual(continuous["mean_refill_ttft_p50_ms"], 2)
        for invalid in (trial(None), dict(run, ttft_p90_ms=1), dict(run, refill_ttft_p99_ms=None)):
            with self.assertRaises(ValueError):
                list(summarize(dict(report, runs=[trial(None), invalid])))

    def test_post_dispatch_uses_paired_clocks(self):
        # Equal arrival-to-token durations with opposite sources of delay.
        us = np.array([[0, 9000, 10000], [10000, 11000, 12000]])
        report = metrics(.012, np.array([[51], [51]]), us, np.ones((2, 2)),
                         np.ones(2), [51], np.array([0, 2000]))
        self.assertAlmostEqual(report["dispatch_p95_ms"], 7.6)
        self.assertAlmostEqual(report["post_dispatch_ttft_p95_ms"], 8.6)
        self.assertAlmostEqual(report["ttft_p95_ms"], 9)

    def test_thinking_is_excluded(self):
        class FakeTokenizer:
            def decode(self, ids, **kw):
                return ["<think>#### 15", "<think>#### 15</think>\n#### 17",
                        "#### 42", "<think>#### 15</think>"][ids[0]]
        tok = FakeTokenizer()
        for i, expected in enumerate([INVALID, 17, 42, INVALID]):
            text = final_text(tok, np.array([i, -1]), True)
            self.assertEqual(number(text, True), expected)
            self.assertEqual(number(text, False), expected)

    def test_final_number(self):
        for text, expected in [("#### <18>", 18), ("#### 10\n#### -2,004.00.", -2004),
                               ("#### +0", 0), ("#### < 2 >.", 2), ("#### 2.5", INVALID),
                               ("#### <2", INVALID), ("#### 20 km", INVALID),
                               ("20", INVALID), ("####", INVALID), ("#### 2 3", INVALID),
                               ("#### 9223372036854775808", INVALID)]:
            with self.subTest(text=text):
                self.assertEqual(number(text, True), expected)
        self.assertEqual(number("step 1. Result is 20 km.", False), 20)
        self.assertEqual(number("no number", False), INVALID)

    def test_clock_round_trip(self):
        us = np.array([[100, 106, 106, 110, 115], [119, 125, -1, -1, 128]])
        np.testing.assert_array_equal(unpack(pack(us)), us)
        self.assertEqual(pack(us).dtype, np.int32)
        with self.assertRaises(ValueError):
            pack(us + 2**31)

    def test_timing_and_stop_checks(self):
        # The first answer hits the cap, the second hits the second EOS ID.
        us = np.array([[0, 10, 11, 11, 16], [16, 21, -1, -1, 25]])
        ids = np.array([[7, 8, 9], [51, -1, -1]])
        pred = np.array([[1, 1], [INVALID, 2]])
        gold = np.array([1, 2])
        def score():
            return metrics(0.5, ids, us, pred, gold, [50, 51])
        trial = score()
        self.assertEqual((trial["strict_hits"], trial["last_number_hits"]), (1, 2))
        self.assertEqual((trial["stopped"], trial["output_tokens"]), (1, 4))
        self.assertEqual((trial["correct_s"], trial["questions_s"]), (2, 4))
        ids[0, 1] = 50
        with self.assertRaises(ValueError):
            score()
        ids[0, 1], ids[1, 0] = 8, 9
        with self.assertRaises(ValueError):
            score()
        ids[1, 0], us[1, -1] = 51, 20
        with self.assertRaises(ValueError):
            score()


class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_cumulative_text_and_stop_ids(self):
        from tokenizers import Tokenizer, decoders, models
        tok = Tokenizer(models.WordLevel({"<0xC3>": 0, "<0xA9>": 1, "!": 2, "<eos>": 3}))
        tok.decoder = decoders.ByteFallback()
        tok.add_special_tokens(["<eos>"])
        closed = []

        async def stream():
            try:
                for chunk in ([0], [1, 2], [3]):
                    yield chunk
            finally:
                closed.append(True)

        frames = [frame async for frame in text_frames(stream(), tok)]
        self.assertEqual(frames, [([0], ""), ([0, 1, 2], "é!"), ([0, 1, 2, 3], "é!")])
        self.assertEqual(new_tokens(frames[1][0], 1), [1, 2])
        self.assertEqual(new_tokens(frames[-1][0], 4), [])
        with self.assertRaises(RuntimeError):
            new_tokens([1], 2)
        partial = text_frames(stream(), tok)
        await anext(partial)
        await partial.aclose()
        self.assertEqual(len(closed), 2)

    async def test_arrival_backlog(self):
        async def generate(prompt, cap, *, stop_ids):
            await asyncio.sleep(0)
            yield [prompt[0], stop_ids[0]]
        arrivals = np.array([0, 0, 2000])
        _, ids, times = await measure(generate, [[3], [5], [7]], 1, 2, [42], arrivals=arrivals)
        self.assertEqual(ids[:, 0].tolist(), [3, 5, 7])
        self.assertTrue((times[:, 0] >= arrivals).all())
        self.assertTrue((times[1:, 0] >= times[:-1, -1]).all())

    async def test_distinct_refill_policies(self):
        for waves in (False, True):
            finished = set()
            active = 0

            async def generate(prompt, cap, *, stop_ids):
                nonlocal active
                i = prompt[0]
                active += 1
                self.assertLessEqual(active, 2)
                if i == 0:
                    await asyncio.sleep(0)
                if i == 2:
                    self.assertIn(1, finished)
                    self.assertEqual(0 in finished, waves)
                yield [i, stop_ids[0]]
                active -= 1
                finished.add(i)

            prompts = [[i] for i in range(5)]
            _, ids, _ = await measure(generate, prompts, 2, 4, [51], waves=waves)
            self.assertEqual(ids[:, 0].tolist(), list(range(5)))
            self.assertEqual(finished, set(range(5)))
            self.assertEqual(active, 0)

    async def test_chunked_delivery(self):
        async def generate(prompt, cap, *, stop_ids):
            yield prompt
            yield [1, stop_ids[1]]
        elapsed, ids, times = await measure(generate, [[4], [5]], 1, 5, [50, 51])
        self.assertGreater(elapsed, 0)
        self.assertEqual(ids.tolist(), [[4, 1, 51, -1, -1], [5, 1, 51, -1, -1]])
        self.assertGreaterEqual(times[1, 0], times[0, -1])
        np.testing.assert_array_equal(times[:, 2], times[:, 3])
        np.testing.assert_array_equal(times, unpack(pack(times)))


class OptionTests(unittest.TestCase):
    def parse(self, *args):
        with patch.object(sys, "argv", ["sweep", "--model", "m", "--out", "r", *args]):
            return parse_options(parser())

    def options(self, *args):
        return self.parse("--fixed-budgets", *args).graph_options

    def test_constructor_defaults(self):
        for engine, expected in (
            ("vllm", dict(speculative_config=dict(method="mtp", num_speculative_tokens=1))),
            ("sglang", dict(speculative_algorithm="EAGLE", speculative_num_steps=1,
                            speculative_eagle_topk=1, speculative_num_draft_tokens=2)),
        ):
            args = self.parse(engine)
            self.assertTrue(args.engine_defaults)
            self.assertEqual(engine_options(args), {})
            args.qwen35, args.draft_tokens = True, 0
            self.assertEqual(engine_options(args), {})
            args.draft_tokens = 1
            self.assertEqual(engine_options(args), expected)
            fixed = engine_options(self.parse(engine, "--fixed-budgets"))
            self.assertTrue(fixed["skip_tokenizer_init"])
            if engine == "sglang":
                self.assertTrue(fixed["disable_radix_cache"])
            else:
                self.assertFalse(fixed["enable_prefix_caching"])

    def test_no_hidden_overrides(self):
        for args in (("vllm", "--full-graphs"), ("sglang", "--sglang-mixed-chunk"),
                     ("vllm", "--vllm-suffix", "3"), ("sglang", "--context", "512"),
                     ("flash", "--depth", "1"), ("flash", "--poll-us", "5"),
                     ("flash", "--poll-us", "0"),
                     ("vllm", "--slots", "32"), ("sglang", "--rows", "1024")):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse(*args)
        with patch.dict(os.environ, FLASH_GRAPHS="0"), redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit):
            self.parse("flash")

    def test_poll_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.parse("flash").poll_us, 50)
        self.assertEqual(self.parse("flash", "--fixed-budgets").poll_us, 0)
        self.assertEqual(self.parse("flash", "--fixed-budgets", "--poll-us", "77").poll_us, 77)
        for name in ("sglang", "vllm"):
            self.assertEqual(self.parse(name).poll_us, 0)

    def test_resolved_limits(self):
        engine = Mock()
        cfg = engine.vllm_config
        cfg.model_config = SimpleNamespace(dtype="torch.bfloat16", max_model_len=40960)
        cfg.scheduler_config = SimpleNamespace(max_num_seqs=128, max_num_batched_tokens=2048,
                                               stream_interval=1)
        cfg.cache_config.enable_prefix_caching = True
        expected = dict(dtype="bfloat16", slots=128, rows=2048, context=40960,
                        prefix_cache=True, stream_interval=1)
        self.assertEqual(resolved_settings(engine, "vllm"), expected)
        engine.tokenizer_manager.model_config = SimpleNamespace(dtype="torch.bfloat16", context_len=40960)
        engine.server_args.resolved_dict.return_value = dict(
            max_running_requests=None, chunked_prefill_size=8192, stream_interval=1,
            disable_radix_cache=False, incremental_streaming_output=False, model_path="private")
        self.assertEqual(resolved_settings(engine, "sglang"),
                         dict(expected, slots=None, rows=8192, incremental_streaming_output=False))

    def test_prompt_delay_options(self):
        flags = ("--prefill-delay-steps", "--prefill-delay-min-decode")
        self.assertEqual(self.options("flash", flags[0], "4", flags[1], "32"), {})
        for flag in flags:
            for engine, value in (("flash", "-1"), ("flash", "2147483648"),
                                  ("vllm", "1"), ("sglang", "1")):
                with self.subTest(flag=flag, engine=engine, value=value), \
                        redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.options(engine, flag, value)

    def test_graph_options(self):
        for engine in ("flash", "vllm", "sglang"):
            self.assertEqual(self.options(engine), {})
        self.assertEqual(self.options("vllm", "--full-graphs"),
                         {"compilation_config": {"cudagraph_mode": "FULL"}})
        config = self.options("vllm", "--full-graphs", "--vllm-capture-sizes", "1,4,16")
        self.assertEqual(config["compilation_config"]["prefill_cudagraph_capture_token_sizes"], [1, 4, 16])
        self.assertEqual(self.options("sglang", "--full-graphs"), {"cuda_graph_backend_prefill": "full"})
        self.assertEqual(self.options("sglang", "--sglang-mixed-chunk"), {"enable_mixed_chunk": True})
        self.assertEqual(self.options("sglang", "--full-graphs", "--sglang-prefill-slots", "64",
                                      "--sglang-mixed-chunk"),
                         dict(enable_mixed_chunk=True, cuda_graph_config=dict(
                             prefill=dict(backend="full", full_prefill_max_req=64))))
        for args in [("flash", "--full-graphs"), ("flash", "--sglang-mixed-chunk"),
                     ("vllm", "--full-graphs", "--sglang-prefill-slots", "1"),
                     ("sglang", "--sglang-prefill-slots", "1"),
                     ("sglang", "--full-graphs", "--sglang-prefill-slots", "129"),
                     ("vllm", "--vllm-capture-sizes", "1"),
                     ("sglang", "--full-graphs", "--vllm-capture-sizes", "1")]:
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.options(*args)
        for sizes in ("", "1,0", "0", "1,1", "1,8193", "3,2", "1,two"):
            with self.subTest(sizes=sizes), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.options("vllm", "--full-graphs", "--vllm-capture-sizes", sizes)

    def test_qwen3_overlap(self):
        for engine, option in [("vllm", dict(async_scheduling=False)),
                               ("sglang", dict(disable_overlap_schedule=True))]:
            self.assertEqual(model_options(SimpleNamespace(engine=engine)), {})
            self.assertEqual(model_options(SimpleNamespace(engine=engine, disable_overlap=True)), option)

    def test_qwen3_suffix(self):
        argv = ["sweep", "vllm", "--model", "m", "--out", "r", "--fixed-budgets", "--vllm-suffix", "3"]
        with patch.object(sys, "argv", argv):
            args = parse_options(parser())
        config = dict(method="suffix", num_speculative_tokens=3,
                      suffix_decoding_max_tree_depth=10, suffix_decoding_corpus_tokens=0)
        self.assertEqual(model_options(args), dict(speculative_config=config))
        args.disable_overlap = True
        self.assertEqual(model_options(args), dict(speculative_config=config, async_scheduling=False))
        for engine, count in (("sglang", "3"), ("flash", "3"), ("vllm", "0"),
                              ("vllm", "-1"), ("vllm", "2048")):
            with self.subTest(engine=engine, count=count), redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                self.options(engine, "--vllm-suffix", count)
        ap = parser()
        ap.add_argument("--qwen35", action="store_true")
        with patch.object(sys, "argv", argv + ["--qwen35"]), redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit):
            parse_options(ap)

    def test_qwen35(self):
        args = SimpleNamespace(qwen35=True, draft_tokens=1, draft_vocab=248320, slots=8,
                               disable_overlap=False, seed=3, context=1020, engine="flash")
        self.assertTrue(model_options(args)["qwen35"].mtp)
        for policy in ("mtp", "late", "ahead"):
            args.verification = policy
            config = model_options(args)["qwen35"]
            self.assertEqual(config.early_readback, policy != "late")
            self.assertEqual(config.check_before_launch, policy != "ahead")
        args.verification = None
        for depth in range(1, 6):
            args.draft_tokens = depth
            args.engine = "vllm"
            vllm = model_options(args)
            self.assertEqual(vllm["speculative_config"]["num_speculative_tokens"], depth)
            self.assertTrue(vllm["async_scheduling"])
            args.engine = "sglang"
            sglang = model_options(args)
            self.assertEqual(sglang["speculative_num_steps"], depth)
            self.assertEqual(sglang["speculative_num_draft_tokens"], depth + 1)
            self.assertFalse(sglang["disable_overlap_schedule"])
        args.draft_tokens = 0
        self.assertNotIn("speculative_algorithm", model_options(args))
        args.engine = "vllm"
        self.assertNotIn("speculative_config", model_options(args))
        args.engine = "flash"
        self.assertFalse(model_options(args)["qwen35"].mtp)
        args.qwen35 = False
        self.assertEqual(model_options(args), {})


class ActivityTests(unittest.TestCase):
    def test_opt_in(self):
        report = {}
        with patch.dict(sys.modules, pynvml=None), gpu_activity(report, False) as sample:
            with sample():
                pass
        self.assertEqual(report, {})

    def test_measure_and_cleanup(self):
        nv = Mock(NVML_SUCCESS=0)
        metric = SimpleNamespace(value=85.3, nvmlReturn=0)
        nv.c_nvmlGpmMetricsGet_t.return_value = SimpleNamespace(metrics=[metric])
        nv.nvmlGpmMetricsGet.return_value = SimpleNamespace(metrics=[metric])
        nv.nvmlGpmSampleAlloc.side_effect = ["first", "last"]
        report = {}
        with (patch.dict(sys.modules, pynvml=nv), patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-test"),
              self.assertRaises(RuntimeError), gpu_activity(report, True) as sample):
            with sample():
                pass
            metric.nvmlReturn = 1
            with sample():
                pass
        self.assertEqual(report["gpu_active_pct"], [85.3])
        nv.nvmlDeviceGetHandleByUUID.assert_called_once_with("GPU-test")
        self.assertEqual(nv.nvmlGpmSampleGet.call_count, 4)
        self.assertEqual([c.args[0] for c in nv.nvmlGpmSampleFree.call_args_list], ["last", "first"])
        nv.nvmlShutdown.assert_called_once()

    def test_reject_ambiguous_device(self):
        for value in ("", "0", "GPU-test,GPU-other"):
            nv = Mock()
            with (patch.dict(sys.modules, pynvml=nv), patch.dict(os.environ, CUDA_VISIBLE_DEVICES=value),
                  self.assertRaises(ValueError), gpu_activity({}, True)):
                pass
            nv.nvmlShutdown.assert_called_once()
            nv.nvmlGpmSampleAlloc.assert_not_called()


class HostCpuTests(unittest.TestCase):
    def test_comm_and_reaped_children(self):
        stat = b"7 (name ) with spaces) R " + b" ".join(str(i).encode() for i in range(4, 25))
        self.assertEqual(_counters(stat), (22, 14 + 15 + 16 + 17))

    def test_client_and_worker(self):
        report = {}
        with host_cpu(report, False):
            pass
        self.assertEqual(report, {})
        client = os.getpid()
        worker = client + 1
        readings = [{client: (1, 100), worker: (2, 200)}, {client: (1, 125), worker: (2, 350)}]
        with patch("host_cpu._tree", return_value=({client, worker}, {0, 1})), \
             patch("host_cpu._snapshot", side_effect=readings), \
             patch("host_cpu.perf_counter_ns", side_effect=[100, 1_000_000_100]), \
             patch("host_cpu.os.sysconf", return_value=100):
            with host_cpu(report, True):
                self.assertNotIn("host_cpu", report)
        self.assertEqual(report["host_cpu"], [dict(processes=2, allowed_cpus=2, ticks_per_second=100,
                                                   ticks=175, root_ticks=25, span_seconds=1)])

    def test_invalid_workers(self):
        initial = ({1}, {0})
        for tree, final in [(({1, 2}, {0}), (1, 10)), (({1}, {1}), (1, 10)),
                            (initial, (2, 12)), (initial, (1, 9))]:
            with patch("host_cpu._tree", side_effect=[initial, tree]), \
                 patch("host_cpu._snapshot", side_effect=[{1: (1, 10)}, {1: final}]):
                with self.assertRaises(RuntimeError), host_cpu({}, True):
                    pass

    def test_host_rates_by_policy(self):
        run = dict(seconds=1, requests=3, strict_hits=1, output_tokens=10,
                   ttft_p95_ms=1, latency_p95_ms=4)
        cpu = dict(processes=2, allowed_cpus=2, ticks_per_second=100,
                   ticks=100, root_ticks=10, span_seconds=1.01)
        report = dict(engine="vllm", runs=[run, run, dict(run, seconds=3, output_tokens=30)],
                      max_tokens=10, policies=["continuous", "waves", "continuous"],
                      host_cpu=[cpu, dict(cpu, ticks=50), dict(cpu, span_seconds=3.01, ticks=500)])
        continuous, waves = summarize(report)
        self.assertEqual((continuous["cpu_cores"], continuous["cpu_us_per_token"]), (1.5, 150_000))
        self.assertEqual((waves["cpu_cores"], waves["cpu_us_per_token"]), (.5, 50_000))
        for change in (dict(processes=0), dict(allowed_cpus=False), dict(ticks=9), dict(root_ticks=-1),
                       dict(ticks_per_second=0), dict(span_seconds=.99), dict(span_seconds=float("nan"))):
            with self.assertRaises(ValueError):
                list(summarize(dict(report, host_cpu=[dict(cpu, **change), *report["host_cpu"][1:]])))
        for change in (dict(host_cpu=[]), dict(host_cpu=None), dict(cpu_seconds=[1, 2, 3]),
                       dict(engine="native")):
            with self.assertRaises(ValueError):
                list(summarize(dict(report, **change)))

    def test_resolved_flags(self):
        engine = Mock()
        engine.vllm_config.scheduler_config.async_scheduling = True
        self.assertEqual(overlap_settings(engine, "vllm"), dict(async_scheduling=True))
        engine.server_args.disable_overlap_schedule = False
        engine.server_args.resolved_dict.return_value = dict(disable_overlap_schedule=True)
        self.assertEqual(overlap_settings(engine, "sglang"), dict(disable_overlap_schedule=True))


class ComparisonTests(unittest.TestCase):
    def test_defaults_allow_different_engine_limits_only(self):
        run = dict(seconds=1, requests=3, strict_hits=1, output_tokens=6,
                   ttft_p95_ms=2, latency_p95_ms=5)
        base = dict(engine="flash", engine_defaults=True, model="qwen", dtype="bfloat16", seed=73,
                    slots=128, context=2048, rows=8192, prefix_cache=False, stream_interval=1,
                    clients=2, max_tokens=5, input_tokens=20, stop_ids=[99], thinking=False,
                    temperature=0, sampling={}, warmup=2, warmup_questions=3, warmup_cap=5,
                    data_sha256="data", workload_sha256="questions", runs=[run])
        peer = dict(base, engine="vllm", rows=2048, context=40960, prefix_cache=True, engine_options={})
        self.assertEqual(len(list(compare([("base", base), ("peer", peer)]))), 2)
        for change in (dict(engine_defaults=False), dict(clients=3), dict(warmup_questions=2),
                       dict(dtype="float16"), dict(stop_ids=[100]), dict(workload_sha256="new")):
            with self.assertRaises(ValueError):
                list(compare([("base", base), ("peer", dict(peer, **change))]))
        with self.assertRaises(ValueError):
            list(compare([("base", dict(base, engine_defaults=False)),
                          ("peer", dict(peer, engine_defaults=False))]))

    def test_arrival_workload_matches(self):
        run = dict(seconds=1, requests=3, strict_hits=1, output_tokens=6,
                   dispatch_p95_ms=2, ttft_p95_ms=3, latency_p95_ms=5)
        report = dict(engine="native", max_tokens=2, stop_ids=[99], input_tokens=8,
                      data_sha256="labels", workload_sha256="questions",
                      policies=["arrivals"], runs=[run], arrival_rate=50, arrival_sha256="trace")
        row, = compare([("test", report)])
        self.assertEqual(row["mean_dispatch_p95_ms"], 2)
        self.assertNotIn("mean_post_dispatch_ttft_p95_ms", row)
        measured = dict(run, post_dispatch_ttft_p95_ms=1.5)
        second = dict(run, post_dispatch_ttft_p95_ms=2.5)
        pair = dict(report, runs=[measured, second], policies=["arrivals"] * 2)
        row, = compare([("pair", pair)])
        self.assertEqual(row["mean_post_dispatch_ttft_p95_ms"], 2)
        for other in (run, *(dict(run, post_dispatch_ttft_p95_ms=v) for v in (None, -1, 4))):
            with self.assertRaises(ValueError):
                list(compare([("invalid", dict(pair, runs=[measured, other]))]))
        for rate in (.4, None):
            custom = dict(report, arrival_source="trace", arrival_rate=rate)
            row, = compare([("custom", custom)])
            self.assertEqual(row["arrival_rate"], rate)
        for change in (dict(arrival_rate=20), dict(arrival_sha256="other"),
                       dict(policies=["continuous"]), dict(runs=[dict(run, dispatch_p95_ms=10)])):
            with self.assertRaises(ValueError):
                list(compare([("base", report), ("other", dict(report, **change))]))

    def test_weighted_rates_and_matching_work(self):
        first = dict(seconds=1, requests=3, strict_hits=1, output_tokens=6,
                     ttft_p95_ms=1, latency_p95_ms=4)
        last = dict(first, seconds=3, strict_hits=2, output_tokens=10)
        report = dict(engine="native", max_tokens=5, stop_ids=[99], input_tokens=8,
                      data_sha256="labels", workload_sha256="questions",
                      policies=["continuous", "waves", "continuous"], runs=[first, first, last])
        cont, waves = compare([("test", report)])
        self.assertEqual((cont["correct_s"], cont["output_tokens_s"]), (0.75, 4))
        self.assertEqual((cont["min_correct"], cont["max_correct"]), (1, 2))
        self.assertEqual((waves["repeats"], waves["correct_s"]), (1, 1))
        timed = dict(report, depth=1, poll_us=50, prefill_delay_steps=2, prefill_delay_min_decode=32,
                     cpu_seconds=[.2, 1.2, .4], gpu_active_pct=[20, 40, 80])
        a, b, c, d = compare([("original", report), ("timed", timed)])
        self.assertEqual((a["cpu_cores"], b["poll_us"]), ("", ""))
        self.assertEqual((a["depth"], c["depth"]), ("", 1))
        self.assertEqual(c["poll_us"], 50)
        self.assertEqual((b["prefill_delay_steps"], c["prefill_delay_steps"]), ("", 2))
        self.assertNotIn("prefill_delay_min_decode", b)
        self.assertEqual(c["prefill_delay_min_decode"], 32)
        self.assertAlmostEqual(c["cpu_cores"], .15)
        self.assertAlmostEqual(d["cpu_cores"], 1.2)
        self.assertNotIn("gpu_active_pct", a)
        self.assertEqual((c["gpu_active_pct"], d["gpu_active_pct"]), (65, 40))
        for bad in [None, 3, [45, 60], [True, 1, 2], [101, 1, 2], [-1, 1, 2], [float("nan"), 1, 2]]:
            with self.assertRaises(ValueError):
                list(compare([("bad", dict(report, gpu_active_pct=bad))]))
        for invalid in [dict(cpu_seconds=[.1, .1]), dict(cpu_seconds=[.1, -1, .1]),
                        dict(workload_sha256="new"), dict(max_tokens=4), dict(policies=[]),
                        dict(runs=[first, last, dict(last, seconds=float("nan"))])]:
            with self.assertRaises(ValueError):
                list(compare([("base", report), ("other", dict(report, **invalid))]))


class ReplayTests(unittest.TestCase):
    def test_mixed_replay_settings(self):
        header = dict(requests=1, slots=1, mode="continuous", max_tokens=2,
                      draft_vocab=0, output_tokens=1)
        row = dict(ids=[51], start_us=1, at_us=[2], end_us=3)
        for change in (dict(draft_vocab=248320), dict(max_tokens=3), dict(slots=2),
                       dict(clients=2), dict(clients=1), dict(dynamic_clients=True),
                       dict(depth=1), dict(poll_us=50), {"prefill_delay_steps": 2},
                       dict(prefill_delay_min_decode=1), dict(cpu_seconds=1.0)):
            lines = [header, row, dict(header, **change), row]
            with self.assertRaises(ValueError):
                list(records(io.StringIO("\n".join(map(json.dumps, lines))), 1, 2))

    def test_native_cpu_clock(self):
        header = dict(requests=1, slots=1, mode="continuous", output_tokens=1, poll_us=50,
                      cpu_seconds=0.007)
        row = dict(ids=[51], start_us=1, at_us=[2], end_us=3)

        def parse(**changes):
            lines = [dict(header, **changes), row]
            return list(records(io.StringIO("\n".join(map(json.dumps, lines))), 1, 2))

        self.assertEqual(parse()[0][0], header)
        for depth in (1, 2):
            self.assertEqual(parse(depth=depth)[0][0]["depth"], depth)
        for depth in (0, 3, True, 1.5, None):
            with self.assertRaises(ValueError):
                parse(depth=depth)
        for change in (dict(poll_us=-1), dict(poll_us=.5), dict(cpu_seconds=-1),
                       dict(cpu_seconds=float("nan")), dict(cpu_seconds=float("inf")),
                       dict(poll_us=True), dict(cpu_seconds="1"), {"prefill_delay_steps": -1},
                       {"prefill_delay_steps": True}, {"prefill_delay_steps": 2**31},
                       dict(prefill_delay_min_decode=-1), dict(prefill_delay_min_decode=True),
                       dict(prefill_delay_min_decode=2**31)):
            with self.assertRaises(ValueError):
                parse(**change)

    def test_reuse_after_release(self):
        header = dict(requests=2, slots=1, mode="waves", decode_steps=1,
                      decode_rows=1, output_tokens=3)
        rows = [
            dict(ids=[6, 51], start_us=0, admit_us=1, at_us=[3, 5],
                 end_us=5, release_us=7, slot=0),
            dict(ids=[51], start_us=5, admit_us=7, at_us=[8],
                 end_us=9, release_us=10, slot=0),
        ]
        trace = io.StringIO("\n".join(json.dumps(row) for row in [header, *rows]))
        [(meta, ids, us, usage)] = list(records(trace, 2, 3))
        self.assertEqual(meta, header)
        self.assertEqual(ids.tolist(), [[6, 51, -1], [51, -1, -1]])
        self.assertEqual(us.tolist(), [[0, 3, 5, -1, 5], [5, 8, -1, -1, 9]])
        self.assertEqual(usage["occupied_fraction"], 0.9)
        measured = header | {"rows": 8, "prefill_steps": 2, "prefill_rows": 5}
        self.assertEqual(leases(measured, rows)["mean_prefill_rows"], 2.5)
        for change in ({"prefill_steps": 0}, {"prefill_rows": 17}, {"prefill_rows": 1},
                       {"prefill_steps": True}, {"prefill_rows": None}):
            with self.assertRaises(ValueError):
                leases(measured | change, rows)
        rows[1]["admit_us"] = 6
        with self.assertRaises(ValueError):
            leases(header, rows)
        rows[1]["admit_us"] = 7
        rows[0]["release_us"] = 4
        with self.assertRaises(ValueError):
            leases(header, rows)


if __name__ == "__main__":
    unittest.main()
