"""Offline, token-ID-only benchmark adapters for the two teaching engines.

Use the versions pinned in the experiment notes. Each engine runs alone in
a fresh process. Keep the model, scheduler, cache layout and CUDA graphs.
"""
from contextlib import contextmanager


@contextmanager
def mini_backend(args):
    if args.engine == "nano":
        from nanovllm import LLM, SamplingParams
        engine = LLM(str(args.model), max_model_len=args.context, max_num_seqs=args.batch)
        # Upstream rejects temperature=0. Replace just the sampling operation
        # on this instance. The dummy temperature is ignored by argmax.
        engine.model_runner.sampler = lambda logits, temperatures: logits.argmax(dim=-1)

        def generate(prompts, lengths):
            # No previous batch can contribute a prefix hit. Inputs within a
            # batch have distinct initial pages in these workloads.
            engine.scheduler.block_manager.hash_to_block_id.clear()
            params = [SamplingParams(temperature=1., max_tokens=n, ignore_eos=True)
                      for n in lengths]
            results = engine.generate(prompts, params, use_tqdm=False)
            return [r["token_ids"] for r in results]
    else:
        from minisgl.core import SamplingParams
        from minisgl.llm import LLM
        engine = LLM(str(args.model), max_seq_len_override=args.context, max_extend_tokens=16384,
                     cuda_graph_max_bs=args.batch, max_running_req=args.batch, page_size=256,
                     cache_type="naive")
        # Mini drops a final EOS in its output adapter even under ignore_eos.
        engine.eos_token_id = -1

        def generate(prompts, lengths):
            params = [SamplingParams(temperature=0., max_tokens=n, ignore_eos=True)
                      for n in lengths]
            return [r["token_ids"] for r in engine.generate(prompts, params)]

    # Both public offline APIs unconditionally detokenize the batch.
    # Keep the token IDs and apply the same independent quality check as
    # the other engines after the timer has stopped.
    decode = engine.tokenizer.decode
    try:
        engine.tokenizer.decode = lambda *_a, **_kw: ""
        yield generate
    finally:
        engine.tokenizer.decode = decode
