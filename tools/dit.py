"""DiT-XL/2-256 on the same C++ frame queue used for token generation.

Capture three CUDA graphs from Diffusers tensors, then lend the graph
executables to C++. The graphs own their memory until all trials finish.
"""
import argparse
import ctypes as ct
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F
from diffusers import AutoencoderKL, DDIMScheduler, DiTTransformer2DModel


class DiT:
    def __init__(self, root, steps, label, seed):
        self.steps = steps
        device, dtype = "cuda", torch.bfloat16
        kw = dict(local_files_only=True, use_safetensors=False, torch_dtype=dtype,
                  low_cpu_mem_usage=False)
        self.net = DiTTransformer2DModel.from_pretrained(root, subfolder="transformer", **kw).eval().cuda()
        self.vae = AutoencoderKL.from_pretrained(root, subfolder="vae", **kw).eval().cuda()
        self.scheduler = DDIMScheduler.from_pretrained(root, subfolder="scheduler", local_files_only=True)
        self.scheduler.set_timesteps(steps)
        c = self.net.config
        assert (c.in_channels, c.sample_size, c.patch_size, c.out_channels) == (4, 32, 2, 8)
        assert self.scheduler.config.prediction_type == "epsilon" and not self.scheduler.config.clip_sample
        self.seed = torch.randn((1, 4, 32, 32), dtype=dtype, device=device,
                                generator=torch.Generator(device=device).manual_seed(seed))
        self.labels = torch.tensor([label, 1000], device=device)
        self.z = torch.empty_like(self.seed)
        self.image = torch.empty((1, 3, 256, 256), dtype=dtype, device=device)
        self.idx = torch.zeros(1, device=device, dtype=torch.long)
        ts = self.scheduler.timesteps
        self.t = ts.to(device)
        self.all_t = self.t.repeat_interleave(2)
        # Deterministic DDIM, eta=0. Keep scheduler coefficients in FP32.
        alpha = self.scheduler.alphas_cumprod[ts]
        prev = torch.cat([alpha[1:], self.scheduler.final_alpha_cumprod.view(1)])
        self.coeff = torch.stack([alpha.sqrt(), (1-alpha).sqrt(), prev.sqrt(), (1-prev).sqrt()], 1).cuda()
        width = c.num_attention_heads * c.attention_head_dim
        self.mod = torch.empty((steps, len(self.net.transformer_blocks), 2, 6*width),
                               device=device, dtype=dtype)
        self.final = torch.empty((steps, 2, 2*width), device=device, dtype=dtype)
        self.guidance = 4.0

    def reset(self):
        self.z.copy_(self.seed)
        self.idx.zero_()

    def prepare(self):
        self.reset()
        # Class and time embeddings have no latent dependency. Batch them
        # over all steps, retaining each block's individual learned weights.
        labels = self.labels.repeat(self.steps)
        for i, block in enumerate(self.net.transformer_blocks):
            norm = block.norm1
            emb = norm.emb(self.all_t, labels, hidden_dtype=self.z.dtype)
            emb = norm.silu(emb)
            self.mod[:, i].copy_(norm.linear(emb).view(self.steps, 2, -1))
            if i == 0:
                self.final.copy_(self.net.proj_out_1(emb).view(self.steps, 2, -1))

    def factored(self, z):
        net = self.net
        x = net.pos_embed(z)
        mod = self.mod.index_select(0, self.idx)[0]
        for i, block in enumerate(net.transformer_blocks):
            bias, scale, gate, b2, s2, g2 = mod[i, :, None].chunk(6, -1)
            norm = block.norm1.norm(x) * (1 + scale) + bias
            x = x + gate * block.attn1(norm)
            norm = block.norm3(x) * (1 + s2) + b2
            x = x + g2 * block.ff(norm)
        bias, scale = self.final.index_select(0, self.idx)[0, :, None].chunk(2, -1)
        x = net.proj_out_2(net.norm_out(x) * (1 + scale) + bias)
        return x.view(2, 16, 16, 2, 2, 8).permute(0, 5, 1, 3, 2, 4).reshape(2, 8, 32, 32)

    def predict(self, factored):
        inp = torch.cat([self.z, self.z])
        if factored:
            out = self.factored(inp)
        else:
            t = self.t.index_select(0, self.idx).expand(2)
            out = self.net(inp, timestep=t, class_labels=self.labels).sample
        cond, null = out[:, :4].chunk(2, 0)
        return null + self.guidance * (cond - null)

    def step(self, factored):
        eps = self.predict(factored)
        a, b, c, d = self.coeff.index_select(0, self.idx)[0].unbind()
        self.z.copy_(c * ((self.z - b * eps) / a) + d * eps)
        self.idx.add_(1)

    def decode(self):
        self.image.copy_(self.vae.decode(self.z / self.vae.config.scaling_factor).sample)

    def reference(self):
        self.reset()
        for i, t in enumerate(self.scheduler.timesteps):
            self.idx.fill_(i)
            eps = self.predict(False)
            self.z.copy_(self.scheduler.step(eps, t, self.z).prev_sample)
        self.decode()
        return self.image.clone()

    def capture(self, factored, keep_graph=False):
        start = self.prepare if factored else self.reset
        step = lambda: self.step(factored)
        for _ in range(3):
            start()
            step()
            self.decode()
        graphs = []
        for body in (start, step, self.decode):
            graph = torch.cuda.CUDAGraph(keep_graph=keep_graph)
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                body()
            graphs.append(graph)
        return graphs


class Program:
    def __init__(self, lib, graphs, steps):
        self.graphs = graphs
        self.args = [torch.cuda.current_stream().cuda_stream,
                     *(g.raw_cuda_graph_exec() for g in graphs), steps]
        self.fn = lib.flash_graph_loop
        self.fn.restype = ct.c_int
        self.fn.argtypes = [ct.c_void_p]*4 + [ct.c_int]*5 + [ct.c_char_p, ct.c_size_t]
        self.error = ct.create_string_buffer(512)

    def run(self, mode=2, depth=2, chunk=1, observer=0):
        if self.fn(*self.args, depth, mode, chunk, observer, self.error, len(self.error)):
            raise RuntimeError(self.error.value.decode())


def check(image, reference):
    image = image.float()
    ref = reference.float()
    if not torch.isfinite(image).all() or image.std() < 0.05:
        raise ValueError("invalid diffusion output")
    return dict(rmse=(image-ref).square().mean().sqrt().item(),
                cosine=F.cosine_similarity(image.flatten(), ref.flatten(), dim=0).item())


def save(tensor, path):
    from PIL import Image
    pixels = ((tensor[0].float() + 1) * 127.5).round().clamp(0, 255).byte()
    Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy()).save(path)


@torch.inference_mode()
def run(args):
    lib = ct.CDLL(str(args.lib.resolve()))
    model = DiT(args.model, args.steps, args.label, args.seed)
    args.out.mkdir(exist_ok=True, parents=True)
    reference = model.reference()
    torch.cuda.synchronize()
    save(reference, args.out / "reference.png")
    records = dict(model="facebook/DiT-XL-2-256", label=args.label, seed=args.seed, steps=args.steps,
                   cfg=model.guidance, dtype="bfloat16", scheduler="DDIM", torch=torch.__version__,
                   gpu=torch.cuda.get_device_name(), cases={})
    programs = {}
    for factored in (False, True):
        name = "factored" if factored else "original"
        program = Program(lib, model.capture(factored), args.steps)
        program.run()
        if model.idx.item() != args.steps:
            raise RuntimeError("incorrect number of denoising steps")
        metrics = check(model.image, reference)
        print(name, metrics, flush=True)
        save(model.image, args.out / (name + ".png"))
        records[name] = metrics
        programs[name] = program

    p = programs["factored"]
    trials = {
        "original_queued": (programs["original"], (0,)),
        "factored_queued": (p, (0,)),
        "direct_d1": (p, (1, 1)), "sender_d1": (p, (2, 1)),
        "direct_d2": (p, (1, 2)), "sender_d2": (p, (2, 2)),
        "sender_chunk": (p, (2, 2, min(5, args.steps))),
    }
    if args.observer_us:
        for kind, mode in [("direct", 1), ("sender", 2)]:
            for depth in (1, 2):
                trials[f"{kind}_d{depth}_observer"] = (p, (mode, depth, 1, args.observer_us))
    records["observer_us"] = args.observer_us
    records["warmup"], records["repeat"] = args.warmup, args.repeat
    keys = list(trials)
    seconds = {k: [] for k in keys}
    for r in range(-args.warmup, args.repeat):
        for k in keys:
            pg, params = trials[k]
            start = perf_counter()
            pg.run(*params)
            elapsed = perf_counter() - start
            if r >= 0:
                seconds[k].append(elapsed)
            if r == 0:
                if model.idx.item() != args.steps:
                    raise RuntimeError("missing steps")
                records["cases"][k] = check(model.image, reference)
        keys.append(keys.pop(0))
    for k, ts in seconds.items():
        records["cases"][k].update(seconds=ts, median_ms=1000*median(ts))
        print(k, round(1000*median(ts), 3), flush=True)
    (args.out / "results.json").write_text(json.dumps(records, indent=2)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--lib", type=Path, default=Path("build/stdexec/graph-loop.so"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--label", type=int, default=1, help="ImageNet class, default goldfish")
    ap.add_argument("--seed", type=int, default=33)
    ap.add_argument("--observer-us", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=11)
    opts = ap.parse_args()
    if not 1 <= opts.steps <= 1000 or not 0 <= opts.label < 1000 or min(opts.repeat, opts.warmup) < 1:
        ap.error("invalid step count, class or sample count")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(opts)
