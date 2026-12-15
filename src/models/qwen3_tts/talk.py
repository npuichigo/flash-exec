"""Fixed-address BF16 Talker and residual codebook predictor."""

import torch
import torch.nn.functional as F


def capture(fn, reset=None):
    for _ in range(2):
        if reset is not None:
            reset()
        fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        fn()
    return g


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def norm(x, weight):
    return F.rms_norm(x, (weight.numel(),), weight, 1e-6)


class Stack:
    def __init__(self, model, length):
        self.weights = []
        self.keys = []
        self.values = []
        self.steps = torch.arange(length, device=model.device)
        inv = 1 / (
            1000000 ** (torch.arange(0, 128, 2, device=model.device).float() / 128)
        )
        freq = torch.outer(self.steps.float(), inv).repeat(1, 2).unsqueeze(1)
        self.cos = freq.cos().bfloat16()
        self.sin = freq.sin().bfloat16()
        self.final = model.norm.weight
        for layer in model.layers:
            a, m = layer.self_attn, layer.mlp
            self.weights.append(
                (
                    layer.input_layernorm.weight,
                    torch.cat([p.weight for p in (a.q_proj, a.k_proj, a.v_proj)]),
                    a.q_norm.weight,
                    a.k_norm.weight,
                    a.o_proj.weight,
                    layer.post_attention_layernorm.weight,
                    torch.cat([m.gate_proj.weight, m.up_proj.weight]),
                    m.down_proj.weight,
                )
            )
            self.keys.append(self.final.new_zeros(length, 8, 128))
            self.values.append(self.final.new_zeros(length, 8, 128))

    def run(self, x, rows, skip=None, end=None):
        pos = rows if skip is None else (rows - skip).clamp_min(0)
        cos = self.cos.index_select(0, pos)
        sin = self.sin.index_select(0, pos)
        mask = None
        if skip is not None:
            mask = ((self.steps >= skip) & (self.steps <= rows[:, None]))[None, None]
        length = x.shape[0]
        for weights, keys, values in zip(self.weights, self.keys, self.values):
            pre, qkv, qn, kn, out, post, gate, down = weights
            h = F.linear(norm(x, pre), qkv).view(length, 32, 128)
            q, k, v = h.split((16, 8, 8), dim=1)
            q = rotate(norm(q, qn), cos, sin)
            keys.index_copy_(0, rows, rotate(norm(k, kn), cos, sin))
            values.index_copy_(0, rows, v)
            y = F.scaled_dot_product_attention(
                q.transpose(0, 1)[None],
                keys[:end].transpose(0, 1)[None],
                values[:end].transpose(0, 1)[None],
                attn_mask=mask,
                is_causal=skip is None and length > 1,
                enable_gqa=True,
            )
            x = x + F.linear(y[0].transpose(0, 1).reshape(length, -1), out)
            g, u = F.linear(norm(x, post), gate).chunk(2, -1)
            x = x + F.linear(F.silu(g) * u, down)
        return norm(x[-1:], self.final)


class Talker:
    def __init__(self, model, capacity, limit, sample):
        self.main = Stack(model.model, capacity + limit)
        self.sub = Stack(model.code_predictor.model, 16)
        self.text = model.get_text_embeddings()
        self.proj = model.text_projection
        self.emb = model.get_input_embeddings()
        self.head = model.codec_head
        self.heads = model.code_predictor.lm_head
        self.embs = model.code_predictor.get_input_embeddings()
        self.capacity = capacity
        self.sample = sample
        self.index = self.main.steps.new_zeros(1)
        self.skip = self.index.clone()
        self.inputs = self.main.final.new_zeros(capacity, 1024)
        self.pad = self.proj(self.text(self.index.new_tensor([151671])))
        self.hidden = self.pad.clone()
        self.token = self.index.clone()
        self.seen = torch.zeros(3072, device=model.device, dtype=torch.bool)
        self.codes = self.index.new_zeros(limit, 16)
        self.host = torch.empty_like(self.token, pin_memory=True, device="cpu")
        self.draws = torch.zeros(
            (limit + 1, 16), device=model.device, dtype=torch.float32
        )

    def prepare(self, words, code, draws):
        if self.sample:
            self.draws.copy_(torch.from_numpy(draws))
        pos = self.capacity - len(words)
        self.skip.fill_(pos)
        self.inputs.zero_()
        x = self.proj(self.text(self.index.new_tensor(words)))
        x[3:] += self.emb(self.index.new_tensor(code))
        self.inputs[pos:].copy_(x)

    def choose(self, scores, j):
        if not self.sample:
            return scores.argmax(-1)
        top, ids = scores.topk(50)
        cdf = (top / 0.9).softmax(-1).cumsum(-1)
        draw = self.draws.index_select(0, self.index)[:, j]
        return ids.take_along_dim(
            (cdf < draw).sum(-1, True).clamp(max=49), -1
        ).flatten()

    def predict(self, x, rows):
        self.hidden.copy_(self.main.run(x, rows, self.skip))
        logits = self.head(self.hidden).float()
        penalty = torch.where(logits < 0, logits * 1.05, logits / 1.05)
        logits = torch.where(self.seen, penalty, logits)
        logits[:, 2048:2150] = -torch.inf
        logits[:, 2151:] = -torch.inf
        logits[:, 2150].masked_fill_(self.index < 2, -torch.inf)
        self.token.copy_(self.choose(logits, 0))
        self.seen.scatter_(0, self.token, True)
        self.host.copy_(self.token, non_blocking=True)

    def prefill(self):
        self.seen.zero_()
        self.index.zero_()
        self.predict(self.inputs, self.main.steps[: self.capacity])

    def step(self):
        first = self.emb(self.token)
        x = torch.cat((self.hidden, first))
        ids = [self.token]
        embeddings = [first]
        for j in range(15):
            rows = self.sub.steps[(j + 1 if j else 0) : j + 2]
            h = self.sub.run(x, rows, end=j + 2)
            code = self.choose(self.heads[j](h).float(), j + 1)
            x = self.embs[j](code)
            ids.append(code)
            embeddings.append(x)
        self.codes.index_copy_(0, self.index, torch.stack(ids, dim=1))
        x = torch.cat(embeddings).sum(0, True) + self.pad
        rows = self.index + self.capacity
        self.index.add_(1)
        self.predict(x, rows)

    def capture(self):
        self.begin = capture(self.prefill)
        self.next = capture(self.step, self.begin.replay)
