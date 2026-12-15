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
    def __init__(self, model, length, slots=1):
        self.weights = []
        self.keys = []
        self.values = []
        self.steps = torch.arange(length, device=model.device)
        inv = 1 / (1000000 ** (torch.arange(0, 128, 2, device=model.device).float() / 128))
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
            self.keys.append(self.final.new_zeros(slots, length, 8, 128))
            self.values.append(self.final.new_zeros(slots, length, 8, 128))

    def run(self, x, rows, skip=None, end=None, slots=None):
        if x.ndim == 2:
            x = x[None]
        lanes, length = x.shape[:2]
        pos = rows if skip is None else (rows - skip[:, None]).clamp_min(0)
        cos = self.cos.index_select(0, pos.flatten()).view(-1, length, 1, 128)
        sin = self.sin.index_select(0, pos.flatten()).view(-1, length, 1, 128)
        mask = None
        if skip is not None:
            valid = (self.steps >= skip[:, None, None]) & (
                self.steps <= rows.reshape(-1, length, 1)
            )
            mask = valid[:, None]
        for weights, keys, values in zip(self.weights, self.keys, self.values):
            pre, qkv, qn, kn, out, post, gate, down = weights
            h = F.linear(norm(x, pre), qkv).view(lanes, length, 32, 128)
            q, k, v = h.split((16, 8, 8), dim=2)
            q = rotate(norm(q, qn), cos, sin)
            k = rotate(norm(k, kn), cos, sin)
            if slots is None:
                # Single-session steps and the 16-token predictor always
                # use the same positions in each lane.
                keys[:lanes].index_copy_(1, rows, k)
                values[:lanes].index_copy_(1, rows, v)
                k, v = keys[:lanes, :end], values[:lanes, :end]
            else:
                keys[slots[:, None], rows] = k
                values[slots[:, None], rows] = v
                k, v = keys.index_select(0, slots), values.index_select(0, slots)
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=mask,
                is_causal=skip is None and length > 1,
                enable_gqa=True,
            )
            x = x + F.linear(y.transpose(1, 2).reshape(lanes, length, -1), out)
            g, u = F.linear(norm(x, post), gate).chunk(2, -1)
            x = x + F.linear(F.silu(g) * u, down)
        return norm(x[:, -1], self.final)


class Talker:
    def __init__(self, model, capacity, limit, sample, slots=1):
        self.main = Stack(model.model, capacity + limit, slots)
        self.sub = Stack(model.code_predictor.model, 16, slots)
        self.text = model.get_text_embeddings()
        self.proj = model.text_projection
        self.emb = model.get_input_embeddings()
        self.head = model.codec_head
        self.heads = model.code_predictor.lm_head
        self.embs = model.code_predictor.get_input_embeddings()
        self.capacity = capacity
        self.sample = sample
        self.index = self.main.steps.new_zeros(1)
        self.skip = self.index.new_zeros(slots)
        self.inputs = self.main.final.new_zeros(slots, capacity, 1024)
        self.pad = self.proj(self.text(self.index.new_tensor([151671])))
        self.hidden = self.pad.expand(slots, -1).clone()
        self.token = self.index.new_zeros(slots)
        self.seen = torch.zeros(slots, 3072, device=model.device, dtype=torch.bool)
        self.codes = self.index.new_zeros(slots, limit, 16)
        self.host = torch.empty_like(self.token, pin_memory=True, device="cpu")
        self.draws = torch.zeros(
            (slots, limit + 1, 16), device=model.device, dtype=torch.float32
        )

    def prepare(self, words, code, draws, slot=0):
        if self.sample:
            self.draws[slot].copy_(torch.from_numpy(draws))
        pos = self.capacity - len(words)
        self.skip[slot].fill_(pos)
        self.inputs[slot].zero_()
        x = self.proj(self.text(self.index.new_tensor(words)))
        x[3:] += self.emb(self.index.new_tensor(code))
        self.inputs[slot, pos:].copy_(x)

    def prepare_many(self, group):
        # The three text control tokens have no corresponding codec
        # embedding. Project all available prompts in one matrix multiply.
        ids, prompts = zip(*group)
        words, codes, draws = zip(*prompts)
        slots = self.index.new_tensor(ids)
        left = [self.capacity - len(w) for w in words]
        skip = self.index.new_tensor(left)
        text = self.index.new_tensor([[0] * n + w for n, w in zip(left, words)])
        speech = self.index.new_tensor([[0] * (n + 3) + c for n, c in zip(left, codes)])
        column = self.main.steps[: self.capacity]
        x = self.proj(self.text(text))
        code = self.emb(speech)
        x += code.masked_fill((column < skip[:, None] + 3)[..., None], 0)
        x.masked_fill_((column < skip[:, None])[..., None], 0)
        self.skip.index_copy_(0, slots, skip)
        self.inputs.index_copy_(0, slots, x)
        if self.sample:
            random = torch.stack([torch.from_numpy(d) for d in draws]).to(self.index.device)
            self.draws.index_copy_(0, slots, random)

    def choose(self, scores, draw):
        if not self.sample:
            return scores.argmax(-1)
        top, ids = scores.topk(50)
        cdf = (top / 0.9).softmax(-1).cumsum(-1)
        return ids.take_along_dim(
            (cdf < draw[:, None]).sum(-1, True).clamp(max=49), -1
        ).flatten()

    def predict(self, x, rows, slots, index):
        h = self.main.run(
            x,
            rows,
            self.skip.index_select(0, slots),
            slots=slots if self.token.numel() > 1 else None,
        )
        self.hidden.index_copy_(0, slots, h)
        logits = self.head(h).float()
        penalty = torch.where(logits < 0, logits * 1.05, logits / 1.05)
        logits = torch.where(self.seen.index_select(0, slots), penalty, logits)
        logits[:, 2048:2150] = -torch.inf
        logits[:, 2151:] = -torch.inf
        logits[:, 2150].masked_fill_(index < 2, -torch.inf)
        token = self.choose(logits, self.draws[slots, index, 0])
        self.token.index_copy_(0, slots, token)
        self.seen.view(-1).index_fill_(0, slots * self.seen.size(1) + token, True)
        return token

    def prompt(self, begin, end, slots):
        self.seen.index_fill_(0, slots, False)
        return self.predict(
            self.inputs.index_select(0, slots),
            self.main.steps[: self.capacity],
            slots,
            torch.zeros_like(begin),
        )

    def frame(self, begin, end, slots):
        # Decode step i produces frame i-1. Padding lanes use a private
        # slot and replay the first frame, so cannot overrun real state.
        index = begin.clamp_min(1)
        prev = index - 1
        first_id = self.token.index_select(0, slots)
        first = self.emb(first_id)
        x = torch.stack((self.hidden.index_select(0, slots), first), dim=1)
        ids = [first_id]
        embeddings = [first]
        draws = self.draws[slots, prev]
        for j in range(15):
            rows = self.sub.steps[(j + 1 if j else 0) : j + 2]
            h = self.sub.run(x, rows, end=j + 2)
            code = self.choose(self.heads[j](h).float(), draws[:, j + 1])
            word = self.embs[j](code)
            ids.append(code)
            embeddings.append(word)
            x = word[:, None]
        self.codes[slots, prev] = torch.stack(ids, dim=1)
        x = torch.stack(embeddings).sum(0) + self.pad
        rows = prev + self.capacity
        if self.token.numel() > 1:
            rows = rows[:, None]
        return self.predict(x[:, None], rows, slots, index)

    def capture(self):
        # Captured graph nodes borrow even the constant slot index.
        self.slot = torch.zeros_like(self.index)

        def prefill():
            self.index.zero_()
            self.host.copy_(self.prompt(self.index, None, self.slot), non_blocking=True)

        def step():
            self.index.add_(1)
            self.host.copy_(self.frame(self.index, None, self.slot), non_blocking=True)

        self.begin = capture(prefill)
        self.next = capture(step, self.begin.replay)
