"""Fixed-address Thinker and Talker graphs on one GPU."""

import torch
from transformers import StaticCache


def capture(fn, reset=None, *, keep=False):
    # Warm up attention, allocators and library workspaces on the replay stream.
    for _ in range(2):
        if reset is not None:
            reset()
        fn()
    graph = torch.cuda.CUDAGraph(keep_graph=keep)
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        fn()
    return graph


def encode(thinker, inputs):
    ids = inputs.input_ids
    lengths = inputs.feature_attention_mask.sum(-1) if "input_features" in inputs else None
    positions, _ = thinker.get_rope_index(
        ids, inputs.get("image_grid_thw"), None, inputs.attention_mask, False, lengths, None
    )
    text_only = thinker.get_input_embeddings()(ids)
    embeddings = text_only.clone()

    def insert(mask, values):
        if mask.sum().item() != values.shape[0]:
            raise ValueError("media features do not match prompt placeholders")
        embeddings.masked_scatter_(mask[..., None], values)
        text_only.masked_fill_(mask[..., None], 0)

    # The Talker receives final hidden states plus text embeddings.
    # The encoded media belongs in the Thinker's input only.
    if "input_features" in inputs:
        audio = thinker.get_audio_features(
            inputs.input_features, feature_attention_mask=inputs.feature_attention_mask
        )
        insert(ids == thinker.config.audio_token_index, audio)
    if "pixel_values" in inputs:
        image = thinker.get_image_features(inputs.pixel_values, inputs.image_grid_thw)
        insert(ids == thinker.config.image_token_index, image)
    return positions, embeddings, text_only


def sample(logits, seen, bos, draws):
    # Talker defaults. Apply the repetition penalty once per distinct
    # code, then temperature, top-k and nucleus filtering.
    penalty = torch.where(logits < 0, logits * 1.05, logits / 1.05)
    scores = torch.where(seen, penalty, logits)
    scores[:, bos] = -torch.inf
    top, ids = torch.topk(scores / 0.9, 40)
    p = top.softmax(-1)
    p = p.masked_fill(p.cumsum(-1) - p >= 0.8, 0)
    cdf = p.cumsum(-1)
    cutoff = draws * cdf[:, -1]
    choice = (cdf < cutoff[:, None]).sum(dim=1, keepdim=True).clamp(max=39)
    return ids.gather(1, choice)


class Decoder:
    def __init__(self, model, length, limit):
        self.model = model
        self.length = length
        self.indices = torch.arange(length + limit, device=model.device)
        self.positions = self.indices.new_zeros((3, 1, length))
        self.next_pos = self.indices.new_zeros((3, 1, 1))
        self.first = self.indices.new_zeros(1)
        self.cache = StaticCache(config=model.config, max_cache_len=self.indices.numel())
        self.index = self.indices.new_zeros(1)
        self.token = self.indices.new_zeros(1, 1)
        self.host = torch.empty_like(self.token, device="cpu", pin_memory=True)

    def set_positions(self, positions):
        # Left padding keeps the end of every prompt in the same graph row.
        skip = self.length - positions.size(-1)
        self.first.fill_(skip)
        self.positions.zero_()
        self.positions[:, :, skip:].copy_(positions)
        self.next_pos.copy_(positions[:, :, -1:] + 1)

    def forward(self, embeddings, prefill):
        # Cache positions count tokens. The rotary positions also account
        # for the image grid and audio, so keep the two coordinate systems.
        rows = self.indices[: self.length] if prefill else self.index + self.length
        positions = self.positions if prefill else self.next_pos + self.index
        valid = (self.indices[None, :] <= rows[:, None]) & (self.indices >= self.first)
        result = self.model(
            inputs_embeds=embeddings,
            attention_mask={"full_attention": valid[None, None]},
            position_ids=positions,
            past_key_values=self.cache,
            cache_position=rows,
            use_cache=True,
        )
        return result.last_hidden_state

    def capture(self):
        # The step reads the state produced by prefill. Replaying prefill
        # resets the cursor and makes stale entries in the cache invisible.
        self.prefill = capture(lambda: self.run(True))
        self.step = capture(lambda: self.run(False), self.prefill.replay)


class Thinker(Decoder):
    def __init__(self, model, capacity, text_limit, code_limit, speaker):
        thinker = model.thinker
        super().__init__(thinker.model, capacity, text_limit)
        self.embed = thinker.get_input_embeddings()
        self.head = thinker.lm_head
        self.inputs = self.embed.weight.new_empty((1, capacity, self.embed.embedding_dim))
        self.text_only = torch.empty_like(self.inputs)
        self.prefix = torch.empty_like(self.inputs)
        self.bos = self.embed(self.token.new_tensor([[speaker["bos_token"]]]))
        self.eos = self.embed(self.token.new_tensor([[model.talker.text_eos_token]]))
        self.pad = self.embed(self.token.new_tensor([[model.talker.text_pad_token]]))
        self.features = self.pad.expand(1, max(text_limit, code_limit) + 1, -1).clone()

    def prepare(self, thinker, inputs):
        ids = inputs.input_ids
        positions, embeddings, text_only = encode(thinker, inputs)
        self.set_positions(positions)
        self.inputs.zero_()[:, -ids.size(1) :].copy_(embeddings)
        self.text_only.zero_()[:, -ids.size(1) :].copy_(text_only)

    def run(self, prefill):
        if prefill:
            self.index.zero_()
            self.features.copy_(self.pad)
            hidden = self.forward(self.inputs, True)
            self.prefix.copy_(hidden + self.text_only)
        else:
            x = self.embed(self.token)
            hidden = self.forward(x, False)
            self.features.index_copy_(1, self.index, x + hidden)
            self.index.add_(1)
            # This provisional EOS becomes readable only when text closes.
            # Otherwise the next Thinker pass replaces it with a real row.
            self.features.index_copy_(1, self.index, self.eos)
        self.token.copy_(self.head(hidden[:, -1:]).argmax(-1))
        self.host.copy_(self.token, non_blocking=True)


class Talker(Decoder):
    def __init__(self, talker, thinker, limit, seed):
        super().__init__(talker.model, thinker.length + 2, limit)
        self.thinker = thinker
        self.embed = talker.get_input_embeddings()
        self.proj = talker.thinker_to_talker_proj
        self.head = talker.codec_head
        self.start = thinker.bos + self.embed(self.token.new_tensor([[talker.codec_pad_token]]))
        self.bos = self.embed(self.token.new_tensor([[talker.codec_bos_token]]))
        self.initial = (talker.codec_mask_token, talker.codec_pad_token, talker.codec_bos_token)
        self.seen = torch.zeros(
            (1, talker.config.vocab_size), device=self.indices.device, dtype=torch.bool
        )
        self.codes = self.indices.new_zeros(limit)
        # One uniform variate per step makes the serial and overlapped
        # schedules draw from the same sequence regardless of replay order.
        rng = torch.Generator(device=self.indices.device).manual_seed(seed)
        self.draws = torch.rand(limit, device=self.indices.device, generator=rng)

    def prepare(self):
        self.first.copy_(self.thinker.first)
        self.positions[:, :, :-2].copy_(self.thinker.positions)
        self.positions[:, :, -2:-1].copy_(self.thinker.next_pos)
        self.positions[:, :, -1:].copy_(self.thinker.next_pos + 1)
        self.next_pos.copy_(self.thinker.next_pos + 2)

    def run(self, prefill):
        if prefill:
            self.index.zero_()
            self.seen.zero_()
            for code in self.initial:
                self.seen[:, code] = True
            first = self.thinker.features[:, :1] + self.bos
            x = torch.cat((self.thinker.prefix, self.start, first), dim=1)
        else:
            self.index.add_(1)
            x = self.embed(self.token) + self.thinker.features.index_select(1, self.index)
        hidden = self.forward(self.proj(x), prefill)
        draws = self.draws.index_select(0, self.index)
        logits = self.head(hidden[:, -1]).float()
        self.token.copy_(sample(logits, self.seen, self.initial[-1], draws))
        self.seen.scatter_(1, self.token, True)
        self.codes.index_copy_(0, self.index, self.token.flatten())
        self.host.copy_(self.token, non_blocking=True)
