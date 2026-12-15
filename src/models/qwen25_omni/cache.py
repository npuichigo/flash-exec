"""Gather ready lanes into a decoder batch without moving other requests' KV state."""

import torch

from .decoder import sample
from .torch_graph import upstream


class SlotCache:
    """Implement the attention cache update used by the two decoder stacks."""

    def __init__(self, model, slots, length, limit):
        config = model.config
        dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        shape = (
            config.num_hidden_layers,
            slots,
            length + limit,
            config.num_key_value_heads,
            dim,
        )
        self.keys = torch.zeros(shape, device=model.device, dtype=model.dtype)
        self.values = torch.zeros_like(self.keys)

    def update(self, key_states, value_states, layer_idx, cache_kwargs):
        keys, values = self.keys[layer_idx], self.values[layer_idx]
        if self.prefill:
            # All prompts end at the same column. Store once and attend
            # directly to the dense prefix, without gathering unused rows.
            length = key_states.size(2)
            keys[:, :length].index_copy_(0, self.slots, key_states.transpose(1, 2))
            values[:, :length].index_copy_(0, self.slots, value_states.transpose(1, 2))
            return key_states, value_states
        keys[self.slots, self.rows] = key_states[:, :, 0]
        values[self.slots, self.rows] = value_states[:, :, 0]
        return (
            keys.index_select(0, self.slots).transpose(1, 2),
            values.index_select(0, self.slots).transpose(1, 2),
        )


class Decoder:
    def __init__(self, model, slots, length, limit):
        self.model = model
        self.length = length
        self.decode = None
        self.cache = SlotCache(model, slots, length, limit)
        self.indices = torch.arange(length + limit, device=model.device)
        self.positions = self.indices.new_zeros((3, slots, length))
        self.first = self.indices.new_zeros(slots)
        self.token = self.indices.new_zeros(slots)

    def forward(self, x, slots, step=None):
        # A step number addresses generated tokens. A cache column also
        # includes the prefix. RoPE uses the prompt's own media positions.
        self.cache.slots = slots
        self.cache.prefill = step is None
        if step is None:
            indices = self.indices[: self.length]
            rows = indices[None]
            positions = self.positions.index_select(1, slots)
        else:
            indices = self.indices
            self.cache.rows = self.length + step - 1
            rows = self.cache.rows[:, None]
            positions = self.positions[:, slots, -1:] + step[None, :, None]
            if self.decode is not None:
                return self.decode(x, slots, self.cache.rows, self.first, positions)
        valid = (indices <= rows[:, :, None]) & (indices >= self.first[slots, None, None])
        result = self.model(
            inputs_embeds=x,
            attention_mask={"full_attention": valid[:, None]},
            position_ids=positions,
            past_key_values=self.cache,
            cache_position=rows[0],
            use_cache=True,
        )
        return result.last_hidden_state

    def publish(self, slots, token):
        self.token.index_copy_(0, slots, token)
        return token


class Thinker(Decoder):
    def __init__(self, model, slots, capacity, text_limit, code_limit, speaker):
        thinker = model.thinker
        super().__init__(thinker.model, slots, capacity, text_limit)
        self.embed = thinker.get_input_embeddings()
        self.head = thinker.lm_head
        self.inputs = self.embed.weight.new_zeros((slots, capacity, self.embed.embedding_dim))
        self.text_only = torch.zeros_like(self.inputs)
        self.prefix = torch.zeros_like(self.inputs)
        self.bos = self.embed(self.token.new_tensor([[speaker["bos_token"]]]))
        self.eos = self.embed(self.token.new_tensor([model.talker.text_eos_token]))
        self.pad = self.embed(self.token.new_tensor([[model.talker.text_pad_token]]))
        self.features = self.pad.expand(slots, max(text_limit, code_limit) + 1, -1).clone()

    def prepare(self, slots, lengths, positions, embeddings, text_only):
        self.first.index_copy_(0, slots, self.length - lengths)
        self.positions.index_copy_(1, slots, positions)
        self.inputs.index_copy_(0, slots, embeddings)
        self.text_only.index_copy_(0, slots, text_only)
        self.features.index_copy_(
            0, slots, self.pad.expand(len(slots), self.features.size(1), -1)
        )

    def prompt(self, begin, end, slots):
        hidden = self.forward(self.inputs.index_select(0, slots), slots)
        self.prefix.index_copy_(0, slots, hidden + self.text_only.index_select(0, slots))
        return self.publish(slots, self.head(hidden[:, -1]).argmax(-1))

    def step(self, begin, end, slots):
        step = begin.clamp_min(1)  # The graph can have private padding lanes.
        x = self.embed(self.token[slots, None])
        hidden = self.forward(x, slots, step)
        self.features[slots, step - 1] = x[:, 0] + hidden[:, 0]
        # The Talker reads this provisional EOS only if the Thinker closes.
        self.features[slots, step] = self.eos.expand(len(slots), -1)
        return self.publish(slots, self.head(hidden[:, 0]).argmax(-1))


class Talker(Decoder):
    def __init__(self, talker, thinker, slots, limit, seed):
        super().__init__(talker.model, slots, thinker.length + 2, limit)
        self.thinker = thinker
        self.embed = talker.get_input_embeddings()
        self.proj = talker.thinker_to_talker_proj
        self.head = talker.codec_head
        self.start = thinker.bos + self.embed(self.token.new_tensor([[talker.codec_pad_token]]))
        self.bos_id = talker.codec_bos_token
        self.bos = self.embed(self.token.new_tensor([[self.bos_id]]))
        self.initial = torch.zeros(
            1, talker.config.vocab_size, device=self.token.device, dtype=torch.bool
        )
        for code in (talker.codec_mask_token, talker.codec_pad_token, self.bos_id):
            self.initial[:, code] = True
        self.seen = self.initial.expand(slots, -1).clone()
        self.codes = self.token.new_zeros((slots, limit))
        rng = torch.Generator(device=self.token.device).manual_seed(seed)
        self.draws = torch.rand(limit, device=self.token.device, generator=rng)

    def prepare(self, slots, positions):
        self.first.index_copy_(0, slots, self.thinker.first.index_select(0, slots))
        last = positions[:, :, -1:]
        self.positions.index_copy_(1, slots, torch.cat((positions, last + 1, last + 2), dim=-1))

    def predict(self, hidden, slots, index, seen):
        logits = self.head(hidden[:, -1]).float()
        token = sample(logits, seen, self.bos_id, self.draws.index_select(0, index))
        seen.scatter_(1, token, True)
        self.seen.index_copy_(0, slots, seen)
        self.codes[slots, index] = token[:, 0]
        return self.publish(slots, token[:, 0])

    def prompt(self, begin, end, slots):
        source = upstream(slots, self.thinker.features)
        first = self.thinker.features[source, :1] + self.bos
        prefix = self.thinker.prefix.index_select(0, source)
        x = torch.cat((prefix, self.start.expand(len(slots), -1, -1), first), dim=1)
        hidden = self.forward(self.proj(x), slots)
        return self.predict(hidden, slots, begin, self.initial.expand(len(slots), -1).clone())

    def step(self, begin, end, slots):
        step = begin.clamp_min(1)
        # Read only the published feature, never a row still being written.
        source = upstream(slots, self.thinker.features)
        x = self.embed(self.token[slots]) + self.thinker.features[source, step]
        hidden = self.forward(self.proj(x[:, None]), slots, step)
        return self.predict(hidden, slots, step, self.seen.index_select(0, slots))
