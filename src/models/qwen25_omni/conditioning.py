"""Factor the Qwen2.5-Omni flow network by how often each input changes."""

import torch
import torch.nn.functional as F


class Velocity:
    def __init__(self, dit, time, speaker, state):
        self.dit = dit
        batch, frames, mel = state.shape
        # The first half is conditioned. The second supplies the
        # unconditioned output for the corresponding row in the first.
        proj = dit.input_embed.proj
        self.base = state.new_empty(2 * batch, frames, proj.out_features)
        cond = speaker["cond"].to(state).unsqueeze(1).expand(batch, frames, -1)
        self.speaker = torch.cat((cond, torch.zeros_like(cond)))
        reference = speaker["ref_mel"].to(state)
        voice = dit.input_embed.spk_encoder(torch.cat((reference, torch.zeros_like(reference))))
        self.voice = voice.repeat_interleave(batch, dim=0)[:, None].expand(-1, frames, -1)
        self.mel_weight = proj.weight[:, :mel].contiguous()
        self.context_weight = proj.weight[:, mel:].contiguous()

        # Positions and the attention region of each block depend only on width.
        self.positions = dit.rotary_embed(self.base)
        self.split = getattr(dit, "split_blocks", None)
        if self.split is None:
            delta = dit._create_block_diff(self.base)
            regions = [
                (b.look_backward_block, b.look_ahead_block) for b in dit.transformer_blocks
            ]
            masks = {(lo, hi): (delta >= -lo) & (delta <= hi) for lo, hi in set(regions)}
            self.masks = [masks[key] for key in regions]

        # The RK4 3/8 time grid is fixed. Gather all layer modulation
        # parameters for an evaluation with one device index.
        start, end = time[:-1], time[1:]
        dt = end - start
        grid = torch.stack((start, start + dt / 3, start + dt * (2 / 3), end), dim=-1)
        activation = F.silu(dit.time_embed(grid.flatten()))
        rows = [block.attn_norm.linear(activation) for block in dit.transformer_blocks]
        rows.append(dit.norm_out.linear(activation))
        self.modulation = torch.cat(rows, dim=-1)

    def begin(self, codes):
        # Project the constant part of the input once per window. Only
        # the noisy mel channels change over the 36 velocity evaluations.
        emb = self.dit.text_embed(codes)
        null = self.dit.text_embed(codes, drop_code=True)
        features = torch.cat((self.voice, torch.cat((emb, null)), self.speaker), dim=-1)
        fixed = F.linear(features, self.context_weight, self.dit.input_embed.proj.bias)
        self.base.copy_(fixed)

    def __call__(self, index, x):
        mel = F.linear(x, self.mel_weight)
        h = (self.base.view(2, *mel.shape) + mel).flatten(0, 1)
        params = self.modulation.index_select(0, index).view(-1, 1, 1, h.shape[-1])
        if self.split is None:
            h = self._blocks(h, params)
        else:
            h = self.split(self.dit.transformer_blocks, h, params, self.positions)
        scale, shift = params[-2:]
        h = self.dit.norm_out.norm(h) * (1 + scale) + shift
        conditioned, plain = self.dit.proj_out(h).chunk(2)
        return conditioned + 0.5 * (conditioned - plain)

    def _blocks(self, h, params):
        for i, block in enumerate(self.dit.transformer_blocks):
            shift, scale, gate, ff_shift, ff_scale, ff_gate = params[i * 6 : i * 6 + 6].unbind(
                0
            )
            norm = block.attn_norm.norm(h) * (1 + scale) + shift
            attn = block.attn(
                norm, position_embeddings=self.positions, attention_mask=self.masks[i]
            )
            h = h + gate * attn
            norm = block.ff_norm(h) * (1 + ff_scale) + ff_shift
            h = h + ff_gate * block.ff(norm)
        return h
