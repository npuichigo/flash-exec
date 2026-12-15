"""Qwen2.5-Omni-3B, with native scheduling of borrowed CUDA graphs."""

import numpy as np
import torch
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

from .batch import Batcher
from .projection import PROJECTIONS, prepare_projections
from .runtime import Session
from .vocoder import ACTIVATIONS, prepare_vocoder

CHECKPOINT = "Qwen/Qwen2.5-Omni-3B"
REVISION = "f75b40e3da2003cdd6e1829b1f420ca70797c34e"
# Qwen2_5OmniProcessor checks this exact prompt for speech generation.
SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)


class Model:
    """Load the pinned checkpoint or a local snapshot. Weights are shared by sessions."""

    def __init__(
        self, path=None, device="cuda:0", *, dit_projection="fp32", vocoder_activation="torch"
    ):
        if dit_projection not in PROJECTIONS:
            raise ValueError(f"unknown DiT projection {dit_projection!r}")
        if vocoder_activation not in ACTIVATIONS:
            raise ValueError(f"unknown vocoder activation {vocoder_activation!r}")
        if path is None:
            from huggingface_hub import snapshot_download

            path = snapshot_download(CHECKPOINT, revision=REVISION)
        self.device = torch.device(device)
        self.processor = Qwen2_5OmniProcessor.from_pretrained(
            path, local_files_only=True, use_fast=True
        )
        self.module = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            path,
            device_map={"": str(self.device)},
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
            use_safetensors=True,
        ).eval()
        self.module.token2wav.float()
        if dit_projection == "split-bf16":
            with torch.cuda.device(self.device):
                prepare_projections(self.module.token2wav.code2wav_dit_model)
        if vocoder_activation == "cuda":
            with torch.cuda.device(self.device):
                prepare_vocoder(self.module.token2wav.code2wav_bigvgan_model)

    def prompt(self, text=None, *, image=None, audio=None):
        """Tokenize optional text, one RGB image and one mono 16 kHz audio array."""
        content = []
        if image is not None:
            content.append({"type": "image"})
        if audio is not None:
            audio = np.asarray(audio, dtype=np.float32)
            if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
                raise ValueError("expected a finite, nonempty mono audio array")
            content.append({"type": "audio"})
        if text:
            content.append({"type": "text", "text": text})
        if not content:
            raise ValueError("a prompt requires text, an image or audio")
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": content},
        ]
        prompt = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        inputs = self.processor(
            text=[prompt],
            images=[image] if image is not None else None,
            audio=[audio] if audio is not None else None,
            return_tensors="pt",
        )
        return inputs.to(self.device).to(torch.bfloat16)

    def capture(self, inputs, **settings):
        """Reserve one reusable session. Set capacity to fit later prompts."""
        return Session(self.module, inputs, **settings)

    def batcher(self, max_batch=4, *, max_pending=128, trace=None, **settings):
        """Capture shared stage graphs and return a service for online arrivals."""
        return Batcher(self.module, max_batch, max_pending, trace, **settings)

    def decode(self, ids):
        return self.processor.decode(ids, skip_special_tokens=True)
