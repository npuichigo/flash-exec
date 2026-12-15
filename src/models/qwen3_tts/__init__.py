"""Streaming speech with Qwen3-TTS CustomVoice."""

import json
from pathlib import Path

from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers

from .runtime import Batcher, Session

CHECKPOINT = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
REVISION = "85e237c12c027371202489a0ec509ded67b5e4b5"


class Prompt:
    """Encode plain text and the full-text CustomVoice control sequence."""

    def __init__(self, path):
        config = json.loads((path / "config.json").read_text())
        if (
            config.get("model_type"),
            config.get("tts_model_size"),
            config.get("tts_model_type"),
            config.get("tokenizer_type"),
        ) != ("qwen3_tts", "0b6", "custom_voice", "qwen3_tts_tokenizer_12hz"):
            raise ValueError(f"expected {CHECKPOINT}")
        talker = config["talker_config"]
        self.voices = talker["spk_id"]
        self.languages = talker["codec_language_id"]
        self.dialects = talker["spk_is_dialect"]
        bpe = models.BPE.from_file(str(path / "vocab.json"), str(path / "merges.txt"))
        self.tokenizer = Tokenizer(bpe)
        self.tokenizer.normalizer = normalizers.NFC()
        # Qwen2 byte-level BPE. User text cannot inject control tokens.
        split = Regex(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )
        self.tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(split, behavior="isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )

    def __call__(self, text, voice, language):
        if not text.strip():
            raise ValueError("empty speech prompt")
        voice, language = voice.lower(), language.lower()
        if voice not in self.voices:
            raise ValueError(f"unknown voice {voice!r}")
        if language in ("auto", "chinese") and self.dialects[voice]:
            language = self.dialects[voice]
        if language == "auto":
            control = [2155, 2156, 2157]
        elif language in self.languages:
            control = [2154, 2156, self.languages[language], 2157]
        else:
            raise ValueError(f"unknown language {language!r}")
        control.append(self.voices[voice])
        tokens = self.tokenizer.encode(text).ids
        words = (
            [151644, 77091, 198]
            + [151671] * len(control)
            + [151672]
            + tokens
            + [151673, 151671]
        )
        codes = control + [2148] * (len(tokens) + 2) + [2149]
        return words, codes


class Model:
    """Load one local snapshot, or download the pinned public revision."""

    def __init__(self, path=None, *, device=0, backend="torch"):
        if backend == "torch":
            from .torch_backend import TorchModel as Backend
        elif backend == "cuda":
            from .cuda_backend import CudaModel as Backend
        else:
            raise ValueError("backend must be torch or cuda")

        if path is None:
            from huggingface_hub import snapshot_download

            path = snapshot_download(CHECKPOINT, revision=REVISION)
        path = Path(path)
        self.prompt = Prompt(path)
        self.backend = Backend(path, device)

    def capture(self, *, capacity=96, limit=256, first=1, chunk=4, sample=True):
        """Capture a reusable session for one request at a time."""
        return Session(self, capacity, limit, first, chunk, sample)

    def batcher(self, max_batch=8, *, max_pending=128, trace=None, **settings):
        """Capture a reusable service. Enter it before submitting online requests."""
        return Batcher(self, max_batch, max_pending, trace, **settings)


__all__ = ["CHECKPOINT", "REVISION", "Batcher", "Model", "Session"]
