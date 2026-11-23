"""Speech-to-text with our own Conformer-CTC acoustic model.

Implements the `ASREngine` interface used by the live pipeline:

    engine = CTCEngine.from_checkpoint("checkpoints/asr/best.pt")
    words = engine.transcribe(audio_16k_float32, offset=12.0)     # -> [Word(start, end, text, prob)]

Decoding: greedy (Phase 11). The prefix beam search with our n-gram LM and hotwords plugs in here in
Phase 12 (`settings.asr.decoder = "beam"`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..models import Word
from .ctc_decode import greedy_words


def pick_device(device: str = "auto") -> str:
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def load_checkpoint(path: str | Path, device: str = "cpu"):
    """Returns (model in eval mode, tokenizer, checkpoint dict without weights)."""
    import torch

    from ..features.tokenizer import CharTokenizer
    from ..models.conformer import build_model

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No acoustic-model checkpoint at {path}. Train one first: "
                                f"python train/asr.py --config config/models/asr_small.toml")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_config"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    tok = CharTokenizer.from_dict(ckpt["tokenizer"])
    meta = {k: v for k, v in ckpt.items() if k not in ("model", "optimizer", "scaler")}
    return model, tok, meta


class CTCEngine:
    def __init__(self, model, tokenizer, device: str = "cpu", decoder: str = "greedy"):
        if decoder != "greedy":
            raise ValueError(f"decoder '{decoder}' is not available yet (beam search arrives in Phase 12)")
        self.model = model
        self.tok = tokenizer
        self.device = device
        self.decoder = decoder
        self.frame_s = model.frame_shift

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "auto", decoder: str = "greedy") -> CTCEngine:
        device = pick_device(device)
        model, tok, _ = load_checkpoint(path, device)
        return cls(model, tok, device, decoder)

    @classmethod
    def from_settings(cls, settings) -> CTCEngine:
        cfg = settings.asr
        return cls.from_checkpoint(cfg.checkpoint, cfg.device, cfg.decoder)

    def log_probs(self, audio: np.ndarray) -> np.ndarray:
        """[T, V] log-probabilities, one frame per 40 ms."""
        import torch

        x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None].to(self.device)
        lengths = torch.tensor([x.shape[1]], device=self.device)
        with torch.inference_mode():
            lp, olen = self.model(x, lengths)
        return lp[0, : int(olen[0])].float().cpu().numpy()

    def transcribe(self, audio: np.ndarray, offset: float = 0.0, prompt: str | None = None) -> list[Word]:
        if len(audio) < 1600:          # < 0.1 s: nothing to recognize
            return []
        lp = self.log_probs(audio)
        return greedy_words(lp, self.tok.vocab, self.tok.space_id, self.frame_s, offset, self.tok.blank_id)
