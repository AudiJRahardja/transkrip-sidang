from __future__ import annotations

from pathlib import Path

import numpy as np

from ..models import Word
from .ctc_decode import greedy_words
from .decoder import BeamDecoder, Hotwords


def pick_device(device: str = "auto") -> str:
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def load_checkpoint(path: str | Path, device: str = "cpu"):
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
    def __init__(self, model, tokenizer, device: str = "cpu", decoder: str = "greedy", beam_size: int = 16,
                 lm=None, lm_weight: float = 0.5, word_bonus: float = 1.0, use_hotwords: bool = True,
                 hotword_bonus: float = 2.0, hotwords: str = "", oov_penalty: float = 10.0):
        if decoder not in ("greedy", "beam"):
            raise ValueError(f"unknown decoder '{decoder}': use greedy or beam")
        self.model = model
        self.tok = tokenizer
        self.device = device
        self.decoder = decoder
        self.frame_s = model.frame_shift
        self.beam = None
        if decoder == "beam":
            self.beam = BeamDecoder(tokenizer.vocab, tokenizer.blank_id, tokenizer.space_id, beam_size, lm,
                                    lm_weight, word_bonus, oov_penalty=oov_penalty)
            self.use_hotwords = use_hotwords
            self.hotword_bonus = hotword_bonus
            self.set_hotwords(hotwords)

    def set_hotwords(self, text: str = "") -> None:
        if self.beam is None:
            return
        self.beam._prefix.clear()
        if not self.use_hotwords:
            self.beam.hot = None
            return
        from ..text.glossary import HOTWORDS

        self.beam.hot = Hotwords.from_text(f"{HOTWORDS} {text}", self.hotword_bonus)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "auto", decoder: str = "greedy", **kw) -> CTCEngine:
        device = pick_device(device)
        model, tok, _ = load_checkpoint(path, device)
        return cls(model, tok, device, decoder, **kw)

    @classmethod
    def from_settings(cls, settings) -> CTCEngine:
        cfg = settings.asr
        kw = {}
        if cfg.decoder == "beam":
            lm = None
            lm_path = Path(str(cfg.get("lm_path") or ""))
            if str(lm_path) not in ("", "."):
                if lm_path.exists():
                    from ..lm.ngram import NGramLM

                    lm = NGramLM.load(lm_path)
                else:
                    import logging

                    logging.getLogger(__name__).warning(
                        "language model %s not found: beam search runs without it "
                        "(train one with: python train/lm.py)", lm_path)
            kw = dict(beam_size=int(cfg.get("beam_size", 16)), lm=lm, lm_weight=float(cfg.get("lm_weight", 0.5)),
                      word_bonus=float(cfg.get("word_bonus", 1.0)), use_hotwords=bool(cfg.get("use_hotwords", True)),
                      hotword_bonus=float(cfg.get("hotword_bonus", 2.0)), hotwords=str(cfg.get("hotwords", "")),
                      oov_penalty=float(cfg.get("oov_penalty", 10.0)))
        return cls.from_checkpoint(cfg.checkpoint, cfg.device, cfg.decoder, **kw)

    def log_probs(self, audio: np.ndarray) -> np.ndarray:
        import torch

        x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None].to(self.device)
        lengths = torch.tensor([x.shape[1]], device=self.device)
        with torch.inference_mode():
            lp, olen = self.model(x, lengths)
        return lp[0, : int(olen[0])].float().cpu().numpy()

    def transcribe(self, audio: np.ndarray, offset: float = 0.0, prompt: str | None = None) -> list[Word]:
        if len(audio) < 1600:
            return []
        lp = self.log_probs(audio)
        if self.beam is not None:
            return self.beam.words(lp, self.frame_s, offset)
        return greedy_words(lp, self.tok.vocab, self.tok.space_id, self.frame_s, offset, self.tok.blank_id)
