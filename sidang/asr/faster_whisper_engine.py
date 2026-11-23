"""Whisper through faster-whisper (CTranslate2). Install with: pip install faster-whisper"""

from __future__ import annotations

import numpy as np

from ..models import Word


class FasterWhisperEngine:
    def __init__(self, model: str = "large-v3-turbo", device: str = "auto", compute_type: str = "auto",
                 language: str = "id", beam_size: int = 5, hotwords: str | None = None):
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("Install the speech model backend: pip install faster-whisper") from exc

        if device == "auto":
            try:
                import ctranslate2
                device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
            except Exception:
                device = "cpu"
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"

        self.model = WhisperModel(model, device=device, compute_type=compute_type)
        self.language = language
        self.beam_size = beam_size
        self.hotwords = hotwords
        self.device = device

    def transcribe(self, audio: np.ndarray, offset: float = 0.0, prompt: str | None = None) -> list[Word]:
        segments, _info = self.model.transcribe(
            audio.astype(np.float32),
            language=self.language,
            beam_size=self.beam_size,
            word_timestamps=True,
            condition_on_previous_text=False,  # avoids repeated-text loops
            initial_prompt=prompt,
            hotwords=self.hotwords,
            vad_filter=False,                  # we already run our own VAD
        )
        words: list[Word] = []
        for seg in segments:
            for w in seg.words or []:
                text = w.word.strip()
                if text:
                    words.append(Word(offset + w.start, offset + w.end, text, float(w.probability)))
        return words
