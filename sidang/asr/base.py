"""Common interface for speech-to-text engines."""

from __future__ import annotations

import re
from typing import Protocol

import numpy as np

from ..models import Word


class ASREngine(Protocol):
    def transcribe(self, audio: np.ndarray, offset: float = 0.0, prompt: str | None = None) -> list[Word]:
        """Transcribe 16 kHz mono audio. Word times are absolute (offset + time in audio)."""
        ...


_PUNCT = re.compile(r"[^\w]+", re.UNICODE)


def norm_token(text: str) -> str:
    """Compare words without case and punctuation ("Saksi," == "saksi")."""
    return _PUNCT.sub("", text.lower())


def words_to_text(words: list[Word]) -> str:
    text = " ".join(w.text.strip() for w in words if w.text.strip())
    return re.sub(r"\s+([,.?!;:])", r"\1", text)
