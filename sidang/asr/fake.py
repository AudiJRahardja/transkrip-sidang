"""A scripted engine that behaves like a streaming speech model, for tests and demos.

You give it the "true" words with their times. When asked to transcribe a buffer it returns
the words that fit inside that buffer, and it garbles the last word that is still being spoken,
like a real model guessing at a cut-off word. That lets us test LocalAgreement without a GPU.
"""

from __future__ import annotations

import numpy as np

from ..models import Word


class ScriptedEngine:
    def __init__(self, script: list[Word], sample_rate: int = 16000, unstable_s: float = 0.4):
        self.script = sorted(script, key=lambda w: w.start)
        self.sr = sample_rate
        self.unstable_s = unstable_s
        self.calls = 0

    @classmethod
    def from_turns(cls, turns: list[tuple[float, float, str]], **kw) -> "ScriptedEngine":
        """turns = [(start, end, "sentence ..."), ...]; words are spread evenly over each turn."""
        words: list[Word] = []
        for start, end, sentence in turns:
            tokens = sentence.split()
            step = (end - start) / max(1, len(tokens))
            for i, tok in enumerate(tokens):
                words.append(Word(start + i * step, start + (i + 1) * step, tok))
        return cls(words, **kw)

    def transcribe(self, audio: np.ndarray, offset: float = 0.0, prompt: str | None = None) -> list[Word]:
        self.calls += 1
        end = offset + len(audio) / self.sr
        out: list[Word] = []
        for w in self.script:
            if w.start < offset - 0.05 or w.start >= end:
                continue
            if w.end <= end:
                out.append(Word(w.start, w.end, w.text, 0.95))
            elif w.end - end < self.unstable_s + (w.end - w.start):
                # word is cut off: the model guesses only part of it
                cut = max(1, int(len(w.text) * (end - w.start) / (w.end - w.start)))
                out.append(Word(w.start, end, w.text[:cut], 0.4))
        return out
