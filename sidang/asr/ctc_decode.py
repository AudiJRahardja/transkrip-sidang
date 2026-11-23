"""Greedy CTC decoding with word timestamps (pure NumPy, works on any [T, V] log-prob matrix).

Greedy = take the most likely unit in every frame, merge repeats, drop blanks. Word times come from the
CTC "spikes": a word starts at the first frame of its first character and ends after the last frame of its
last character (× 40 ms per frame).
"""

from __future__ import annotations

import numpy as np

from ..models import Word


def greedy_path(log_probs: np.ndarray) -> np.ndarray:
    return np.asarray(log_probs).argmax(axis=-1)


def collapse(path: np.ndarray, blank: int = 0) -> list[int]:
    out, prev = [], None
    for p in path.tolist():
        if p != prev and p != blank:
            out.append(p)
        prev = p
    return out


def greedy_text(log_probs: np.ndarray, vocab: list[str], blank: int = 0) -> str:
    text = "".join(vocab[i] for i in collapse(greedy_path(log_probs), blank))
    return " ".join(text.split())


def greedy_words(log_probs: np.ndarray, vocab: list[str], space_id: int, frame_s: float, offset: float = 0.0,
                 blank: int = 0) -> list[Word]:
    """Words with start/end time (seconds, + offset) and a confidence (mean max-probability of its chars)."""
    lp = np.asarray(log_probs)
    path = lp.argmax(axis=-1)
    best = lp.max(axis=-1)
    words: list[Word] = []
    chars: list[str] = []
    first = last = -1
    scores: list[float] = []

    def close():
        if chars:
            words.append(Word(offset + first * frame_s, offset + (last + 1) * frame_s, "".join(chars),
                              float(np.exp(np.mean(scores)))))

    prev = blank
    for t, p in enumerate(path.tolist()):
        if p == blank:
            prev = p
            continue
        if p == space_id:
            if p != prev:
                close()
                chars, scores = [], []
            prev = p
            continue
        if p != prev:                      # a new character (repeats of the same char are one emission)
            if not chars:
                first = t
            chars.append(vocab[p])
            scores.append(float(best[t]))
        last = t
        prev = p
    close()
    return words
