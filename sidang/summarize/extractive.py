"""Extractive summary with TextRank: pick the sentences most similar to the rest of the hearing.

No model download, never invents text (it only selects real sentences).
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from .base import Sentence

STOPWORDS = set("""
yang dan di ke dari ini itu dengan untuk pada adalah dalam tidak akan sudah saya kami kita anda
saudara saudari ya baik apa apakah karena atau juga oleh sebagai bahwa ada telah tersebut para
mohon silakan terima kasih yang mulia hari pak bu bapak ibu tadi lagi masih bisa harus agar jadi
""".split())

_WORD = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in STOPWORDS and len(w) > 2]


def tfidf_matrix(docs: list[list[str]]) -> np.ndarray:
    vocab = {w: i for i, w in enumerate(sorted({w for d in docs for w in d}))}
    df = Counter(w for d in docs for w in set(d))
    n = len(docs)
    m = np.zeros((n, max(1, len(vocab))))
    for i, d in enumerate(docs):
        for w, c in Counter(d).items():
            m[i, vocab[w]] = (1 + math.log(c)) * math.log((1 + n) / (1 + df[w]) + 1)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


def textrank(sentences: list[Sentence], damping: float = 0.85, iters: int = 50) -> np.ndarray:
    if not sentences:
        return np.zeros(0)
    m = tfidf_matrix([tokenize(s.text) for s in sentences])
    sim = m @ m.T
    np.fill_diagonal(sim, 0)
    rows = sim.sum(axis=1, keepdims=True)
    trans = np.where(rows > 0, sim / np.where(rows == 0, 1, rows), 1 / len(sentences))
    score = np.ones(len(sentences)) / len(sentences)
    for _ in range(iters):
        score = (1 - damping) / len(sentences) + damping * trans.T @ score
    # slight preference for informative (longer) sentences
    lengths = np.array([len(tokenize(s.text)) for s in sentences], dtype=float)
    return score * np.log1p(lengths)


def top_sentences(sentences: list[Sentence], k: int) -> list[Sentence]:
    """The k best sentences, returned in the order they were spoken."""
    if len(sentences) <= k:
        return list(sentences)
    scores = textrank(sentences)
    best = sorted(np.argsort(-scores)[:k])
    return [sentences[i] for i in best]
