from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from ..models import Utterance
from .base import Point, Summary, split_sentences, summary_to_markdown
from .extractive import top_sentences
from .structured import structured_summary

ENGINES = ("structured", "extractive")


MIN_WORDS = 5
MAX_UNKNOWN = 0.15
MIN_CONFIDENCE = 0.6
LONG_UNKNOWN = 12  # kata tak dikenal sepanjang ini biasanya beberapa kata yang menyatu


@lru_cache(maxsize=2)
def _vocabulary(lm_path: str) -> frozenset[str]:
    path = Path(lm_path) / "vocab.txt"
    if not path.is_file():
        return frozenset()
    return frozenset(path.read_text(encoding="utf-8").split())


def _readable_filter(utterances: list[Utterance], settings):
    """Saring kalimat yang jelas rusak: terlalu pendek, keyakinan model rendah, atau banyak kata tak dikenal."""
    if settings is None:
        return None
    vocab = _vocabulary(str(settings.asr.lm_path or ""))
    unsure = {u.id for u in utterances if u.confidence is not None and u.confidence < MIN_CONFIDENCE and not u.edited}
    edited = {u.id for u in utterances if u.edited}

    def usable(sentence) -> bool:
        words = re.findall(r"[^\W\d_]+", sentence.text.lower())
        if len(sentence.text.split()) < MIN_WORDS:
            return False
        if sentence.utt_id in edited:
            return True  # sudah diperiksa manusia
        if sentence.utt_id in unsure:
            return False
        if not vocab or not words:
            return True
        unknown = [w for w in words if w not in vocab]
        if any(len(w) >= LONG_UNKNOWN for w in unknown):
            return False
        return len(unknown) / len(words) <= MAX_UNKNOWN

    return usable


def summarize(utterances: list[Utterance], settings=None, engine: str | None = None) -> Summary:
    utterances = [u for u in utterances if u.text.strip()]
    engine = engine or (settings.summary.engine if settings else "structured")
    if engine not in ENGINES:
        raise ValueError(f"Unknown summary engine: {engine}")
    max_sent = settings.summary.max_sentences if settings else 8

    usable = _readable_filter(utterances, settings)
    s = structured_summary(utterances, usable=usable)
    s.engine = engine
    if engine == "structured" or not utterances:
        return s

    sentences = split_sentences(utterances)
    if usable:
        sentences = [x for x in sentences if usable(x)]
    k = min(max_sent, max(3, len(sentences) // 3))
    s.overview = [Point(x.text, [x.utt_id], x.start, x.speaker) for x in top_sentences(sentences, k)]
    return s


__all__ = ["ENGINES", "Point", "Summary", "structured_summary", "summarize", "summary_to_markdown"]
