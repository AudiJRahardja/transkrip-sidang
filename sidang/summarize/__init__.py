"""summarize(utterances, settings, engine) -> Summary

* "structured": rules only (agenda, parties, decisions, legal references, key points)
* "extractive": structured + TextRank overview (our own sentence scorer replaces TextRank in Phase 16)

Every point keeps the ids of the transcript lines it came from. Nothing is generated: the overview only
copies real sentences, so it cannot invent facts.
"""

from __future__ import annotations

from ..models import Utterance
from .base import Point, Summary, split_sentences, summary_to_markdown
from .extractive import top_sentences
from .structured import structured_summary

ENGINES = ("structured", "extractive")


def summarize(utterances: list[Utterance], settings=None, engine: str | None = None) -> Summary:
    utterances = [u for u in utterances if u.text.strip()]
    engine = engine or (settings.summarize.engine if settings else "structured")
    if engine not in ENGINES:
        raise ValueError(f"Unknown summary engine: {engine}")
    max_sent = settings.summarize.max_sentences if settings else 8

    s = structured_summary(utterances)
    s.engine = engine
    if engine == "structured" or not utterances:
        return s

    sentences = split_sentences(utterances)
    k = min(max_sent, max(3, len(sentences) // 3))
    s.overview = [Point(x.text, [x.utt_id], x.start, x.speaker) for x in top_sentences(sentences, k)]
    return s


__all__ = ["ENGINES", "Point", "Summary", "structured_summary", "summarize", "summary_to_markdown"]
