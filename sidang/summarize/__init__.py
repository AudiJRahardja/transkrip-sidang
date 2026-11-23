"""summarize(utterances, settings, engine) -> Summary

* "structured": rules only (agenda, parties, decisions, legal references, key points)
* "extractive": structured + TextRank overview
* "llm":        structured + language-model overview (falls back to extractive on any error)
"""

from __future__ import annotations

from ..models import Utterance
from .base import Point, Summary, split_sentences, summary_to_markdown
from .extractive import top_sentences
from .llm import LLMError, LLMSummarizer
from .structured import structured_summary


def summarize(utterances: list[Utterance], settings=None, engine: str | None = None,
              llm: LLMSummarizer | None = None) -> Summary:
    utterances = [u for u in utterances if u.text.strip()]
    engine = engine or (settings.summarize.engine if settings else "structured")
    max_sent = settings.summarize.max_sentences if settings else 8

    s = structured_summary(utterances)
    s.engine = engine
    if engine == "structured" or not utterances:
        return s

    if engine == "llm":
        try:
            llm = llm or LLMSummarizer(settings.summarize.llm_base_url, settings.summarize.llm_model,
                                       settings.summarize.llm_api_key, settings.summarize.llm_timeout_s,
                                       max_points=max_sent)
            s.overview = llm.summarize(utterances)
            if s.overview:
                return s
            s.warnings.append("Model bahasa tidak menghasilkan poin yang bersumber; memakai ringkasan ekstraktif.")
        except LLMError as exc:
            s.warnings.append(f"Model bahasa tidak tersedia ({exc}); memakai ringkasan ekstraktif.")
        s.engine = "extractive"

    sentences = split_sentences(utterances)
    k = min(max_sent, max(3, len(sentences) // 3))
    s.overview = [Point(x.text, [x.utt_id], x.start, x.speaker) for x in top_sentences(sentences, k)]
    return s


__all__ = ["LLMError", "LLMSummarizer", "Point", "Summary", "structured_summary", "summarize",
           "summary_to_markdown"]
