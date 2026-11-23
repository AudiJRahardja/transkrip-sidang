"""Real-time transcription with the LocalAgreement-2 policy.

Idea (Machacek, Dabre & Bojar, 2023, IJCNLP-AACL demo): the model is run again and again on a growing
audio buffer. Works with any engine that returns words with timestamps (our CTC engine does). Words at the start of the buffer
that two consecutive runs agree on are *committed* and never change. Words after that are
*tentative* and shown greyed-out until the next run confirms them.
"""

from __future__ import annotations

import numpy as np

from ..models import Word
from .base import ASREngine, norm_token, words_to_text


class HypothesisBuffer:
    def __init__(self, start_time: float = 0.0):
        self.committed_in_buffer: list[Word] = []
        self.buffer: list[Word] = []   # previous run's uncommitted words
        self.new: list[Word] = []      # this run's uncommitted words
        self.last_committed_time = start_time

    def insert(self, words: list[Word]) -> None:
        # only words that end after what we already committed
        self.new = [w for w in words if w.start > self.last_committed_time - 0.1]
        if not self.new or not self.committed_in_buffer:
            return
        if abs(self.new[0].start - self.last_committed_time) < 1.0:
            # the model sometimes repeats the last committed words; drop that overlap (n-gram up to 5)
            c = len(self.committed_in_buffer)
            for n in range(min(c, len(self.new), 5), 0, -1):
                tail = [norm_token(w.text) for w in self.committed_in_buffer[-n:]]
                head = [norm_token(w.text) for w in self.new[:n]]
                # only a repeat if those words sit in audio we already committed (a real
                # repeated word like "undang undang" comes AFTER the committed time)
                mid = (self.new[n - 1].start + self.new[n - 1].end) / 2
                if tail == head and mid < self.last_committed_time:
                    self.new = self.new[n:]
                    break

    def flush(self) -> list[Word]:
        """Commit the longest common prefix of the previous and the current run."""
        commit: list[Word] = []
        while self.new and self.buffer and norm_token(self.new[0].text) == norm_token(self.buffer[0].text):
            word = self.new.pop(0)
            self.buffer.pop(0)
            commit.append(word)
            self.last_committed_time = word.end
        self.buffer = self.new
        self.new = []
        self.committed_in_buffer.extend(commit)
        return commit

    def pop_committed(self, time: float) -> None:
        while self.committed_in_buffer and self.committed_in_buffer[0].end <= time:
            self.committed_in_buffer.pop(0)

    def tentative(self) -> list[Word]:
        return list(self.buffer)


class StreamingTranscriber:
    """Transcribes one utterance at a time as audio arrives."""

    def __init__(self, engine: ASREngine, sample_rate: int = 16000, buffer_trim_s: float = 15.0,
                 base_prompt: str = "", context_chars: int = 200):
        self.engine = engine
        self.sr = sample_rate
        self.trim_s = buffer_trim_s
        self.base_prompt = base_prompt
        self.context_chars = context_chars
        self.history = ""          # committed text of earlier utterances (used as context)
        self.reset(0.0)

    # ------------------------------------------------------------------ state
    def reset(self, at_time: float) -> None:
        self.audio = np.zeros(0, dtype=np.float32)
        self.offset = at_time
        self.hyp = HypothesisBuffer(at_time)
        self.committed: list[Word] = []

    def insert_audio(self, chunk: np.ndarray) -> None:
        self.audio = np.concatenate([self.audio, chunk.astype(np.float32)])

    @property
    def buffer_seconds(self) -> float:
        return len(self.audio) / self.sr

    def prompt(self) -> str | None:
        context = (self.history + " " + words_to_text(self.committed)).strip()[-self.context_chars:]
        text = f"{self.base_prompt} {context}".strip()
        return text or None

    # ------------------------------------------------------------------ work
    def process(self) -> tuple[list[Word], list[Word]]:
        """Run the model once. Returns (newly committed words, tentative words)."""
        if len(self.audio) == 0:
            return [], []
        words = self.engine.transcribe(self.audio, offset=self.offset, prompt=self.prompt())
        self.hyp.insert(words)
        new = self.hyp.flush()
        self.committed.extend(new)
        if self.buffer_seconds > self.trim_s and self.committed:
            self._trim(self.committed[-1].end)
        return new, self.hyp.tentative()

    def finish(self) -> list[Word]:
        """End of utterance: run once more and accept everything that is left."""
        if len(self.audio):
            words = self.engine.transcribe(self.audio, offset=self.offset, prompt=self.prompt())
            self.hyp.insert(words)
            new = self.hyp.flush()
            self.committed.extend(new)
        rest = self.hyp.tentative()
        self.committed.extend(rest)
        all_words = self.committed
        self.history = (self.history + " " + words_to_text(all_words)).strip()[-1000:]
        return all_words

    def _trim(self, time: float) -> None:
        cut = int((time - self.offset) * self.sr)
        if cut <= 0:
            return
        self.audio = self.audio[cut:]
        self.offset = time
        self.hyp.pop_committed(time)
