"""The live pipeline for one hearing: feed it audio chunks, get transcript events back.

    audio chunk -> VAD -> streaming ASR -> (end of turn) -> speaker -> role hint -> clean-up -> event

Events (plain dicts, sent to the browser as JSON):
    {"type": "partial", "committed": str, "tentative": str, "start": float}
    {"type": "final", "utterance": {...}}
    {"type": "speaker", "label": "S2", "suggested_role": "Penuntut Umum", "confidence": 0.8}
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .asr import StreamingTranscriber, words_to_text
from .audio import UtteranceSegmenter, make_vad
from .diarization import OnlineSpeakerClustering, RoleSuggester
from .models import Utterance
from .text import make_normalizer

PREROLL_S = 0.3        # audio kept before detected speech start (first syllable is often quiet)
RING_S = 120.0         # seconds of audio kept in memory for speaker embeddings
STEP_MS = 100          # incoming audio is processed in steps this long, whatever the client sends


class LivePipeline:
    def __init__(self, settings, engine, embedder=None, vad=None,
                 on_final: Callable[[Utterance], int | None] | None = None,
                 known_roles: dict[str, str] | None = None):
        self.s = settings
        self.sr = settings.audio.sample_rate
        self.segmenter = UtteranceSegmenter(
            vad or make_vad(settings), self.sr, settings.vad.min_speech_ms,
            settings.vad.min_silence_ms, settings.vad.max_utterance_s)
        # the "prompt" passed to the engine is the recent committed text; our decoder can use it as
        # language-model context
        self.transcriber = StreamingTranscriber(engine, self.sr, settings.asr.buffer_trim_s)
        self.embedder = embedder
        self.clusterer = OnlineSpeakerClustering(settings.diarization.threshold, settings.diarization.max_speakers)
        self.roles = RoleSuggester()
        self.known_roles = dict(known_roles or {})   # confirmed by the clerk
        self.suggested: dict[str, tuple[str, float]] = {}
        self.normalize = make_normalizer(settings)
        self.on_final = on_final

        self.ring = np.zeros(0, dtype=np.float32)
        self.ring_start = 0.0
        self.t = 0.0
        self.in_utt = False
        self.since_step = 0.0
        self.last_speaker: str | None = None
        self.utterances: list[Utterance] = []
        self.closed = False

    # ------------------------------------------------------------------ audio memory
    def _remember(self, chunk: np.ndarray) -> None:
        self.ring = np.concatenate([self.ring, chunk])
        extra = len(self.ring) - int(RING_S * self.sr)
        if extra > 0:
            self.ring = self.ring[extra:]
            self.ring_start += extra / self.sr

    def _slice(self, start: float, end: float) -> np.ndarray:
        a = max(0, int((start - self.ring_start) * self.sr))
        b = max(a, int((end - self.ring_start) * self.sr))
        return self.ring[a:b]

    # ------------------------------------------------------------------ main entry
    def feed(self, chunk: np.ndarray) -> list[dict]:
        """Accepts audio of any length (browser frames, file chunks ...)."""
        if self.closed:
            return []
        step = int(self.sr * STEP_MS / 1000)
        events: list[dict] = []
        for i in range(0, len(chunk), step):
            events += self._feed_step(chunk[i : i + step].astype(np.float32))
        return events

    def _feed_step(self, chunk: np.ndarray) -> list[dict]:
        self._remember(chunk)
        self.t += len(chunk) / self.sr
        speech, vad_events = self.segmenter.push(chunk)

        events: list[dict] = []
        chunk_used = False
        for ev in vad_events:
            if ev.kind == "start":
                begin = max(self.ring_start, ev.time - PREROLL_S)
                if self.utterances:
                    begin = max(begin, self.utterances[-1].end)
                self.transcriber.reset(begin)
                self.transcriber.insert_audio(self._slice(begin, self.t))
                self.in_utt = True
                self.since_step = self.t - begin
                chunk_used = True
            elif ev.kind == "end":
                events += self._finalize()
                self.in_utt = False
                chunk_used = True

        if self.in_utt and not chunk_used:
            self.transcriber.insert_audio(chunk)
            self.since_step += len(chunk) / self.sr

        if self.in_utt and self.since_step >= self.s.asr.step_s:
            self.since_step = 0.0
            self.transcriber.process()
            events.append({
                "type": "partial",
                "committed": words_to_text(self.transcriber.committed),
                "tentative": words_to_text(self.transcriber.hyp.tentative()),
                "start": self.transcriber.offset,
            })
        return events

    def close(self) -> list[dict]:
        """End of hearing: finish the turn in progress."""
        if self.closed:
            return []
        events: list[dict] = []
        for ev in self.segmenter.flush():
            if ev.kind == "end" and self.in_utt:
                events += self._finalize()
        self.in_utt = False
        self.closed = True
        return events

    # ------------------------------------------------------------------ end of a turn
    def _finalize(self) -> list[dict]:
        words = self.transcriber.finish()
        self.transcriber.reset(self.t)
        if not words:
            return []
        raw = words_to_text(words)
        start, end = words[0].start, words[-1].end
        conf = float(np.mean([w.prob for w in words]))

        speaker, events = self._who(start, end)
        text = self.normalize(raw)
        self.roles.update(speaker, text)
        events += self._role_changes()

        utt = Utterance(start=round(start, 2), end=round(end, 2), text=text, raw_text=raw, speaker=speaker,
                        role=self.known_roles.get(speaker) or self.suggested.get(speaker, (None, 0))[0],
                        confidence=round(conf, 3), words=words)
        utt.id = self.on_final(utt) if self.on_final else len(self.utterances) + 1
        self.utterances.append(utt)
        return [{"type": "final", "utterance": utt.to_dict()}] + events

    def _who(self, start: float, end: float) -> tuple[str, list[dict]]:
        too_short = end - start < self.s.diarization.min_utterance_s
        if self.embedder is None or (too_short and self.last_speaker):
            label = self.last_speaker or "S1"
            if self.last_speaker is None:
                self.clusterer.centroids.append(np.zeros(1))
                self.clusterer.counts.append(1)
            self.last_speaker = label
            return label, []
        emb = self.embedder(self._slice(start, end))
        label, _sim, is_new = self.clusterer.assign(emb)
        self.last_speaker = label
        return label, ([{"type": "speaker", "label": label, "new": True}] if is_new else [])

    def _role_changes(self) -> list[dict]:
        out = []
        for label, (role, conf) in self.roles.suggest_all().items():
            if self.suggested.get(label, (None,))[0] != role:
                out.append({"type": "speaker", "label": label, "suggested_role": role, "confidence": conf})
            self.suggested[label] = (role, conf)
        return out

    def set_role(self, label: str, role: str) -> None:
        self.known_roles[label] = role
