"""Voice activity detection (is someone speaking?) and utterance segmentation.

Two detectors share one interface, `is_speech(chunk) -> float` (a 0..1 score):

* EnergyVAD  - loudness compared with a running noise floor. No download needed.
* SileroVAD  - small neural network (needs torch). Better in noisy rooms.

UtteranceSegmenter turns the per-chunk decision into "utterance started" /
"utterance ended" events. An utterance ends after `min_silence_ms` of silence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class EnergyVAD:
    def __init__(self, energy_ratio: float = 3.0, frame_ms: int = 30, sample_rate: int = 16000,
                 floor_init: float = 1e-3, adapt: float = 0.05):
        self.ratio = energy_ratio
        self.frame = int(sample_rate * frame_ms / 1000)
        self.noise_floor = floor_init
        self.adapt = adapt

    def is_speech(self, chunk: np.ndarray) -> float:
        """Share of 30 ms frames in the chunk that are louder than ratio x noise floor."""
        if len(chunk) == 0:
            return 0.0
        n = max(1, len(chunk) // self.frame)
        frames = chunk[: n * self.frame].reshape(n, -1) if len(chunk) >= self.frame else chunk[None, :]
        rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
        speech = rms > self.ratio * self.noise_floor
        quiet = rms[~speech]
        if len(quiet):
            # the noise floor slowly follows the quiet frames (room noise, air-con ...)
            self.noise_floor = (1 - self.adapt) * self.noise_floor + self.adapt * float(np.median(quiet))
        return float(speech.mean())


class SileroVAD:
    def __init__(self, sample_rate: int = 16000):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("SileroVAD needs torch: pip install torch") from exc
        self.torch = torch
        self.model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)
        self.sample_rate = sample_rate
        self.window = 512  # samples at 16 kHz required by silero

    def is_speech(self, chunk: np.ndarray) -> float:
        if len(chunk) < self.window:
            return 0.0
        probs = []
        for i in range(0, len(chunk) - self.window + 1, self.window):
            x = self.torch.from_numpy(chunk[i : i + self.window].astype(np.float32))
            probs.append(float(self.model(x, self.sample_rate).item()))
        return float(np.mean(np.array(probs) > 0.5))


def make_vad(settings) -> EnergyVAD | SileroVAD:
    if settings.vad.engine == "silero":
        return SileroVAD(settings.audio.sample_rate)
    return EnergyVAD(settings.vad.energy_ratio, sample_rate=settings.audio.sample_rate)


@dataclass
class VADEvent:
    kind: str          # "start" or "end"
    time: float        # seconds from session start


class UtteranceSegmenter:
    """Tracks speech/silence across chunks and emits start/end events."""

    def __init__(self, vad, sample_rate: int = 16000, min_speech_ms: int = 250,
                 min_silence_ms: int = 800, max_utterance_s: float = 30.0, speech_score: float = 0.3):
        self.vad = vad
        self.sr = sample_rate
        self.min_speech = min_speech_ms / 1000
        self.min_silence = min_silence_ms / 1000
        self.max_utt = max_utterance_s
        self.speech_score = speech_score
        self.t = 0.0                 # time at end of last chunk
        self.in_speech = False
        self.utt_start = 0.0
        self.speech_run = 0.0
        self.silence_run = 0.0

    def push(self, chunk: np.ndarray) -> tuple[bool, list[VADEvent]]:
        """Returns (chunk_has_speech, events)."""
        dur = len(chunk) / self.sr
        self.t += dur
        score = self.vad.is_speech(chunk)
        speech = score >= self.speech_score
        events: list[VADEvent] = []

        if speech:
            self.speech_run += dur
            self.silence_run = 0.0
            if not self.in_speech and self.speech_run >= self.min_speech:
                self.in_speech = True
                self.utt_start = max(0.0, self.t - self.speech_run)
                events.append(VADEvent("start", self.utt_start))
        else:
            self.silence_run += dur
            if not self.in_speech:
                self.speech_run = 0.0
            elif self.silence_run >= self.min_silence:
                self.in_speech = False
                self.speech_run = 0.0
                events.append(VADEvent("end", self.t - self.silence_run))

        if self.in_speech and self.t - self.utt_start >= self.max_utt:
            # very long monologue (e.g. reading the indictment): cut it into pieces
            events.append(VADEvent("end", self.t))
            events.append(VADEvent("start", self.t))
            self.utt_start = self.t

        return speech, events

    def flush(self) -> list[VADEvent]:
        if self.in_speech:
            self.in_speech = False
            return [VADEvent("end", self.t)]
        return []
