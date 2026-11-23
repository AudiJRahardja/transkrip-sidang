"""Synthetic test audio: voice-like harmonic tones separated by silence.

Different base pitches act as different "speakers". Used by tests and the demo,
so nothing has to be downloaded and no real court audio is stored in the repo.
"""

from __future__ import annotations

import numpy as np

# base pitch (Hz) and timbre (harmonic weights) per fake speaker
VOICES = {
    "A": (110.0, [1.0, 0.6, 0.3, 0.15]),
    "B": (180.0, [1.0, 0.2, 0.5, 0.05]),
    "C": (240.0, [1.0, 0.8, 0.1, 0.4]),
    "D": (145.0, [1.0, 0.1, 0.1, 0.6]),
    "E": (300.0, [1.0, 0.5, 0.5, 0.2]),
}


def voice(duration: float, speaker: str = "A", sample_rate: int = 16000, seed: int = 0) -> np.ndarray:
    f0, weights = VOICES[speaker]
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * sample_rate)) / sample_rate
    vibrato = 1 + 0.01 * np.sin(2 * np.pi * 5 * t)        # small natural pitch wobble
    phase = 2 * np.pi * f0 * np.cumsum(vibrato) / sample_rate
    sig = sum(w * np.sin((k + 1) * phase) for k, w in enumerate(weights))
    envelope = 0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 3 * t))  # syllable-like loudness changes
    sig = sig * envelope / sum(weights)
    sig += rng.normal(0, 0.003, len(t))
    return (0.3 * sig).astype(np.float32)


def silence(duration: float, sample_rate: int = 16000, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0, 0.002, int(duration * sample_rate)).astype(np.float32)


def conversation(turns: list[tuple[str, float]], gap: float = 1.2, sample_rate: int = 16000,
                 lead: float = 0.5) -> tuple[np.ndarray, list[tuple[float, float, str]]]:
    """turns = [(speaker, seconds), ...]. Returns audio and the true (start, end, speaker) list."""
    parts = [silence(lead, sample_rate)]
    truth = []
    t = lead
    for i, (spk, dur) in enumerate(turns):
        parts.append(voice(dur, spk, sample_rate, seed=i))
        truth.append((t, t + dur, spk))
        t += dur
        parts.append(silence(gap, sample_rate, seed=100 + i))
        t += gap
    return np.concatenate(parts), truth
