"""Waveform augmentation for training (runs in the data-loader workers, on CPU).

* speed perturbation 0.9 / 1.0 / 1.1 (Ko et al., 2015): resample, so tempo and pitch both change
* background-noise mixing at a random SNR, from our own room-noise recordings or silent parts of MK audio
* random gain
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def speed_perturb(wave: np.ndarray, factor: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    if abs(factor - 1.0) < 1e-6:
        return wave
    import torch
    import torchaudio.functional as AF

    # play the audio `factor` times faster: treat it as sampled at sr*factor and resample to sr
    src = int(round(sample_rate * factor / 100)) * 100
    x = torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32))
    return AF.resample(x, src, sample_rate).numpy()


def mix_noise(wave: np.ndarray, noise: np.ndarray, snr_db: float, rng: random.Random) -> np.ndarray:
    if len(noise) == 0:
        return wave
    if len(noise) < len(wave):
        noise = np.tile(noise, int(np.ceil(len(wave) / len(noise))))
    start = rng.randint(0, len(noise) - len(wave))
    noise = noise[start:start + len(wave)]
    p_sig = float(np.mean(wave ** 2)) + 1e-10
    p_noise = float(np.mean(noise ** 2)) + 1e-10
    scale = np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10)))
    return (wave + scale * noise).astype(np.float32)


class WaveAugment:
    def __init__(self, speeds=(0.9, 1.0, 1.1), noise_dir: str | Path | None = None, noise_prob: float = 0.3,
                 snr_db=(5.0, 20.0), gain_db=(-6.0, 6.0), seed: int | None = None):
        self.speeds = list(speeds)
        self.noise_prob = noise_prob
        self.snr_db = snr_db
        self.gain_db = gain_db
        self.rng = random.Random(seed)
        self.noise_files = sorted(Path(noise_dir).rglob("*.wav")) if noise_dir and Path(noise_dir).exists() else []
        self._cache: dict[Path, np.ndarray] = {}

    def _noise(self) -> np.ndarray:
        path = self.rng.choice(self.noise_files)
        if path not in self._cache:
            from ..data.audio_io import read_audio
            self._cache[path] = read_audio(path)
        return self._cache[path]

    def __call__(self, wave: np.ndarray) -> np.ndarray:
        wave = speed_perturb(wave, self.rng.choice(self.speeds))
        if self.noise_files and self.rng.random() < self.noise_prob:
            wave = mix_noise(wave, self._noise(), self.rng.uniform(*self.snr_db), self.rng)
        wave = wave * (10 ** (self.rng.uniform(*self.gain_db) / 20))
        peak = float(np.abs(wave).max()) if len(wave) else 0.0
        if peak > 1.0:
            wave = wave / peak
        return wave.astype(np.float32)
