"""Speaker embeddings: a fixed-length vector that describes a voice.

Two voices are compared by cosine similarity (1.0 = identical direction).

* SpectralEmbedder - average shape of the log-mel spectrum. No download; good enough for the
  synthetic test voices and a rough baseline. Not reliable for real courtroom speech.
* PyannoteEmbedder - WeSpeaker ResNet34 trained on VoxCeleb (via pyannote.audio). Use this for
  real hearings. Needs `pip install pyannote.audio` and a Hugging Face token.
"""

from __future__ import annotations

import os

import numpy as np


def _mel_filterbank(n_mels: int, n_fft: int, sr: int, fmin: float = 60.0, fmax: float | None = None) -> np.ndarray:
    fmax = fmax or sr / 2
    mel = lambda f: 2595 * np.log10(1 + f / 700)          # noqa: E731
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)           # noqa: E731
    points = inv(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    bins = np.floor((n_fft + 1) * points / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(1, n_mels + 1):
        left, center, right = bins[i - 1], bins[i], bins[i + 1]
        center = max(center, left + 1)
        right = max(right, center + 1)
        fb[i - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        fb[i - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


class SpectralEmbedder:
    def __init__(self, sample_rate: int = 16000, n_mels: int = 64, win_ms: int = 32, hop_ms: int = 10,
                 fmax: float = 4000.0):
        self.sr = sample_rate
        self.win = int(sample_rate * win_ms / 1000)
        self.hop = int(sample_rate * hop_ms / 1000)
        self.n_fft = 1 << (self.win - 1).bit_length()
        self.fb = _mel_filterbank(n_mels, self.n_fft, sample_rate, fmin=50.0, fmax=fmax)
        self.window = np.hanning(self.win)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) < self.win:
            audio = np.pad(audio, (0, self.win - len(audio)))
        n = 1 + (len(audio) - self.win) // self.hop
        idx = np.arange(self.win)[None, :] + self.hop * np.arange(n)[:, None]
        frames = audio[idx] * self.window
        power = np.abs(np.fft.rfft(frames, self.n_fft)) ** 2
        logmel = np.log(power @ self.fb.T + 1e-8)
        energy = logmel.mean(axis=1)
        voiced = logmel[energy > np.percentile(energy, 30)] if n > 10 else logmel
        mean = voiced.mean(axis=0)
        # remove the smooth spectral slope so the vector describes where the voice's
        # harmonic peaks are (pitch + timbre), not just overall loudness
        smooth = np.convolve(np.pad(mean, 3, mode="edge"), np.ones(7) / 7, mode="valid")
        vec = mean - smooth
        return vec / (np.linalg.norm(vec) + 1e-9)


class PyannoteEmbedder:
    def __init__(self, model: str = "pyannote/wespeaker-voxceleb-resnet34-LM", token: str | None = None,
                 sample_rate: int = 16000):
        try:
            import torch
            from pyannote.audio import Inference, Model
        except ImportError as exc:
            raise RuntimeError("Install pyannote.audio to use real speaker embeddings") from exc
        self.torch = torch
        self.sr = sample_rate
        m = Model.from_pretrained(model, token=token or os.getenv("HF_TOKEN"))
        self.inference = Inference(m, window="whole")
        if torch.cuda.is_available():
            self.inference.to(torch.device("cuda"))

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        wav = self.torch.from_numpy(audio.astype(np.float32))[None, :]
        vec = np.asarray(self.inference({"waveform": wav, "sample_rate": self.sr})).reshape(-1)
        return vec / (np.linalg.norm(vec) + 1e-9)


def make_embedder(settings):
    if settings.diarization.embedder == "pyannote":
        return PyannoteEmbedder(sample_rate=settings.audio.sample_rate)
    return SpectralEmbedder(settings.audio.sample_rate)
