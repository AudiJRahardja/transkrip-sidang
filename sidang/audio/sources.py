"""Where audio comes from: files, the local microphone, or raw bytes from a browser.

Everything is converted to 16 kHz mono float32 in [-1, 1], the format our speech model is trained on.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np


def pcm16_to_float32(data: bytes) -> np.ndarray:
    """Browser/WebSocket frames arrive as little-endian 16-bit PCM."""
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def float32_to_pcm16(audio: np.ndarray) -> bytes:
    clipped = np.clip(audio, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def load_audio(path: str | Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode any audio/video file to mono float32 using ffmpeg (or soundfile for WAV/MP3/FLAC/OGG when
    ffmpeg is not installed)."""
    if shutil.which("ffmpeg") is None:
        try:
            from ..data.audio_io import read_audio
            return read_audio(path, sample_rate)
        except ImportError:
            raise RuntimeError("Install ffmpeg (or `pip install soundfile`) to read audio files.") from None
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(sample_rate), "-",
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return pcm16_to_float32(out)


def iter_chunks(audio: np.ndarray, sample_rate: int = 16000, chunk_ms: int = 500) -> Iterator[np.ndarray]:
    size = int(sample_rate * chunk_ms / 1000)
    for i in range(0, len(audio), size):
        yield audio[i : i + size]


class FileSource:
    """Plays a file chunk by chunk. With realtime=True it waits between chunks,
    so a recording behaves like a live microphone (useful for testing latency)."""

    def __init__(self, path: str | Path, sample_rate: int = 16000, chunk_ms: int = 500, realtime: bool = False):
        self.audio = load_audio(path, sample_rate)
        self.sample_rate = sample_rate
        self.chunk_ms = chunk_ms
        self.realtime = realtime

    def __iter__(self) -> Iterator[np.ndarray]:
        start = time.monotonic()
        for n, chunk in enumerate(iter_chunks(self.audio, self.sample_rate, self.chunk_ms)):
            if self.realtime:
                due = start + n * self.chunk_ms / 1000
                time.sleep(max(0.0, due - time.monotonic()))
            yield chunk


class MicSource:
    """Live microphone via the optional `sounddevice` package."""

    def __init__(self, sample_rate: int = 16000, chunk_ms: int = 500, device: int | str | None = None):
        try:
            import sounddevice as sd  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("Install `sounddevice` to use the microphone: pip install sounddevice") from exc
        self.sample_rate = sample_rate
        self.blocksize = int(sample_rate * chunk_ms / 1000)
        self.device = device

    def __iter__(self) -> Iterator[np.ndarray]:
        import queue

        import sounddevice as sd

        q: queue.Queue = queue.Queue()

        def callback(indata, frames, t, status):  # runs on the audio thread
            q.put(indata[:, 0].copy())

        with sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32",
                            blocksize=self.blocksize, device=self.device, callback=callback):
            while True:
                yield q.get()
