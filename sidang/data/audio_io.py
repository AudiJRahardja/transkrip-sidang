"""Decode any audio file once, convert to 16 kHz mono 16-bit WAV, so training never decodes MP3."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def read_audio(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """float32 mono in [-1, 1] at `sample_rate`. Needs soundfile (+ torchaudio when resampling)."""
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != sample_rate:
        audio = resample(audio, sr, sample_rate)
    return np.ascontiguousarray(audio, dtype=np.float32)


def resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    import torch
    import torchaudio.functional as AF

    x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
    return AF.resample(x, sr_in, sr_out).numpy()


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(audio, -1.0, 1.0), sample_rate, subtype="PCM_16")


def wav_duration(path: str | Path) -> float:
    import soundfile as sf

    info = sf.info(str(path))
    return info.frames / info.samplerate


def _convert_one(job: tuple[str, str]) -> tuple[str, float | None, str | None]:
    src, dst = job
    try:
        if Path(dst).exists():
            return dst, wav_duration(dst), None
        audio = read_audio(src)
        if len(audio) == 0:
            return dst, None, "empty"
        peak = float(np.abs(audio).max())
        if peak > 1.0:
            audio = audio / peak
        write_wav(dst, audio)
        return dst, len(audio) / SAMPLE_RATE, None
    except Exception as exc:  # broken files are skipped and reported, not fatal
        return dst, None, f"{type(exc).__name__}: {exc}"


def convert_many(jobs: list[tuple[str, str]], workers: int = 4, progress: bool = True) -> dict[str, float]:
    """Convert (src, dst) pairs in parallel. Returns {dst: duration} for the files that worked."""
    durations: dict[str, float] = {}
    errors = 0
    if workers <= 1:
        results = map(_convert_one, jobs)
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        results = pool.map(_convert_one, jobs, chunksize=32)
    for i, (dst, dur, err) in enumerate(results, 1):
        if dur is not None:
            durations[dst] = dur
        else:
            errors += 1
        if progress and (i % 2000 == 0 or i == len(jobs)):
            print(f"  converted {i}/{len(jobs)} files ({errors} failed)", flush=True)
    if workers > 1:
        pool.shutdown()
    return durations
