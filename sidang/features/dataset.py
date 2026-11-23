"""Dataset, duration-bucketed batch sampler and collate function for CTC training.

Batches are built by total audio seconds instead of a fixed number of utterances: utterances are sorted by
duration, grouped so that (longest utterance x batch size) stays under `max_batch_seconds`, and the batch
order is shuffled every epoch. This keeps padding small and GPU memory use stable.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..data.manifest import Entry, data_root_of, read_manifest
from .tokenizer import CharTokenizer


def load_manifests(paths: list[str | Path], max_duration: float | None = None,
                   limit: int | None = None, seed: int = 0) -> tuple[list[Entry], list[Path]]:
    """Read several manifests; returns entries and the data root of each entry."""
    entries, roots = [], []
    for p in paths:
        root = data_root_of(p)
        for e in read_manifest(p):
            if max_duration is None or e.duration <= max_duration:
                entries.append(e)
                roots.append(root)
    if limit is not None and len(entries) > limit:
        idx = sorted(random.Random(seed).sample(range(len(entries)), limit))
        entries, roots = [entries[i] for i in idx], [roots[i] for i in idx]
    return entries, roots


class ASRDataset(Dataset):
    def __init__(self, entries: list[Entry], roots: list[Path], tokenizer: CharTokenizer, augment=None):
        self.entries, self.roots = entries, roots
        self.tok = tokenizer
        self.augment = augment

    def __len__(self) -> int:
        return len(self.entries)

    def durations(self) -> list[float]:
        return [e.duration for e in self.entries]

    def __getitem__(self, i: int):
        import soundfile as sf

        e = self.entries[i]
        wave, sr = sf.read(str(self.roots[i] / e.path), dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        if self.augment is not None:
            wave = self.augment(wave)
        return torch.from_numpy(np.ascontiguousarray(wave)), torch.tensor(self.tok.encode(e.text), dtype=torch.long), i


def collate(batch):
    waves, targets, idx = zip(*batch)
    wave_lens = torch.tensor([len(w) for w in waves], dtype=torch.long)
    target_lens = torch.tensor([len(t) for t in targets], dtype=torch.long)
    padded = torch.zeros(len(waves), int(wave_lens.max()))
    for i, w in enumerate(waves):
        padded[i, :len(w)] = w
    return padded, wave_lens, torch.cat(targets), target_lens, list(idx)


class DurationBatchSampler(Sampler):
    """Yields lists of indices whose padded size (max duration x count) is under max_batch_seconds."""

    def __init__(self, durations: list[float], max_batch_seconds: float, shuffle: bool = True, seed: int = 0,
                 max_batch_size: int = 256):
        self.durations = durations
        self.max_seconds = max_batch_seconds
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.max_batch_size = max_batch_size
        self.batches = self._make_batches()

    def _make_batches(self) -> list[list[int]]:
        order = sorted(range(len(self.durations)), key=lambda i: self.durations[i])
        if self.shuffle:
            # small random jitter so batches differ a little between epochs
            rng = random.Random(self.seed + self.epoch)
            order = sorted(order, key=lambda i: self.durations[i] * (1 + 0.1 * rng.random()))
        batches, cur, longest = [], [], 0.0
        for i in order:
            d = self.durations[i]
            if cur and (max(longest, d) * (len(cur) + 1) > self.max_seconds or len(cur) >= self.max_batch_size):
                batches.append(cur)
                cur, longest = [], 0.0
            cur.append(i)
            longest = max(longest, d)
        if cur:
            batches.append(cur)
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(batches)
        return batches

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self.batches = self._make_batches()

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)
