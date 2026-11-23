"""Manifests: one JSON line per training example.

    {"id": "cv_25361388", "path": "audio/commonvoice/train/cv_25361388.wav", "duration": 3.42,
     "text": "saya mendengarkan cerita", "speaker": "cv:6ac04...", "dataset": "commonvoice"}

`path` is relative to the data root (the folder that contains `manifests/`), so the same manifests work on
a laptop, on Kaggle and on Colab: only the data root changes.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from .textnorm import ALLOWED

MIN_DURATION = 1.0
MAX_DURATION = 20.0
MAX_CHARS_PER_SECOND = 22.0   # more than this is not real speech (or a wrong transcript)
MIN_CHARS_PER_SECOND = 2.0    # less: mostly silence or a missing transcript


@dataclass
class Entry:
    id: str
    path: str
    duration: float
    text: str
    speaker: str | None = None
    dataset: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def write_manifest(path: str | Path, entries: Iterable[Entry]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for e in entries:
            fh.write(e.to_json() + "\n")
            n += 1
    return n


def read_manifest(path: str | Path) -> list[Entry]:
    with open(path, encoding="utf-8") as fh:
        return [Entry(**json.loads(line)) for line in fh if line.strip()]


def data_root_of(manifest_path: str | Path) -> Path:
    """data/manifests/train_x.jsonl -> data/"""
    return Path(manifest_path).resolve().parent.parent


def reject_reason(e: Entry, min_s: float = MIN_DURATION, max_s: float = MAX_DURATION) -> str | None:
    """Why an entry should not be used for training (None = keep it)."""
    if not e.text or any(c not in ALLOWED for c in e.text):
        return "invalid_chars"
    if e.duration < min_s:
        return "too_short"
    if e.duration > max_s:
        return "too_long"
    cps = len(e.text) / e.duration
    if cps > MAX_CHARS_PER_SECOND:
        return "too_fast"
    if cps < MIN_CHARS_PER_SECOND:
        return "too_slow"
    return None


def filter_entries(entries: Iterable[Entry], min_s: float = MIN_DURATION, max_s: float = MAX_DURATION,
                   stats: dict | None = None) -> list[Entry]:
    kept = []
    for e in entries:
        reason = reject_reason(e, min_s, max_s)
        if stats is not None:
            stats[reason or "kept"] = stats.get(reason or "kept", 0) + 1
        if reason is None:
            kept.append(e)
    return kept


def remove_text_overlap(train: list[Entry], held_out_texts: set[str]) -> tuple[list[Entry], int]:
    """Drop training examples whose sentence also appears in a dev/test set (no test leakage)."""
    kept = [e for e in train if e.text not in held_out_texts]
    return kept, len(train) - len(kept)


def summarize(entries: list[Entry]) -> dict:
    hours = sum(e.duration for e in entries) / 3600
    speakers = {e.speaker for e in entries if e.speaker}
    return {"utterances": len(entries), "hours": round(hours, 2), "speakers": len(speakers)}
