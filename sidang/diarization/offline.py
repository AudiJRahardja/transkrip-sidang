"""After the hearing: a slower, more accurate speaker pass on the full recording.

Runs pyannote `speaker-diarization-community-1` (pyannote.audio 4) and gives every utterance
the speaker whose turns overlap it the most.
"""

from __future__ import annotations

import os

import numpy as np

from ..models import Utterance

Turn = tuple[float, float, str]


class PyannoteDiarizer:
    def __init__(self, model: str = "pyannote/speaker-diarization-community-1", token: str | None = None):
        try:
            import torch
            from pyannote.audio import Pipeline
        except ImportError as exc:
            raise RuntimeError("Install pyannote.audio for the offline speaker pass") from exc
        self.torch = torch
        self.pipeline = Pipeline.from_pretrained(model, token=token or os.getenv("HF_TOKEN"))
        if torch.cuda.is_available():
            self.pipeline.to(torch.device("cuda"))

    def __call__(self, audio: np.ndarray, sample_rate: int = 16000, num_speakers: int | None = None) -> list[Turn]:
        wav = self.torch.from_numpy(audio.astype(np.float32))[None, :]
        kwargs = {"num_speakers": num_speakers} if num_speakers else {}
        output = self.pipeline({"waveform": wav, "sample_rate": sample_rate}, **kwargs)
        # community-1 offers an "exclusive" view: one speaker at a time, best for transcripts
        ann = getattr(output, "exclusive_speaker_diarization", None) or getattr(output, "speaker_diarization", output)
        if hasattr(ann, "itertracks"):
            return [(t.start, t.end, str(s)) for t, _, s in ann.itertracks(yield_label=True)]
        return [(t.start, t.end, str(s)) for t, s in ann]


def relabel_by_overlap(utterances: list[Utterance], turns: list[Turn]) -> list[Utterance]:
    """Give each utterance the label of the turn it overlaps most. Labels become S1, S2 ... in
    order of first appearance, so they look the same as live labels."""
    mapping: dict[str, str] = {}
    for u in utterances:
        best, best_overlap = None, 0.0
        for s, e, spk in turns:
            overlap = min(u.end, e) - max(u.start, s)
            if overlap > best_overlap:
                best, best_overlap = spk, overlap
        if best is None:
            continue
        if best not in mapping:
            mapping[best] = f"S{len(mapping) + 1}"
        u.speaker = mapping[best]
    return utterances
