"""Build the fictional demo hearing as audio + a scripted engine that "recognizes" it.

Lets anyone run the whole system (pipeline, API, web page) without a GPU or model download.
"""

from __future__ import annotations

import numpy as np

from .asr import ScriptedEngine
from .audio.synth import conversation
from .demo_data import MOCK_HEARING, SECONDS_PER_WORD


def build_demo(sample_rate: int = 16000, gap: float = 1.2) -> tuple[np.ndarray, ScriptedEngine, list]:
    """Returns (audio, engine, truth) where truth = [(start, end, voice, role, text), ...]."""
    turns = [(voice, len(text.split()) * SECONDS_PER_WORD) for voice, _role, text in MOCK_HEARING]
    audio, timing = conversation(turns, gap=gap, sample_rate=sample_rate)
    truth = [(s, e, voice, role, text) for (s, e, _), (voice, role, text) in zip(timing, MOCK_HEARING)]
    engine = ScriptedEngine.from_turns([(s, e, text) for s, e, _, _, text in truth], sample_rate=sample_rate)
    return audio, engine, truth
