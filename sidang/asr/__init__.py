from .base import ASREngine, norm_token, words_to_text
from .fake import ScriptedEngine
from .streaming import HypothesisBuffer, StreamingTranscriber


def make_engine(settings, script=None) -> ASREngine:
    cfg = settings.asr
    if cfg.engine == "fake":
        return ScriptedEngine(script or [], sample_rate=settings.audio.sample_rate)
    if cfg.engine == "ctc":
        from .ctc_engine import CTCEngine

        return CTCEngine.from_settings(settings)
    raise ValueError(f"Unknown ASR engine: {cfg.engine}")


__all__ = ["ASREngine", "HypothesisBuffer", "ScriptedEngine", "StreamingTranscriber", "make_engine",
           "norm_token", "words_to_text"]
