from .base import ASREngine, norm_token, words_to_text
from .fake import ScriptedEngine
from .streaming import HypothesisBuffer, StreamingTranscriber


def make_engine(settings, script=None) -> ASREngine:
    """Build the engine named in settings.asr.engine."""
    cfg = settings.asr
    if cfg.engine == "fake":
        return ScriptedEngine(script or [], sample_rate=settings.audio.sample_rate)
    if cfg.engine == "faster-whisper":
        from ..text.glossary import HOTWORDS
        from .faster_whisper_engine import FasterWhisperEngine

        return FasterWhisperEngine(cfg.model, cfg.device, cfg.compute_type, cfg.language, cfg.beam_size,
                                   hotwords=HOTWORDS if cfg.use_legal_prompt else None)
    raise ValueError(f"Unknown ASR engine: {cfg.engine}")


__all__ = ["ASREngine", "HypothesisBuffer", "ScriptedEngine", "StreamingTranscriber", "make_engine",
           "norm_token", "words_to_text"]
