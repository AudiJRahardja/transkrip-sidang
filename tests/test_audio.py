import shutil
import subprocess

import numpy as np
import pytest

from sidang.audio import EnergyVAD, UtteranceSegmenter, float32_to_pcm16, iter_chunks, load_audio, pcm16_to_float32
from sidang.audio.synth import conversation, silence, voice


def test_pcm_roundtrip():
    x = np.linspace(-0.9, 0.9, 1000, dtype=np.float32)
    y = pcm16_to_float32(float32_to_pcm16(x))
    assert np.max(np.abs(x - y)) < 1e-3


def test_energy_vad_separates_voice_and_silence():
    vad = EnergyVAD()
    for _ in range(4):
        vad.is_speech(silence(0.5))
    assert vad.is_speech(voice(0.5)) > 0.8
    assert vad.is_speech(silence(0.5, seed=9)) < 0.2


def test_segmenter_finds_each_turn():
    audio, truth = conversation([("A", 2.0), ("B", 1.5), ("A", 2.5)])
    seg = UtteranceSegmenter(EnergyVAD(), min_silence_ms=800)
    events = []
    for chunk in iter_chunks(audio, chunk_ms=100):
        events += seg.push(chunk)[1]
    events += seg.flush()
    starts = [e.time for e in events if e.kind == "start"]
    ends = [e.time for e in events if e.kind == "end"]
    assert len(starts) == len(ends) == 3
    for (s, e, _), hs, he in zip(truth, starts, ends):
        assert abs(hs - s) < 0.35
        assert abs(he - e) < 0.35


def test_long_monologue_is_cut():
    audio, _ = conversation([("A", 7.0)])
    seg = UtteranceSegmenter(EnergyVAD(), max_utterance_s=3.0)
    events = []
    for chunk in iter_chunks(audio, chunk_ms=100):
        events += seg.push(chunk)[1]
    assert sum(e.kind == "end" for e in events) >= 2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_load_audio_with_ffmpeg(tmp_path):
    wav = tmp_path / "t.wav"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                    "-ar", "44100", str(wav)], check=True)
    audio = load_audio(wav)
    assert abs(len(audio) - 16000) < 200
    assert audio.dtype == np.float32


def test_long_resample_matches_one_pass():
    import torch
    import torchaudio.functional as AF

    from sidang.data.audio_io import resample

    x = np.random.default_rng(0).standard_normal(48000 * 130).astype(np.float32) * 0.1
    whole = AF.resample(torch.from_numpy(x), 48000, 16000).numpy()
    np.testing.assert_allclose(resample(x, 48000, 16000), whole, atol=1e-6)
