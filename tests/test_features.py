import numpy as np
import pytest

from sidang.features.tokenizer import CharTokenizer

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from sidang.data.manifest import Entry, write_manifest  # noqa: E402
from sidang.features.augment import WaveAugment, mix_noise, speed_perturb  # noqa: E402
from sidang.features.dataset import ASRDataset, DurationBatchSampler, collate, load_manifests  # noqa: E402
from sidang.features.frontend import LogMel, SpecAugment, frames_for  # noqa: E402


def test_tokenizer_round_trip():
    tok = CharTokenizer()
    assert len(tok) == 30 and tok.blank_id == 0 and tok.vocab[tok.space_id] == " "
    text = "pasal tiga ratus anak-anak jum'at"
    ids = tok.encode(text)
    assert 0 not in ids and tok.decode(ids) == text
    assert tok.encode(text) == ids                                  # deterministic
    assert CharTokenizer.from_dict(tok.to_dict()).vocab == tok.vocab
    with pytest.raises(ValueError):
        tok.encode("Pasal")                                         # must be normalized first


def test_logmel_shapes_and_normalization():
    mel = LogMel(80)
    wave = torch.randn(2, 16000) * 0.1
    lengths = torch.tensor([16000, 8000])
    feats, flen = mel(wave, lengths)
    assert feats.shape == (2, 98, 80)
    assert flen.tolist() == [98, 48] and frames_for(16000) == 98
    valid = feats[0, :98]
    assert abs(float(valid.mean())) < 1e-3 and abs(float(valid.std()) - 1) < 0.05
    assert float(feats[1, 48:].abs().sum()) == 0.0                 # padding stays zero


def test_specaugment_masks_only_in_training():
    aug = SpecAugment()
    feats = torch.ones(3, 200, 80)
    lengths = torch.tensor([200, 150, 100])
    aug.eval()
    assert torch.equal(aug(feats, lengths), feats)
    aug.train()
    out = aug(feats, lengths)
    assert out.shape == feats.shape
    zero = (out == 0).float().mean()
    assert 0.02 < float(zero) < 0.7


def test_speed_perturb_and_noise():
    wave = np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1
    assert abs(len(speed_perturb(wave, 1.1)) - 16000 / 1.1) < 20
    assert abs(len(speed_perturb(wave, 0.9)) - 16000 / 0.9) < 20
    assert speed_perturb(wave, 1.0) is wave
    import random
    noisy = mix_noise(wave, np.ones(4000, dtype=np.float32), snr_db=10.0, rng=random.Random(0))
    snr = 10 * np.log10(np.mean(wave ** 2) / np.mean((noisy - wave) ** 2))
    assert abs(snr - 10.0) < 0.1
    out = WaveAugment(seed=1)(wave)
    assert out.dtype == np.float32 and np.abs(out).max() <= 1.0


def test_duration_batches_respect_budget():
    rng = np.random.default_rng(0)
    durs = list(rng.uniform(1, 20, size=500))
    sampler = DurationBatchSampler(durs, max_batch_seconds=60, seed=3)
    seen = sorted(i for b in sampler for i in b)
    assert seen == list(range(500))
    for b in sampler:
        assert max(durs[i] for i in b) * len(b) <= 60 or len(b) == 1
    first = [list(b) for b in sampler]
    sampler.set_epoch(1)
    assert [list(b) for b in sampler] != first                    # new order each epoch
    sampler.set_epoch(0)
    assert [list(b) for b in sampler] == first                    # but reproducible


def test_dataset_and_collate(tmp_path):
    import soundfile as sf

    tok = CharTokenizer()
    entries = []
    for i, (dur, text) in enumerate([(1.0, "satu"), (1.5, "dua kata")]):
        rel = f"audio/x/{i}.wav"
        (tmp_path / "audio/x").mkdir(parents=True, exist_ok=True)
        sf.write(str(tmp_path / rel), np.zeros(int(dur * 16000), dtype=np.float32), 16000)
        entries.append(Entry(str(i), rel, dur, text))
    write_manifest(tmp_path / "manifests" / "train_x.jsonl", entries)
    loaded, roots = load_manifests([tmp_path / "manifests" / "train_x.jsonl"])
    ds = ASRDataset(loaded, roots, tok)
    wave, wl, targets, tl, idx = collate([ds[0], ds[1]])
    assert wave.shape == (2, 24000) and wl.tolist() == [16000, 24000]
    assert tl.tolist() == [4, 8] and tok.decode(targets[:4].tolist()) == "satu" and idx == [0, 1]
