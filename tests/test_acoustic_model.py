import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from sidang.asr.ctc_decode import collapse, greedy_text, greedy_words
from sidang.features.tokenizer import CharTokenizer
from sidang.models.conformer import ConformerConfig, build_model, chunk_attention_mask, noam_cosine_lr

TINY = ConformerConfig(d_model=32, n_layers=2, n_heads=2, ff_mult=2, conv_kernel=7, dropout=0.0,
                       subsample_channels=16, time_masks_max=2, freq_width=5)


def test_shapes_and_lengths():
    model = build_model(TINY).eval()
    wave = torch.randn(2, 32000) * 0.1
    lp, olen = model(wave, torch.tensor([32000, 16000]))
    assert lp.shape[0] == 2 and lp.shape[2] == 30
    assert olen.tolist()[0] == lp.shape[1] == 48 and olen.tolist()[1] == 23
    assert torch.allclose(lp.exp().sum(-1), torch.ones(2, lp.shape[1]), atol=1e-4)


def test_padding_does_not_change_output():
    model = build_model(TINY).eval()
    torch.manual_seed(0)
    a = torch.randn(1, 16000) * 0.1
    alone, n = model(a, torch.tensor([16000]))
    padded = torch.cat([a, torch.zeros(1, 8000)], dim=1)
    batch = torch.cat([padded, torch.randn(1, 24000) * 0.1])
    both, m = model(batch, torch.tensor([16000, 24000]))
    assert int(m[0]) == int(n[0])
    assert torch.allclose(alone[0], both[0, : int(n[0])], atol=1e-4)


def test_chunk_mask_and_lr_schedule():
    m = chunk_attention_mask(6, 2, 1, "cpu")
    assert m[5].tolist() == [False, False, True, True, True, True]
    assert m[0].tolist() == [True, True, False, False, False, False]
    assert noam_cosine_lr(0, 1e-3, 10, 100) == pytest.approx(1e-4)
    assert noam_cosine_lr(9, 1e-3, 10, 100) == pytest.approx(1e-3)
    assert noam_cosine_lr(100, 1e-3, 10, 100) == pytest.approx(5e-5)


def test_greedy_decoding_with_timestamps():
    vocab = CharTokenizer().vocab
    path = [0, 4, 4, 0, 5, 1, 1, 0, 5, 5, 0, 5, 0]
    lp = np.full((len(path), 30), -10.0)
    lp[np.arange(len(path)), path] = -0.01
    assert collapse(np.array(path)) == [4, 5, 1, 5, 5]
    assert greedy_text(lp, vocab) == "ab bb"
    words = greedy_words(lp, vocab, space_id=1, frame_s=0.04, offset=1.0)
    assert [w.text for w in words] == ["ab", "bb"]
    assert words[0].start == pytest.approx(1.04) and words[0].end == pytest.approx(1.20)
    assert words[1].start == pytest.approx(1.32) and words[1].end == pytest.approx(1.48)
    assert 0.98 < words[0].prob <= 1.0


def _synthetic_utterance(text: str, rng: np.random.Generator, sr: int = 16000) -> np.ndarray:
    out = []
    for ch in text:
        t = np.arange(int(0.12 * sr)) / sr
        f = 300 + 90 * (ord(ch) - ord("a")) if ch != " " else 0
        out.append(0.3 * np.sin(2 * np.pi * f * t) if f else np.zeros_like(t))
        out.append(np.zeros(int(0.04 * sr)))
    return (np.concatenate(out) + 0.003 * rng.standard_normal(sum(len(o) for o in out))).astype(np.float32)


def test_tiny_model_overfits_five_samples():
    from train.asr import ctc_loss

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    tok = CharTokenizer()
    texts = ["abc", "cab", "bad", "dab ca", "ace"]
    waves = [torch.from_numpy(_synthetic_utterance(t, rng)) for t in texts]
    lengths = torch.tensor([len(w) for w in waves])
    batch = torch.zeros(len(waves), int(lengths.max()))
    for i, w in enumerate(waves):
        batch[i, : len(w)] = w
    targets = torch.cat([torch.tensor(tok.encode(t)) for t in texts])
    tlen = torch.tensor([len(t) for t in texts])

    model = build_model(ConformerConfig(**{**TINY.to_dict(), "freq_masks": 0, "time_masks_max": 0,
                                           "time_mask_ratio": 0.0}))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    for _ in range(300):
        lp, olen = model(batch, lengths)
        loss = ctc_loss(lp, olen, targets, tlen)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
    model.eval()
    lp, olen = model(batch, lengths)
    hyps = [greedy_text(lp[i, : int(olen[i])].detach().numpy(), tok.vocab) for i in range(len(texts))]
    assert hyps == texts, f"loss {float(loss):.3f}: {hyps}"


def test_ctc_engine_round_trip(tmp_path):
    from sidang.asr.ctc_engine import CTCEngine

    tok = CharTokenizer()
    model = build_model(TINY)
    path = tmp_path / "best.pt"
    torch.save({"model": model.state_dict(), "model_config": TINY.to_dict(), "tokenizer": tok.to_dict(),
                "step": 1}, path)
    engine = CTCEngine.from_checkpoint(path, device="cpu")
    words = engine.transcribe(np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1, offset=5.0)
    assert all(w.start >= 5.0 and w.end > w.start for w in words)
    assert engine.transcribe(np.zeros(100, dtype=np.float32)) == []


def test_ctc_engine_beam_decoder(tmp_path):
    from sidang.asr.ctc_engine import CTCEngine

    tok = CharTokenizer()
    model = build_model(TINY)
    path = tmp_path / "best.pt"
    torch.save({"model": model.state_dict(), "model_config": TINY.to_dict(), "tokenizer": tok.to_dict(),
                "step": 1}, path)
    engine = CTCEngine.from_checkpoint(path, device="cpu", decoder="beam", beam_size=4, hotwords="Budiman")
    assert "budiman" in engine.beam.hot.words
    words = engine.transcribe(np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1, offset=2.0)
    assert all(w.start >= 2.0 and w.end > w.start for w in words)
