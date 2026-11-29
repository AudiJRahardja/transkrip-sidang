import json

import numpy as np
import pytest

from sidang.data.align import TimedWord, ctc_forced_align, cut_segments, turn_windows, word_times
from sidang.data.manifest import Entry, filter_entries, read_manifest, reject_reason, write_manifest
from sidang.data.textnorm import modernize_spelling, normalize_training_text, number_to_words
from sidang.eval.risalah import parse_risalah


@pytest.mark.parametrize("n, words", [
    (0, "nol"), (11, "sebelas"), (19, "sembilan belas"), (100, "seratus"), (110, "seratus sepuluh"),
    (340, "tiga ratus empat puluh"), (1000, "seribu"), (1999, "seribu sembilan ratus sembilan puluh sembilan"),
    (2025, "dua ribu dua puluh lima"), (500_000_000, "lima ratus juta"), (1_100_000, "satu juta seratus ribu"),
])
def test_number_to_words(n, words):
    assert number_to_words(n) == words


@pytest.mark.parametrize("raw, norm", [
    ("Pasal 340 KUHP, ayat (1).", "pasal tiga ratus empat puluh kuhp ayat satu"),
    ("Rp2.500.000", "dua juta lima ratus ribu rupiah"),
    ("Naik 3,5%!", "naik tiga koma lima persen"),
    ("anak-anak pada hari Jum'at ke-2", "anak-anak pada hari jum'at kedua"),
    ("Caf\u00e9 \u2014 na\u00efve \"kutip\" -ok-", "cafe naive kutip ok"),
    ("nomor 021", "nomor nol dua satu"),
])
def test_normalize_training_text(raw, norm):
    assert normalize_training_text(raw) == norm


def test_non_latin_text_is_rejected():
    assert normalize_training_text("日本語") is None
    assert normalize_training_text("...") is None


def test_old_spelling():
    assert modernize_spelling("djam poekoel setengah doea jang tjantik") == "jam pukul setengah dua yang cantik"
    assert normalize_training_text("Njonja itoe", old_spelling=True) == "nyonya itu"


def test_manifest_roundtrip_and_filters(tmp_path):
    entries = [
        Entry("a", "audio/a.wav", 3.0, "saya hadir", "s1", "x"),
        Entry("b", "audio/b.wav", 0.5, "ya", "s1", "x"),
        Entry("c", "audio/c.wav", 25.0, "panjang " * 20, "s2", "x"),
        Entry("d", "audio/d.wav", 2.0, "a" * 100, "s2", "x"),
        Entry("e", "audio/e.wav", 3.0, "Saya!", "s3", "x"),
    ]
    path = tmp_path / "manifests" / "train_x.jsonl"
    write_manifest(path, entries)
    back = read_manifest(path)
    assert back == entries
    stats = {}
    assert [e.id for e in filter_entries(back, stats=stats)] == ["a"]
    assert stats == {"kept": 1, "too_short": 1, "too_long": 1, "too_fast": 1, "invalid_chars": 1}
    assert reject_reason(entries[0]) is None


def _wav(path, seconds, sr=48000):
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * sr)) / sr
    sf.write(str(path), (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr)


def test_prepare_folder_dataset(tmp_path):
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("torchaudio")
    from sidang.data.prepare import main

    raw = tmp_path / "raw" / "kelas"
    for split, items in {"train": [("u1", "Sidang dibuka.", 2.0), ("u2", "Ada 2 saksi.", 2.5),
                                   ("u3", "Kalimat uji.", 2.0)],
                         "test": [("t1", "Kalimat uji.", 2.0)]}.items():
        for stem, text, dur in items:
            _wav(raw / split / f"{stem}.wav", dur)
            (raw / split / f"{stem}.txt").write_text(text, encoding="utf-8")
    (raw / "train" / "speakers.tsv").write_text("u1\tA\nu2\tB\n", encoding="utf-8")

    main(["--dataset", "folder:kelas", "--data-root", str(tmp_path), "--workers", "1"])

    train = read_manifest(tmp_path / "manifests" / "train_kelas.jsonl")
    assert [(e.text, e.speaker) for e in train] == [("sidang dibuka", "A"), ("ada dua saksi", "B")]
    wav = tmp_path / train[0].path
    data, sr = sf.read(str(wav))
    assert sr == 16000 and data.ndim == 1 and abs(len(data) / sr - 2.0) < 0.01
    assert abs(train[0].duration - 2.0) < 0.01
    stats = json.loads((tmp_path / "manifests" / "stats.json").read_text(encoding="utf-8"))
    assert stats["train_kelas"]["utterances"] == 2 and stats["test_kelas"]["utterances"] == 1


def _posteriors(frames_per_token: list[tuple[int, int]], vocab: int = 5, sharp: float = 8.0) -> np.ndarray:
    rows = []
    for tok, n in frames_per_token:
        for _ in range(n):
            logits = np.zeros(vocab)
            logits[tok] = sharp
            rows.append(logits - np.log(np.exp(logits).sum()))
    return np.array(rows)


def test_forced_align_finds_token_positions():
    lp = _posteriors([(0, 3), (1, 2), (0, 2), (2, 3), (0, 1), (2, 2), (0, 2)])
    spans, score = ctc_forced_align(lp, [1, 2, 2])
    assert [(s.token, s.start, s.end) for s in spans] == [(1, 3, 4), (2, 7, 9), (2, 11, 12)]
    assert score > -0.1


def test_forced_align_score_drops_when_text_is_wrong():
    lp = _posteriors([(0, 3), (1, 4), (0, 3), (2, 4), (0, 3)])
    _, good = ctc_forced_align(lp, [1, 2])
    _, bad = ctc_forced_align(lp, [3, 4])
    assert bad < good - 1.0


def test_forced_align_rejects_too_short_audio():
    with pytest.raises(ValueError):
        ctc_forced_align(_posteriors([(1, 1), (2, 1)]), [1, 1, 2])


def test_word_times_and_segments():
    lp = _posteriors([(0, 2), (1, 2), (2, 2), (3, 3), (2, 2), (0, 30), (3, 1), (1, 3), (0, 2)])
    targets = [1, 2, 3, 2, 3, 1]
    spans, _ = ctc_forced_align(lp, targets)
    words = word_times(spans, targets, space_id=3, id_to_char={1: "a", 2: "b"}, frame_s=0.04, offset=10.0)
    assert [w.text for w in words] == ["ab", "b", "a"]
    assert words[0].start == pytest.approx(10.08) and words[2].start > words[1].end + 1.0

    long_turn = [TimedWord(f"w{i}", i * 1.0, i * 1.0 + 0.6, -0.1) for i in range(30)]
    segs = cut_segments(long_turn, min_s=5, max_s=12)
    assert all(s.duration <= 12 + 0.3 for s in segs)
    assert " ".join(s.text for s in segs) == " ".join(w.text for w in long_turn)


def test_turn_windows_from_risalah():
    text = """
1. KETUA: SUHARTOYO [00:10]
     Sidang dibuka.
2. KUASA HUKUM PEMOHON: BUDI [00:40]
     Terima kasih, Yang Mulia.
"""
    turns = parse_risalah(text)
    windows = turn_windows(turns, audio_duration=60.0, margin_s=2.0)
    assert [(s, e) for s, e, _ in windows] == [(8.0, 42.0), (38.0, 60.0)]


def test_mk_locate_finds_garbled_phrase_in_transcript():
    from sidang.data.court_align import locate

    ref = ("baik sidang dibuka dan terbuka untuk umum silakan pemohon memperkenalkan diri terima kasih yang mulia "
           "kami kuasa hukum pemohon hadir pada hari ini").split()
    hyp = "silakan pemohun memperkenalkan diri terimakasih yang mulia".split()
    m = locate(hyp, ref)
    assert " ".join(ref[m.start:m.end]) == "silakan pemohon memperkenalkan diri terima kasih yang mulia"


def test_mk_segment_hyp_cuts_at_pauses():
    from sidang.data.court_align import segment_hyp

    words = [TimedWord(f"w{i}", i * 0.5, i * 0.5 + 0.4, 1.0) for i in range(10)]
    words += [TimedWord(f"v{i}", 10 + i * 0.5, 10 + i * 0.5 + 0.4, 1.0) for i in range(10)]
    segs = segment_hyp(words, min_s=4.0, max_s=20.0, pause_s=0.3)
    assert [len(s) for s in segs] == [10, 10]
