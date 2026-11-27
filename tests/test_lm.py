import math
import random

import numpy as np
import pytest

from sidang.asr.ctc_decode import greedy_text
from sidang.asr.decoder import BeamDecoder, Hotwords
from sidang.lm.corpus import LeakFilter, clean_wikitext, split_sentences
from sidang.lm.ngram import NGramLM, build_vocab, encode_corpus, read_arpa, train_kneser_ney

VOCAB = ["_", " ", "'", "-"] + list("abcdefghijklmnopqrstuvwxyz")


def toy_lm(order=3):
    random.seed(0)
    words = "saya punya laptop majelis hakim sidang ditutup terdakwa saksi hadir".split()
    sents = [" ".join(random.choice(words) for _ in range(random.randint(2, 7))) for _ in range(2000)]
    sents += ["majelis hakim sidang ditutup"] * 300
    vocab = build_vocab(sents, min_count=1)
    return train_kneser_ney(encode_corpus(sents, vocab), vocab, order, log=lambda *a: None)


@pytest.mark.parametrize("order", [2, 3])
def test_probabilities_sum_to_one(order):
    lm = toy_lm(order)
    for hist in [(lm.bos,), (lm.word_id("majelis"), lm.word_id("hakim")), (lm.word_id("nothing"),)]:
        total = sum(10 ** lm.log10_prob(hist, i) for i in range(len(lm.vocab)) if i != lm.bos)
        assert total == pytest.approx(1.0, abs=1e-6)


def test_seen_phrase_is_likely():
    lm = toy_lm()
    h = (lm.word_id("majelis"), lm.word_id("hakim"))
    assert lm.log10_prob(h, lm.word_id("sidang")) > lm.log10_prob(h, lm.word_id("laptop"))


def test_save_load_and_arpa_round_trip(tmp_path):
    lm = toy_lm()
    sents = ["majelis hakim sidang ditutup", "saksi hadir"]
    lm.save(tmp_path / "lm")
    lm.write_arpa(tmp_path / "lm.arpa")
    assert NGramLM.load(tmp_path / "lm").perplexity(sents) == pytest.approx(lm.perplexity(sents), rel=1e-5)
    assert read_arpa(tmp_path / "lm.arpa").perplexity(sents) == pytest.approx(lm.perplexity(sents), rel=1e-4)


def peaked(text, frames_per_char=3, sharp=8.0):
    rows = []
    for ch in text:
        for k in range(frames_per_char):
            row = np.full(len(VOCAB), -sharp)
            row[VOCAB.index(ch) if k == 0 else 0] = 0.0
            rows.append(row)
    lp = np.array(rows)
    return lp - np.log(np.exp(lp).sum(axis=1, keepdims=True))


def test_beam_matches_greedy_on_clear_input():
    lp = peaked("majelis hakim")
    dec = BeamDecoder(VOCAB, 0, beam_size=8)
    assert dec.text(lp) == greedy_text(lp, VOCAB, 0) == "majelis hakim"


def test_beam_keeps_double_letters():
    lp = peaked("saat")
    assert BeamDecoder(VOCAB, 0, beam_size=8).text(lp) == "saat"


def ambiguous(first, second, weight_first=0.55):
    rows = []
    for a, b in zip(first, second):
        row = np.full(len(VOCAB), -12.0)
        if a == b:
            row[VOCAB.index(a)] = 0.0
        else:
            row[VOCAB.index(a)] = math.log(weight_first)
            row[VOCAB.index(b)] = math.log(1 - weight_first)
        rows.append(row)
        blank = np.full(len(VOCAB), -12.0)
        blank[0] = 0.0
        rows.append(blank)
    return np.array(rows)


def test_language_model_fixes_a_word():
    lm = toy_lm()
    lp = ambiguous("majelis hakim sidang ditutuq", "majelis hakim sidang ditutup", 0.6)
    plain = BeamDecoder(VOCAB, 0, beam_size=8).text(lp)
    with_lm = BeamDecoder(VOCAB, 0, beam_size=8, lm=lm, lm_weight=1.0, word_bonus=0.5).text(lp)
    assert plain.endswith("ditutuq")
    assert with_lm == "majelis hakim sidang ditutup"


def test_hotword_bonus_prefers_listed_name():
    lp = ambiguous("saksi budiman", "saksi budimen", 0.6)
    assert BeamDecoder(VOCAB, 0, beam_size=8).text(lp) == "saksi budiman"
    hot = Hotwords.from_text("Budimen", bonus=3.0)
    assert BeamDecoder(VOCAB, 0, beam_size=8, hotwords=hot).text(lp) == "saksi budimen"


def test_word_timestamps_follow_frames():
    lp = peaked("ya saya", frames_per_char=2)
    words = BeamDecoder(VOCAB, 0, beam_size=4).words(lp, frame_s=0.04)
    assert [w.text for w in words] == ["ya", "saya"]
    assert words[0].start == pytest.approx(0.0)
    assert words[1].start > words[0].end - 1e-9


def test_wikitext_cleaning():
    raw = "'''Jakarta''' adalah [[ibu kota|ibukota]] [[Indonesia]].{{cite web|x=1}}<ref>sumber</ref> Kota ini besar."
    text = clean_wikitext(raw)
    assert split_sentences(text) == ["Jakarta adalah ibukota Indonesia.", "Kota ini besar."]


def test_leak_filter_drops_test_sentences():
    leak = LeakFilter(["saya punya laptop baru di rumah ini"], n=4)
    assert not leak.ok("saya punya laptop baru di rumah ini")
    assert not leak.ok("kemarin saya punya laptop baru")
    assert leak.ok("laptop saya baru")


def test_language_model_does_not_glue_words_into_unknown_word():
    sents = ["sudah terlambat", "sudah lama", "terlambat lagi", "kami sudah datang"] * 30
    sents += [" ".join("rare" + "abcdefghij"[i % 10] + "abcdefghij"[i // 10 % 10] + "abcdefghij"[i // 100]
                       for _ in range(1)) for i in range(600)]
    vocab = build_vocab(sents, min_count=2)
    lm = train_kneser_ney(encode_corpus(sents, vocab), vocab, 3, log=lambda *a: None)
    lp = peaked("sudah terlambat")
    space = VOCAB.index(" ")
    for i in [i for i, row in enumerate(lp) if row.argmax() == space]:
        lp[i] = np.log(np.full(len(VOCAB), 1e-6))
        lp[i, space] = math.log(0.3)
        lp[i, 0] = math.log(0.7)
    dec = BeamDecoder(VOCAB, 0, beam_size=8, lm=lm, lm_weight=1.0, word_bonus=0.0)
    assert dec.text(lp) == "sudah terlambat"
