import numpy as np

from sidang.asr import HypothesisBuffer, ScriptedEngine, StreamingTranscriber, words_to_text
from sidang.models import Word

SR = 16000


def w(s, e, t):
    return Word(s, e, t)


def test_local_agreement_commits_only_agreed_prefix():
    hb = HypothesisBuffer()
    hb.insert([w(0, .5, "Sidang"), w(.5, 1, "dibu")])
    assert hb.flush() == []                                   # nothing to compare with yet
    hb.insert([w(0, .5, "Sidang"), w(.5, 1, "dibuka"), w(1, 1.4, "dan")])
    committed = hb.flush()
    assert [x.text for x in committed] == ["Sidang"]           # "dibu" != "dibuka"
    hb.insert([w(.5, 1, "dibuka"), w(1, 1.4, "dan"), w(1.4, 2, "terbuka")])
    assert [x.text for x in hb.flush()] == ["dibuka", "dan"]


def test_repeated_words_after_commit_are_dropped():
    hb = HypothesisBuffer()
    hb.insert([w(0, .5, "Yang"), w(.5, 1, "Mulia")])
    hb.flush()
    hb.insert([w(0, .5, "Yang"), w(.5, 1, "Mulia")])
    hb.flush()
    # model repeats "Mulia" with a slightly shifted time
    hb.insert([w(.8, 1.05, "Mulia"), w(1.2, 1.6, "izin")])
    assert [x.text for x in hb.new] == ["izin"]


def test_real_repeated_word_is_kept():
    hb = HypothesisBuffer()
    for _ in range(2):
        hb.insert([w(0, .5, "sesuai"), w(.5, 1, "undang")])
        hb.flush()
    hb.insert([w(1.0, 1.4, "undang"), w(1.4, 1.8, "nomor")])
    assert [x.text for x in hb.new] == ["undang", "nomor"]


def test_streaming_transcriber_reconstructs_sentence():
    sentence = "Saudara saksi apakah Saudara kenal dengan terdakwa"
    engine = ScriptedEngine.from_turns([(0.0, 4.0, sentence)])
    st = StreamingTranscriber(engine, buffer_trim_s=2.0)
    audio = np.zeros(int(5 * SR), dtype=np.float32)
    committed_over_time = []
    for i in range(0, len(audio), SR // 2):
        st.insert_audio(audio[i:i + SR // 2])
        new, tentative = st.process()
        committed_over_time += new
    # committed words never contain the garbled partial guesses
    assert all(x.text in sentence.split() for x in committed_over_time)
    final = st.finish()
    assert words_to_text(final) == sentence
    assert st.offset > 0  # buffer was trimmed during the long sentence


def test_history_used_as_prompt():
    engine = ScriptedEngine.from_turns([(0, 1, "satu dua")])
    st = StreamingTranscriber(engine, base_prompt="Sidang.")
    st.insert_audio(np.zeros(SR * 2, dtype=np.float32))
    st.finish()
    st.reset(2.0)
    assert st.prompt().startswith("Sidang.") and "satu dua" in st.prompt()
