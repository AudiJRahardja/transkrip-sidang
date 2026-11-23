from sidang.audio import iter_chunks
from sidang.config import load_settings
from sidang.demo import build_demo
from sidang.diarization import SpectralEmbedder
from sidang.pipeline import LivePipeline
from sidang.storage import Repository
from sidang.models import SessionInfo


def run_demo(chunk_ms=250, on_final=None):
    settings = load_settings(overrides={"asr": {"engine": "fake"}}, env={})
    audio, engine, truth = build_demo()
    pipe = LivePipeline(settings, engine, SpectralEmbedder(), on_final=on_final)
    events = []
    for chunk in iter_chunks(audio, chunk_ms=chunk_ms):
        events += pipe.feed(chunk)
    events += pipe.close()
    return pipe, events, truth


def test_every_turn_becomes_one_clean_utterance():
    pipe, events, truth = run_demo()
    finals = [e["utterance"] for e in events if e["type"] == "final"]
    assert len(finals) == len(truth)
    assert finals[0]["text"].startswith("Sidang perkara pidana nomor 123")
    assert "Rp500.000.000" in finals[8]["text"]
    assert "Pasal 2 ayat (1) Undang-Undang Nomor 31 Tahun 1999" in finals[12]["text"]
    for f, (s, e, *_rest) in zip(finals, truth):
        assert abs(f["start"] - s) < 0.4


def test_speakers_are_consistent_and_roles_suggested():
    pipe, events, truth = run_demo()
    finals = [e["utterance"] for e in events if e["type"] == "final"]
    voice_to_label = {}
    for f, (_s, _e, voice, *_r) in zip(finals, truth):
        voice_to_label.setdefault(voice, f["speaker"])
        assert voice_to_label[voice] == f["speaker"]
    assert len(set(voice_to_label.values())) == 5
    suggested = {label: role for label, (role, _c) in pipe.suggested.items()}
    true_role = {voice: role for _s, _e, voice, role, _t in truth}
    for voice, label in voice_to_label.items():
        assert suggested.get(label) == true_role[voice]


def test_partials_arrive_before_finals():
    _, events, _ = run_demo()
    first_final = next(i for i, e in enumerate(events) if e["type"] == "final")
    assert any(e["type"] == "partial" and e["committed"] for e in events[:first_final])


def test_small_browser_frames_work_too():
    _, events, truth = run_demo(chunk_ms=128)
    assert sum(e["type"] == "final" for e in events) == len(truth)


def test_finals_are_saved_with_repository():
    repo = Repository()
    sid = repo.create_session(SessionInfo(case_number="123/Pid.Sus/2025/PN Contoh"))
    run_demo(on_final=lambda u: repo.add_utterance(sid, u))
    utts = repo.list_utterances(sid)
    assert len(utts) == 16 and utts[0].id is not None
    repo.upsert_speaker(sid, utts[0].speaker, role="Hakim Ketua")
    assert repo.list_utterances(sid)[0].role == "Hakim Ketua"
    repo.update_utterance(utts[1].id, text="Teks diperbaiki panitera.")
    assert repo.list_utterances(sid)[1].edited
