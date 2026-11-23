from sidang.audio.synth import voice
from sidang.diarization import OnlineSpeakerClustering, RoleSuggester, SpectralEmbedder, relabel_by_overlap, score_text
from sidang.models import Utterance


def test_online_clustering_tracks_three_speakers():
    emb = SpectralEmbedder()
    clus = OnlineSpeakerClustering(threshold=0.6)
    order = ["A", "B", "A", "C", "B", "A", "C"]
    labels = [clus.assign(emb(voice(1.5, spk, seed=i)))[0] for i, spk in enumerate(order)]
    assert labels == ["S1", "S2", "S1", "S3", "S2", "S1", "S3"]


def test_max_speakers_reuses_nearest():
    emb = SpectralEmbedder()
    clus = OnlineSpeakerClustering(threshold=0.99, max_speakers=2)
    for i, spk in enumerate("ABC"):
        clus.assign(emb(voice(1.0, spk, seed=i)))
    assert len(clus.centroids) == 2


def test_relabel_by_overlap():
    utts = [Utterance(0, 2, "a"), Utterance(2.5, 4, "b"), Utterance(4.5, 6, "c")]
    turns = [(0, 2.2, "SPEAKER_07"), (2.2, 4.2, "SPEAKER_02"), (4.2, 6, "SPEAKER_07")]
    relabel_by_overlap(utts, turns)
    assert [u.speaker for u in utts] == ["S1", "S2", "S1"]


def test_role_cues():
    assert score_text("Sidang perkara pidana nomor 12 dibuka dan terbuka untuk umum")["Hakim Ketua"] > 3
    assert score_text("Demi Allah saya bersumpah akan menerangkan yang sebenarnya")["Saksi"] >= 3
    s = score_text("Keberatan, Yang Mulia, pertanyaan itu menjerat")
    assert s["Penasihat Hukum"] > 0 and s["Hakim Ketua"] < 0


def test_role_suggester_one_presiding_judge():
    rs = RoleSuggester()
    rs.update("S1", "Sidang dibuka dan dinyatakan terbuka untuk umum. Saudara terdakwa, apakah saudara sehat?")
    rs.update("S4", "Sidang kita skors sebentar. Sidang ditunda sampai minggu depan.")
    rs.update("S2", "Kami penuntut umum siap membacakan surat dakwaan, Yang Mulia.")
    rs.update("S3", "Saya bersumpah. Saya kenal dengan terdakwa.")
    rs.update("S5", "Baik.")
    roles = rs.suggest_all()
    assert roles["S1"][0] == "Hakim Ketua"
    assert roles["S4"][0] == "Hakim Anggota"
    assert roles["S2"][0] == "Penuntut Umum"
    assert roles["S3"][0] == "Saksi"
    assert "S5" not in roles
