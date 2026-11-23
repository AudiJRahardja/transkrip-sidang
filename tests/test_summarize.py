import pytest

from sidang.summarize import summarize, summary_to_markdown


def test_structured_summary(hearing):
    s = summarize(hearing, engine="structured")
    assert s.agenda == ["Pemeriksaan saksi"]
    assert set(s.parties) == {"Hakim Ketua", "Penuntut Umum", "Penasihat Hukum", "Saksi", "Terdakwa"}
    assert "19 Januari 2026" in s.next_hearing.text and "09.30" in s.next_hearing.text
    assert any("Keberatan ditolak" in d.text for d in s.decisions)
    pasal = [r["text"] for r in s.legal_refs["pasal"]]
    assert "Pasal 2 ayat (1) Undang-Undang Nomor 31 Tahun 1999" in pasal
    assert s.legal_refs["uang"][0] == {"text": "Rp500.000.000", "sources": [9]}


def test_every_point_has_valid_sources(hearing):
    s = summarize(hearing, engine="extractive")
    ids = {u.id for u in hearing}
    points = s.overview + s.decisions + [p for v in s.key_points.values() for p in v]
    assert points and all(p.sources and set(p.sources) <= ids for p in points)
    assert 3 <= len(s.overview) <= 8


def test_markdown_render(hearing):
    md = summary_to_markdown(summarize(hearing, engine="extractive"))
    assert md.startswith("# Ringkasan Sidang (DRAF)") and "Panitera Pengganti" in md


def test_unknown_engine_is_rejected(hearing):
    with pytest.raises(ValueError):
        summarize(hearing, engine="llm")
