import io
import json

from sidang.export import export, to_srt
from sidang.models import SessionInfo
from sidang.summarize import summarize

INFO = SessionInfo(case_number="123/Pid.Sus/2025/PN Contoh", court="Pengadilan Negeri Contoh",
                   agenda="Pemeriksaan saksi", started_at="2026-01-12T09:00:00")


def test_txt_and_srt(hearing):
    txt = export("txt", INFO, hearing).decode()
    assert "123/Pid.Sus/2025/PN Contoh" in txt and "Hakim Ketua: Sidang perkara" in txt
    srt = to_srt(hearing)
    assert srt.startswith("1\n00:00:00,500 --> ")
    assert srt.count(" --> ") == len(hearing)


def test_json_roundtrip(hearing):
    s = summarize(hearing, engine="extractive").to_dict()
    data = json.loads(export("json", INFO, hearing, summary=s))
    assert len(data["utterances"]) == 16 and data["summary"]["agenda"] == ["Pemeriksaan saksi"]


def test_docx_contains_record(hearing):
    from docx import Document
    raw = export("docx", INFO, hearing, summary=summarize(hearing, engine="extractive").to_dict())
    doc = Document(io.BytesIO(raw))
    text = "\n".join(p.text for p in doc.paragraphs)
    assert "BERITA ACARA SIDANG" in text and "DRAF" in text
    assert "HAKIM KETUA: Sidang perkara pidana nomor 123" in text
    assert "Sidang berikutnya: hari Senin tanggal 19 Januari 2026" in text
    cells = [c.text for t in doc.tables for row in t.rows for c in row.cells]
    assert any("Panitera Pengganti" in c for c in cells)
