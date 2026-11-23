import json

import httpx

from sidang.summarize import LLMSummarizer, summarize, summary_to_markdown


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


def _mock_llm(reply: dict):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["messages"][0]["role"] == "system"
        assert "[9] (Saksi)" in body["messages"][1]["content"]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_llm_points_without_valid_source_are_dropped(hearing):
    reply = {"ringkasan": [
        {"poin": "Saksi menyerahkan Rp500.000.000 kepada terdakwa.", "sumber": [9, 10]},
        {"poin": "Terdakwa mengaku bersalah.", "sumber": []},          # no source -> dropped
        {"poin": "Hakim marah.", "sumber": [999]},                     # fake line -> dropped
    ]}
    llm = LLMSummarizer("http://llm.local/v1", "test", client=_mock_llm(reply))
    s = summarize(hearing, engine="llm", llm=llm)
    assert s.engine == "llm"
    assert [p.text for p in s.overview] == ["Saksi menyerahkan Rp500.000.000 kepada terdakwa."]


def test_llm_failure_falls_back_to_extractive(hearing):
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    s = summarize(hearing, engine="llm", llm=LLMSummarizer("http://x/v1", "m", client=client))
    assert s.engine == "extractive" and s.overview
    assert any("tidak tersedia" in w for w in s.warnings)


def test_llm_map_reduce_for_long_hearing(hearing):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json={"choices": [{"message": {"content":
               '{"ringkasan": [{"poin": "Poin.", "sumber": [1]}]}'}}]})
    llm = LLMSummarizer("http://x/v1", "m", chunk_chars=500, client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert llm.summarize(hearing)
    assert len(calls) > 2   # several parts + one combine step
