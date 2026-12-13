import json

import pytest
from fastapi.testclient import TestClient

from sidang.api import create_app
from sidang.audio import float32_to_pcm16, iter_chunks
from sidang.config import load_settings
from sidang.demo import build_demo
from sidang.speakers import SpectralEmbedder
from sidang.storage import Repository


@pytest.fixture
def client():
    settings = load_settings(overrides={"asr": {"engine": "fake"}}, env={})
    app = create_app(settings, embedder=SpectralEmbedder(), repo=Repository(), demo=True)
    return TestClient(app)


def stream_demo(client, sid):
    audio, _, truth = build_demo()
    events = []
    with client.websocket_connect(f"/ws/sessions/{sid}/live") as ws:
        assert ws.receive_json()["type"] == "ready"
        for chunk in iter_chunks(audio, chunk_ms=1000):
            ws.send_bytes(float32_to_pcm16(chunk))
        ws.send_text(json.dumps({"type": "stop"}))
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] == "stopped":
                break
    return events, truth


def test_live_session_end_to_end(client):
    sid = client.post("/api/sessions", json={"case_number": "123/Pid.Sus/2025/PN Contoh"}).json()["id"]
    events, truth = stream_demo(client, sid)
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == len(truth)

    utts = client.get(f"/api/sessions/{sid}/utterances").json()
    assert len(utts) == len(truth)
    assert client.get(f"/api/sessions/{sid}").json()["status"] == "ended"

    speakers = {s["label"]: s for s in client.get(f"/api/sessions/{sid}/speakers").json()}
    assert speakers[utts[0]["speaker"]]["suggested_role"] == "Hakim Ketua"

    label = utts[2]["speaker"]
    assert client.put(f"/api/sessions/{sid}/speakers/{label}", json={"role": "Terdakwa"}).status_code == 200
    assert client.patch(f"/api/utterances/{utts[2]['id']}", json={"text": "Sehat, Yang Mulia."}).status_code == 200
    fixed = client.get(f"/api/sessions/{sid}/utterances").json()[2]
    assert fixed["text"] == "Sehat, Yang Mulia." and fixed["edited"] and fixed["role"] == "Terdakwa"

    summary = client.post(f"/api/sessions/{sid}/summary?engine=extractive").json()
    assert summary["next_hearing"]["text"].startswith("hari Senin")
    assert summary["markdown"].startswith("# Ringkasan Sidang")
    assert client.get(f"/api/sessions/{sid}").json()["summary"]["kind"] == "extractive"


def test_validation_errors(client):
    assert client.get("/api/sessions/999").status_code == 404
    sid = client.post("/api/sessions", json={}).json()["id"]
    assert client.put(f"/api/sessions/{sid}/speakers/S1", json={"role": "Raja"}).status_code == 422
    assert client.post(f"/api/sessions/{sid}/summary?engine=magic").status_code == 422


def test_demo_audio_and_page(client):
    assert len(client.get("/api/demo/audio").content) > 16000
    assert "Transkrip Sidang" in client.get("/").text
    assert client.get("/api/info").json()["demo"] is True


def test_live_audio_saved_and_playable(client):
    sid = client.post("/api/sessions", json={}).json()["id"]
    assert client.get(f"/api/sessions/{sid}").json()["has_audio"] is False
    assert client.get(f"/api/sessions/{sid}/audio").status_code == 404
    events, _ = stream_demo(client, sid)
    assert client.get(f"/api/sessions/{sid}").json()["has_audio"] is True
    res = client.get(f"/api/sessions/{sid}/audio")
    assert res.status_code == 200 and res.headers["content-type"].startswith("audio/")
    assert res.content[:4] == b"RIFF"
    part = client.get(f"/api/sessions/{sid}/audio", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100
    # waktu mulai tiap ucapan tersedia untuk loncat saat diklik
    utts = client.get(f"/api/sessions/{sid}/utterances").json()
    assert all("start" in u for u in utts) and utts[0]["start"] <= utts[1]["start"]
    client.delete(f"/api/sessions/{sid}")
    assert not list(client.app.state.audio_dir.glob(f"{sid}.*"))


def test_upload_keeps_original_audio(client):
    sid = client.post("/api/sessions", json={}).json()["id"]
    audio, _, _ = build_demo()
    import io, wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(float32_to_pcm16(audio))
    r = client.post(f"/api/sessions/{sid}/upload", content=buf.getvalue(), headers={"Content-Type": "audio/wav"})
    assert r.status_code == 200
    res = client.get(f"/api/sessions/{sid}/audio")
    assert res.status_code == 200 and res.content == buf.getvalue()
    assert res.headers["content-type"].startswith("audio/")
