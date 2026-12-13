from __future__ import annotations

import argparse
import json
import mimetypes
import shutil
import tempfile
import threading
import wave
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..audio import float32_to_pcm16, iter_chunks, load_audio, pcm16_to_float32
from ..config import load_settings
from ..speakers import make_embedder
from ..export import MEDIA, export
from ..models import ROLES, SessionInfo
from ..pipeline import LivePipeline
from ..storage import Repository
from ..summary import ENGINES as SUMMARY_ENGINES
from ..summary import summarize, summary_to_markdown

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

# Tipe MIME -> ekstensi untuk rekaman yang diunggah. Selain ini disimpan sebagai .audio.
AUDIO_EXT = {"audio/mpeg": ".mp3", "audio/mp3": ".mp3", "audio/wav": ".wav", "audio/x-wav": ".wav",
             "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/aac": ".aac", "audio/ogg": ".ogg",
             "audio/webm": ".webm", "audio/flac": ".flac", "video/mp4": ".mp4", "video/webm": ".webm"}


class LockedEngine:
    def __init__(self, engine):
        self.engine = engine
        self.lock = threading.Lock()

    def transcribe(self, audio, offset=0.0, prompt=None):
        with self.lock:
            return self.engine.transcribe(audio, offset=offset, prompt=prompt)


class SessionIn(BaseModel):
    case_number: str = ""
    title: str = ""
    court: str = ""
    agenda: str = ""


class UtterancePatch(BaseModel):
    text: str | None = None
    speaker: str | None = None


class SpeakerPatch(BaseModel):
    role: str | None = None
    display_name: str | None = None


def create_app(settings=None, engine=None, embedder=None, repo: Repository | None = None,
               demo: bool = False) -> FastAPI:
    settings = settings or load_settings()
    app = FastAPI(title="Transkrip Sidang", version="0.1.0")
    app.state.settings = settings
    app.state.repo = repo or Repository(settings.storage.db_path)
    app.state.demo = demo
    app.state.demo_audio = None
    app.state.live: dict[int, LivePipeline] = {}
    db_file = str(getattr(app.state.repo, "path", ":memory:"))
    audio_dir = (Path(tempfile.mkdtemp(prefix="sidang-audio-")) if db_file == ":memory:"
                 else Path(db_file).parent / "audio")
    app.state.audio_dir = audio_dir

    if demo:
        from ..demo import build_demo
        app.state.demo_audio, demo_engine, _ = build_demo(settings.audio.sample_rate)
        engine = engine or demo_engine
    app.state._engine = LockedEngine(engine) if engine is not None else None
    app.state._embedder = embedder

    def get_engine():
        if app.state._engine is None:
            from ..asr import make_engine
            app.state._engine = LockedEngine(make_engine(settings))
        return app.state._engine

    def get_embedder():
        if app.state._embedder is None:
            app.state._embedder = make_embedder(settings)
        return app.state._embedder

    def repo_() -> Repository:
        return app.state.repo

    def need_session(sid: int) -> SessionInfo:
        info = repo_().get_session(sid)
        if info is None:
            raise HTTPException(404, "Sesi tidak ditemukan")
        return info

    def audio_file(sid: int) -> Path | None:
        if not audio_dir.exists():
            return None
        return next(iter(sorted(audio_dir.glob(f"{sid}.*"))), None)

    def clear_audio(sid: int) -> None:
        for f in audio_dir.glob(f"{sid}.*") if audio_dir.exists() else []:
            f.unlink(missing_ok=True)

    def new_pipeline(sid: int) -> LivePipeline:
        roles = {s["label"]: s["role"] for s in repo_().list_speakers(sid) if s["role"]}
        return LivePipeline(settings, get_engine(), get_embedder(),
                            on_final=lambda u: repo_().add_utterance(sid, u), known_roles=roles)

    def store_speaker_events(sid: int, events: list[dict]) -> None:
        for ev in events:
            if ev["type"] == "speaker" and ev.get("suggested_role"):
                repo_().upsert_speaker(sid, ev["label"], suggested_role=ev["suggested_role"],
                                       confidence=ev["confidence"])

    @app.get("/api/info")
    def info():
        return {"roles": ROLES, "demo": app.state.demo, "asr_engine": "demo" if demo else settings.asr.engine,
                "asr_model": settings.asr.checkpoint, "summary_engines": list(SUMMARY_ENGINES)}

    @app.post("/api/sessions")
    def create_session(body: SessionIn):
        sid = repo_().create_session(SessionInfo(**body.model_dump()))
        return repo_().get_session(sid).__dict__

    @app.get("/api/sessions")
    def list_sessions():
        return [s.__dict__ for s in repo_().list_sessions()]

    @app.get("/api/sessions/{sid}")
    def get_session(sid: int):
        info = need_session(sid)
        return {**info.__dict__, "speakers": repo_().list_speakers(sid), "summary": repo_().latest_summary(sid),
                "has_audio": audio_file(sid) is not None}

    @app.delete("/api/sessions/{sid}")
    def delete_session(sid: int):
        need_session(sid)
        repo_().delete_session(sid)
        clear_audio(sid)
        return {"ok": True}

    @app.get("/api/sessions/{sid}/audio")
    def session_audio(sid: int):
        need_session(sid)
        f = audio_file(sid)
        if f is None:
            raise HTTPException(404, "Audio sesi tidak tersimpan")
        media = mimetypes.guess_type(f.name)[0] if f.suffix != ".audio" else None
        return FileResponse(f, media_type=media or "application/octet-stream")

    @app.get("/api/sessions/{sid}/utterances")
    def utterances(sid: int):
        need_session(sid)
        return [u.to_dict() for u in repo_().list_utterances(sid)]

    @app.patch("/api/utterances/{uid}")
    def patch_utterance(uid: int, body: UtterancePatch):
        if repo_().get_utterance(uid) is None:
            raise HTTPException(404, "Baris tidak ditemukan")
        repo_().update_utterance(uid, text=body.text, speaker=body.speaker)
        return {"ok": True}

    @app.get("/api/sessions/{sid}/speakers")
    def speakers(sid: int):
        need_session(sid)
        return repo_().list_speakers(sid)

    @app.put("/api/sessions/{sid}/speakers/{label}")
    def put_speaker(sid: int, label: str, body: SpeakerPatch):
        need_session(sid)
        if body.role is not None and body.role not in ROLES and body.role != "":
            raise HTTPException(422, f"Peran tidak dikenal: {body.role}")
        repo_().upsert_speaker(sid, label, **{k: (v or None) for k, v in body.model_dump().items() if v is not None})
        if sid in app.state.live and body.role:
            app.state.live[sid].set_role(label, body.role)
        return {"ok": True}

    @app.post("/api/sessions/{sid}/summary")
    def make_summary(sid: int, engine: str = "extractive"):
        need_session(sid)
        if engine not in SUMMARY_ENGINES:
            raise HTTPException(422, "engine harus structured atau extractive")
        utts = repo_().list_utterances(sid)
        confirmed = {s["label"]: s["role"] for s in repo_().list_speakers(sid) if s["role"]}
        for u in utts:
            u.role = confirmed.get(u.speaker)  # saran yang belum dikonfirmasi tidak dipakai
        s = summarize(utts, settings, engine=engine)
        content = s.to_dict()
        content["markdown"] = summary_to_markdown(s)
        repo_().save_summary(sid, s.engine, content)
        return content

    @app.get("/api/sessions/{sid}/export")
    def export_session(sid: int, format: str = "docx"):
        info = need_session(sid)
        if format not in MEDIA:
            raise HTTPException(422, "format harus docx, txt, srt atau json")
        latest = repo_().latest_summary(sid)
        data = export(format, info, repo_().list_utterances(sid), repo_().list_speakers(sid),
                      latest["content"] if latest else None)
        name = f"sidang-{sid}-{(info.case_number or 'draf').replace('/', '-').replace(' ', '_')}.{format}"
        return Response(data, media_type=MEDIA[format],
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.post("/api/sessions/{sid}/upload")
    async def upload(sid: int, request: Request):
        need_session(sid)
        data = await request.body()
        if not data:
            raise HTTPException(400, "File kosong")

        ext = AUDIO_EXT.get(request.headers.get("content-type", "").split(";")[0].strip().lower(), ".audio")

        def work() -> int:
            audio_dir.mkdir(parents=True, exist_ok=True)
            clear_audio(sid)
            saved = audio_dir / f"{sid}{ext}"
            saved.write_bytes(data)  # asli, supaya bisa diputar ulang di browser
            # Baca file yang baru disimpan: di Windows NamedTemporaryFile yang masih terbuka tidak bisa dibuka lagi.
            try:
                audio = load_audio(saved, settings.audio.sample_rate)
            except Exception as exc:
                hint = "Format rekaman tidak bisa dibaca. Gunakan mp3, wav, flac, atau ogg."
                if shutil.which("ffmpeg") is None:
                    hint += (" Untuk m4a atau mp4, pasang ffmpeg (winget install Gyan.FFmpeg), "
                             "buka terminal baru, lalu jalankan ulang server.")
                raise HTTPException(415, hint) from exc
            pipe = new_pipeline(sid)
            events = []
            for chunk in iter_chunks(audio, settings.audio.sample_rate, settings.audio.chunk_ms):
                events += pipe.feed(chunk)
            events += pipe.close()
            store_speaker_events(sid, events)
            repo_().end_session(sid)
            return sum(e["type"] == "final" for e in events)

        count = await run_in_threadpool(work)
        return {"utterances": count}

    @app.get("/api/demo/audio")
    def demo_audio():
        if app.state.demo_audio is None:
            raise HTTPException(404, "Mode demo tidak aktif")
        return Response(float32_to_pcm16(app.state.demo_audio), media_type="application/octet-stream")

    @app.websocket("/ws/sessions/{sid}/live")
    async def live(ws: WebSocket, sid: int):
        await ws.accept()
        if repo_().get_session(sid) is None:
            await ws.send_json({"type": "error", "message": "Sesi tidak ditemukan"})
            await ws.close()
            return
        pipe = await run_in_threadpool(new_pipeline, sid)
        app.state.live[sid] = pipe
        audio_dir.mkdir(parents=True, exist_ok=True)
        clear_audio(sid)
        wav = wave.open(str(audio_dir / f"{sid}.wav"), "wb")
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(settings.audio.sample_rate)
        await ws.send_json({"type": "ready"})
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    wav.writeframes(msg["bytes"])
                    chunk = pcm16_to_float32(msg["bytes"])
                    events = await run_in_threadpool(pipe.feed, chunk)
                elif msg.get("text"):
                    cmd = json.loads(msg["text"])
                    if cmd.get("type") != "stop":
                        continue
                    events = await run_in_threadpool(pipe.close)
                    events.append({"type": "stopped"})
                else:
                    continue
                store_speaker_events(sid, events)
                for ev in events:
                    await ws.send_json(ev)
                if events and events[-1]["type"] == "stopped":
                    break
        except WebSocketDisconnect:
            pass
        finally:
            wav.close()
            leftover = await run_in_threadpool(pipe.close)
            store_speaker_events(sid, leftover)
            app.state.live.pop(sid, None)
            repo_().end_session(sid)

    if WEB_DIR.exists():
        @app.middleware("http")
        async def revalidate_web_files(request: Request, call_next):
            # Tanpa ini browser bisa memakai app.js lama dari cache setelah kode diubah.
            response = await call_next(request)
            if request.url.path == "/" or request.url.path.startswith("/static/"):
                response.headers["Cache-Control"] = "no-cache"
            return response

        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

        @app.get("/")
        def index():
            return FileResponse(WEB_DIR / "index.html")

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Transkrip Sidang server")
    ap.add_argument("--demo", action="store_true", help="scripted demo hearing, no model needed")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    args = ap.parse_args()

    import uvicorn

    settings = load_settings()
    if args.demo:
        settings = load_settings(overrides={"speakers": {"embedder": "spectral"}})
    app = create_app(settings, demo=args.demo)
    uvicorn.run(app, host=args.host or settings.server.host, port=args.port or settings.server.port)


if __name__ == "__main__":
    main()
