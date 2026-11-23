"""Transcribe a recorded hearing (offline mode) and write transcript + summary files.

    python scripts/transcribe.py hearing.mp3 --case "123/Pid.Sus/2025/PN Contoh" --out exports/
    python scripts/transcribe.py hearing.mp3 --model small --device cpu
    python scripts/transcribe.py hearing.mp3 --pyannote            # accurate speaker pass (needs HF_TOKEN)
    python scripts/transcribe.py --demo                            # fictional demo, no model needed

Writes <name>.json, <name>.txt, <name>.srt, <name>.docx and <name>.summary.md
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sidang.audio import iter_chunks, load_audio  # noqa: E402
from sidang.config import load_settings  # noqa: E402
from sidang.diarization import RoleSuggester, make_embedder, relabel_by_overlap  # noqa: E402
from sidang.export import export  # noqa: E402
from sidang.models import SessionInfo  # noqa: E402
from sidang.pipeline import LivePipeline  # noqa: E402
from sidang.summarize import summarize, summary_to_markdown  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="?")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--case", default="")
    ap.add_argument("--court", default="")
    ap.add_argument("--agenda", default="")
    ap.add_argument("--model")
    ap.add_argument("--device")
    ap.add_argument("--embedder", choices=["spectral", "pyannote"])
    ap.add_argument("--pyannote", action="store_true", help="re-label speakers with pyannote community-1")
    ap.add_argument("--speakers", type=int, help="number of speakers, if known (pyannote pass)")
    ap.add_argument("--summary", default="extractive", choices=["structured", "extractive", "llm"])
    ap.add_argument("--out", default="exports")
    args = ap.parse_args()

    over = {"asr": {}, "diarization": {}}
    if args.model:
        over["asr"]["model"] = args.model
    if args.device:
        over["asr"]["device"] = args.device
    if args.embedder:
        over["diarization"]["embedder"] = args.embedder
    settings = load_settings(overrides=over)
    sr = settings.audio.sample_rate

    if args.demo:
        from sidang.demo import build_demo
        audio, engine, _ = build_demo(sr)
        name = "demo"
        args.case = args.case or "123/Pid.Sus-TPK/2025/PN Contoh (fiktif)"
    else:
        if not args.audio:
            ap.error("give an audio file or --demo")
        from sidang.asr import make_engine
        audio = load_audio(args.audio, sr)
        engine = make_engine(settings)
        name = Path(args.audio).stem

    t0 = time.monotonic()
    pipe = LivePipeline(settings, engine, make_embedder(settings))
    for chunk in iter_chunks(audio, sr, settings.audio.chunk_ms):
        for ev in pipe.feed(chunk):
            if ev["type"] == "final":
                u = ev["utterance"]
                print(f"[{u['start']:7.1f}] {u['speaker']}: {u['text']}", flush=True)
    pipe.close()
    utts = pipe.utterances
    took = time.monotonic() - t0
    print(f"\n{len(utts)} lines, audio {len(audio) / sr:.0f}s, processed in {took:.0f}s "
          f"(real-time factor {took / max(1e-9, len(audio) / sr):.2f})")

    if args.pyannote:
        from sidang.diarization import PyannoteDiarizer
        turns = PyannoteDiarizer()(audio, sr, num_speakers=args.speakers)
        relabel_by_overlap(utts, turns)

    roles = RoleSuggester()
    for u in utts:
        roles.update(u.speaker, u.text)
    suggested = roles.suggest_all()
    speakers = [{"label": lbl, "role": None, "suggested_role": suggested.get(lbl, (None,))[0],
                 "display_name": None} for lbl in sorted({u.speaker for u in utts})]
    for u in utts:
        u.role = suggested.get(u.speaker, (None,))[0]

    s = summarize(utts, settings, engine=args.summary)
    content = s.to_dict()
    info = SessionInfo(args.case, name, args.court, args.agenda)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for fmt in ("json", "txt", "srt", "docx"):
        (out / f"{name}.{fmt}").write_bytes(export(fmt, info, utts, speakers, content))
    (out / f"{name}.summary.md").write_text(summary_to_markdown(s), encoding="utf-8")
    print(f"Saved to {out}/{name}.*")


if __name__ == "__main__":
    main()
