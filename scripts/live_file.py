"""Play an audio file as if it were live and print the transcript as it is committed.

    python scripts/live_file.py path/to/hearing.mp3 --checkpoint checkpoints/asr/best.pt
    python scripts/live_file.py hearing.wav --device cpu --realtime   # wait like a real mic
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sidang.asr import StreamingTranscriber, make_engine, words_to_text  # noqa: E402
from sidang.audio import EnergyVAD, FileSource, UtteranceSegmenter  # noqa: E402
from sidang.config import load_settings  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--checkpoint")
    ap.add_argument("--device")
    ap.add_argument("--decoder", choices=["greedy", "beam"])
    ap.add_argument("--step", type=float, default=1.0, help="seconds between model runs")
    ap.add_argument("--realtime", action="store_true")
    args = ap.parse_args()

    over = {k: v for k, v in {"checkpoint": args.checkpoint, "device": args.device,
                               "decoder": args.decoder}.items() if v}
    engine = make_engine(load_settings(overrides={"asr": over}))
    st = StreamingTranscriber(engine)
    seg = UtteranceSegmenter(EnergyVAD())
    since_run = 0.0
    t0 = time.monotonic()

    for chunk in FileSource(args.audio, chunk_ms=500, realtime=args.realtime):
        speech, events = seg.push(chunk)
        for ev in events:
            if ev.kind == "start":
                st.reset(ev.time)
            elif ev.kind == "end":
                words = st.finish()
                print(f"\n[{words[0].start:7.1f}s] {words_to_text(words)}" if words else "", flush=True)
                st.reset(seg.t)
        if seg.in_speech or speech:
            st.insert_audio(chunk)
            since_run += len(chunk) / 16000
            if since_run >= args.step:
                since_run = 0.0
                new, tentative = st.process()
                if new:
                    print(words_to_text(new), end=" ", flush=True)

    for ev in seg.flush():
        print(f"\n{words_to_text(st.finish())}")
    print(f"\nDone in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
