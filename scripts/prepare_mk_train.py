from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_mk_test import SR, LazyAudio, best_offset, clean_turn, log_probs, split_points  # noqa: E402

from sidang.asr.ctc_decode import greedy_words  # noqa: E402
from sidang.data.align import TimedWord  # noqa: E402
from sidang.data.mk_align import char_error, locate, ref_word_times, segment_hyp  # noqa: E402
from sidang.eval.risalah import parse_risalah  # noqa: E402
from sidang.lm.corpus import header_cases, pdf_text  # noqa: E402

AUDIO_URL = "https://s.mkri.id/public/content/persidangan/risalah/audio/{}_Risalah-audio_MASTER.mp3"


def fetch(url: str, dest: Path) -> bool:
    if dest.exists():
        return True
    tmp = dest.with_suffix(".part")
    req = urllib.request.Request(urllib.parse.quote(url, safe=":/"),
                                 headers={"User-Agent": "transkrip-sidang research (speech data)"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
            if not r.headers.get("Content-Type", "").startswith("audio"):
                raise ValueError("no recording on the server")
            while True:
                block = r.read(1 << 20)
                if not block:
                    break
                fh.write(block)
    except Exception as exc:
        print(f"  download failed {dest.name}: {exc}", flush=True)
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(dest)
    return True


def hypothesis_words(model, tok, audio: LazyAudio, begin: float, end: float, device: str) -> list[TimedWord]:
    words: list[TimedWord] = []
    pos = begin
    while pos < end - 1.0:
        stop = min(end, pos + 600.0)
        piece = audio.window(pos, stop)
        for a, b in split_points(piece):
            if b - a < 1600:
                continue
            lp = log_probs(model, piece[a:b], device)
            for w in greedy_words(lp, tok.vocab, tok.space_id, model.frame_shift, pos + a / SR, tok.blank_id):
                words.append(TimedWord(w.text, w.start, w.end, w.prob))
        pos = stop
    return words


def align_hearing(model, tok, device, hid: str, mp3: Path, pdf: Path, out_dir: Path, args) -> list[dict]:
    import soundfile as sf

    turns = parse_risalah(pdf_text(pdf))
    if len(turns) < 3:
        return []
    audio = LazyAudio(mp3)
    dur = audio.duration
    off = best_offset(model, audio, turns, tok.vocab, device)
    timed = []
    for i, t in enumerate(turns):
        end = t.end if t.end is not None else min(dur, t.start + len(t.text.split()) / 2.0)
        timed.append((t.start + off, end + off, clean_turn(t.text)))
    ref_words, ref_times = ref_word_times(timed)
    if not ref_words:
        return []
    begin = max(0.0, timed[0][0] - 5.0)
    stop = min(dur, timed[-1][1] + 10.0)
    hyp = hypothesis_words(model, tok, audio, begin, stop, device)
    rows = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, seg in enumerate(segment_hyp(hyp, args.min_s, args.max_s)):
        s0, s1 = seg[0].start, seg[-1].end
        lo, hi = np.searchsorted(ref_times, [s0 - args.search_s, s1 + args.search_s])
        region = ref_words[lo:hi]
        hw = [w.text for w in seg]
        if len(hw) < args.min_words or len(region) < len(hw) // 2:
            continue
        m = locate(hw, region)
        if m is None or m.end - m.start < args.min_words:
            continue
        text = " ".join(region[m.start:m.end])
        cer = char_error(text, " ".join(hw))
        if cer > args.max_cer:
            continue
        a, b = max(0.0, s0 - 0.15), min(dur, s1 + 0.2)
        if not (1.0 <= b - a <= 20.5):
            continue
        name = f"{hid}_{k:04d}.flac"
        sf.write(str(out_dir / name), np.clip(audio.window(a, b), -1, 1), SR, subtype="PCM_16")
        rows.append({"id": f"mk_{hid}_{k:04d}", "path": f"audio/mk/{hid}/{name}", "duration": round(b - a, 3),
                     "text": text, "speaker": f"mk{hid}", "dataset": "mk", "cer": round(cer, 4)})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Download MK hearing recordings, match pieces of audio to the "
                                             "official transcript and keep the pieces that match well.")
    ap.add_argument("--checkpoint", default="checkpoints/asr/best.pt")
    ap.add_argument("--list", type=Path, default=Path.home() / "sidang-data" / "text" / "risalah_list.jsonl")
    ap.add_argument("--pdf-dir", type=Path, default=Path.home() / "sidang-data" / "text" / "risalah_pdf")
    ap.add_argument("--work", type=Path, default=Path.home() / "sidang-data" / "mk")
    ap.add_argument("--count", type=int, default=300, help="number of hearings, spread over the list")
    ap.add_argument("--max-cer", type=float, default=0.3)
    ap.add_argument("--min-words", type=int, default=4)
    ap.add_argument("--min-s", type=float, default=4.0)
    ap.add_argument("--max-s", type=float, default=18.0)
    ap.add_argument("--search-s", type=float, default=90.0)
    ap.add_argument("--keep-mp3", action="store_true")
    ap.add_argument("--dev-every", type=int, default=30, help="every n-th chosen hearing goes to dev_mk")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many hearings (0: all)")
    ap.add_argument("--split-only", action="store_true", help="only write the train and dev lists")
    args = ap.parse_args(argv)
    import torch

    from sidang.asr.ctc_engine import load_checkpoint
    from sidang.data.manifest import data_root_of

    test = json.loads((ROOT / "config" / "mk_test_hearings.json").read_text(encoding="utf-8"))
    blocked_cases, blocked_ids = set(test["cases"]), {h["id"] for h in test["hearings"]}
    hearings = []
    for line in open(args.list, encoding="utf-8"):
        hid = json.loads(line)["pdf"].rsplit("/", 1)[-1].split("_", 1)[0]
        pdf = args.pdf_dir / f"{hid}.pdf"
        if hid in blocked_ids or not pdf.exists() or hid in {h for h, _ in hearings}:
            continue
        hearings.append((hid, pdf))
    step = max(1, len(hearings) // args.count)
    hearings = hearings[::step][: args.count]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, _ = load_checkpoint(ROOT / args.checkpoint, device)
    manifests = ROOT / "data" / "manifests"
    audio_root = data_root_of(manifests / "x.jsonl") / "audio" / "mk"
    seg_dir = args.work / "segments"
    mp3_dir = args.work / "audio"
    seg_dir.mkdir(parents=True, exist_ok=True)
    mp3_dir.mkdir(parents=True, exist_ok=True)

    todo = []
    for hid, pdf in [] if args.split_only else hearings:
        if (seg_dir / f"{hid}.jsonl").exists():
            continue
        if header_cases(pdf_text(pdf)) & blocked_cases:
            (seg_dir / f"{hid}.jsonl").write_text("", encoding="utf-8")
            continue
        todo.append((hid, pdf))
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(hearings)} hearings chosen, {len(todo)} still to do", flush=True)

    pool = ThreadPoolExecutor(1)
    nxt = pool.submit(fetch, AUDIO_URL.format(todo[0][0]), mp3_dir / f"{todo[0][0]}.mp3") if todo else None
    total_h = kept_h = 0.0
    for i, (hid, pdf) in enumerate(todo):
        ok = nxt.result()
        if i + 1 < len(todo):
            nid = todo[i + 1][0]
            nxt = pool.submit(fetch, AUDIO_URL.format(nid), mp3_dir / f"{nid}.mp3")
        mp3 = mp3_dir / f"{hid}.mp3"
        rows = []
        t0 = time.time()
        if ok:
            try:
                rows = align_hearing(model, tok, device, hid, mp3, pdf, audio_root / hid, args)
                total_h += LazyAudio(mp3).duration / 3600
            except Exception as exc:
                print(f"  {hid}: failed {exc}", flush=True)
        with open(seg_dir / f"{hid}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        kept_h += sum(r["duration"] for r in rows) / 3600
        if ok and not args.keep_mp3:
            mp3.unlink(missing_ok=True)
        print(f"[{i + 1}/{len(todo)}] {hid}: {len(rows)} pieces, kept {kept_h:.1f} h of {total_h:.1f} h "
              f"({time.time() - t0:.0f} s)", flush=True)
    pool.shutdown()

    from sidang.data.manifest import Entry, read_manifest, write_manifest

    held = set()
    for name in ["dev_commonvoice", "dev_fleurs", "test_commonvoice", "test_fleurs", "test_librivox"]:
        p = manifests / f"{name}.jsonl"
        if p.exists():
            held |= {e.text for e in read_manifest(p)}
    done = sorted(f.stem for f in seg_dir.glob("*.jsonl") if f.stem not in blocked_ids)
    dev_ids = {hid for k, hid in enumerate(done) if k % args.dev_every == 0}
    train, dev = [], []
    for hid in done:
        f = seg_dir / f"{hid}.jsonl"
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r["text"] in held:
                continue
            e = Entry(r["id"], r["path"], r["duration"], r["text"], r["speaker"], r["dataset"])
            (dev if hid in dev_ids else train).append(e)
    for name, entries in [("train_mk", train), ("dev_mk", dev)]:
        n = write_manifest(manifests / f"{name}.jsonl", entries)
        print(f"{name}.jsonl: {n} pieces, {sum(e.duration for e in entries) / 3600:.1f} h, "
              f"{len({e.speaker for e in entries})} hearings")


if __name__ == "__main__":
    main()
